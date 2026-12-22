// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Configuration activation entry points shared by Rust and language bindings.
use std::{collections::HashMap, sync::Arc};

use crate::{ConfigReport, PluginConfig, PluginHostActivation, Result, VerifiedDynamicPluginSpec};

/// Activate exactly the supplied configuration without implicit discovery.
pub async fn initialize_exact(config: PluginConfig) -> Result<PluginHostActivation> {
    crate::initialize_runtime();
    PluginHostActivation::initialize_exact(config).await
}

/// Activate verified artifacts under the host's configuration lease.
pub async fn initialize_with_verified_specs<I>(
    config: PluginConfig,
    specs: I,
) -> Result<(PluginHostActivation, ConfigReport)>
where
    I: IntoIterator<Item = VerifiedDynamicPluginSpec>,
{
    crate::initialize_runtime();
    PluginHostActivation::initialize_with_verified_specs(config, specs).await
}

/// Revalidates a CLI-managed worker snapshot before its code can run.
#[doc(hidden)]
pub type WorkerSnapshotVerifier = Arc<dyn Fn() -> Result<()> + Send + Sync>;

/// Launch settings for a plugin worker whose snapshot was prepared by the CLI.
#[doc(hidden)]
pub struct VerifiedWorkerSnapshot {
    /// Recheck the snapshot before initial launch and every relaunch.
    pub verify: WorkerSnapshotVerifier,
    /// Executable search directories from the CLI's resolved host policy.
    pub worker_path: Option<Vec<String>>,
}

/// Activate verified artifacts and retain the CLI snapshot checks for worker relaunches.
#[doc(hidden)]
pub async fn initialize_with_worker_snapshot_verifiers<I>(
    config: PluginConfig,
    specs: I,
    verifiers: HashMap<String, WorkerSnapshotVerifier>,
) -> Result<(PluginHostActivation, ConfigReport)>
where
    I: IntoIterator<Item = VerifiedDynamicPluginSpec>,
{
    crate::initialize_runtime();
    PluginHostActivation::initialize_with_worker_snapshot_verifiers(config, specs, verifiers).await
}

/// Activate verified artifacts using the CLI's worker snapshot checks and launch settings.
#[doc(hidden)]
pub async fn initialize_with_worker_snapshots<I>(
    config: PluginConfig,
    specs: I,
    snapshots: HashMap<String, VerifiedWorkerSnapshot>,
) -> Result<(PluginHostActivation, ConfigReport)>
where
    I: IntoIterator<Item = VerifiedDynamicPluginSpec>,
{
    crate::initialize_runtime();
    PluginHostActivation::initialize_with_worker_snapshots(config, specs, snapshots).await
}
