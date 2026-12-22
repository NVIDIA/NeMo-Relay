// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashSet;
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::{
    Arc, RwLock,
    atomic::{AtomicUsize, Ordering},
};
use std::time::Duration;

use crate::acg::CacheRequestFacts;
use crate::acg_diagnostics::{AcgDiagnostics, Failure, Operation};
use nemo_relay_diagnostics::Diagnostics;
use nemo_relay_plugin_host::{
    ConfigReport, DiagnosticLevel, HostPluginRegistrationContext as HostedRegistrationContext,
    PluginError, PluginRegistration as ComponentRegistration, rollback_registrations,
};
use nemo_relay_runtime::api::event::Event;
use nemo_relay_runtime::api::registry::{
    scope_deregister_llm_request_intercept, scope_register_llm_request_intercept,
};
use nemo_relay_runtime::api::runtime::{
    EventSubscriberFn, LlmExecutionFn, LlmRequestInterceptFn, LlmStreamExecutionFn, ToolExecutionFn,
};
use nemo_relay_types::codec::request::AnnotatedLlmRequest;
use uuid::Uuid;

use crate::acg_component::{
    build_provider_plugin, create_acg_llm_execution_intercept, create_acg_llm_request_intercept,
    create_acg_llm_stream_execution_intercept, load_persisted_acg_state,
};
use crate::acg_learner::AcgLearner;
use crate::adaptive_hints_intercept::AdaptiveHintsIntercept;
use crate::cache_diagnostics::{self, CacheDiagnosticsTracker};
use crate::config::{
    AcgComponentConfig, AdaptiveConfig, AdaptiveHintsComponentConfig, TelemetryComponentConfig,
    ToolParallelismComponentConfig,
};
use crate::context_helpers::resolve_agent_id;
use crate::error::{AdaptiveError, Result};
use crate::intercepts::create_tool_execution_intercept_with_mode;
use crate::learner::latency::LatencySensitivityLearner;
use crate::learner::traits::Learner;
use crate::runtime::backend::build_backend;
use crate::runtime::validation::validate_config;
use crate::runtime_diagnostics::{Operation as RuntimeOperation, RuntimeDiagnostics};
use crate::storage::traits::StorageBackendDyn;
use crate::subscriber::create_subscriber_with_counter;
use crate::tool_parallelism_learner::ToolParallelismLearner;
use crate::types::cache::HotCache;

const TELEMETRY_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);

/// Hosted adaptive runtime that registers NeMo Relay plugin components.
///
/// This type validates configuration, builds the configured storage backend,
/// registers intercepts and subscribers, and maintains the hot cache used by
/// adaptive features on the request path.
pub struct AdaptiveRuntime {
    config: AdaptiveConfig,
    report: ConfigReport,
    registered_agent_id: Option<String>,
    backend: Option<Arc<dyn StorageBackendDyn + Send + Sync>>,
    hot_cache: Arc<RwLock<HotCache>>,
    diagnostic_context: Diagnostics,
    diagnostics: AcgDiagnostics,
    runtime_diagnostics: RuntimeDiagnostics,
    cache_diagnostics_tracker: Arc<RwLock<CacheDiagnosticsTracker>>,
    pending_events: Arc<AtomicUsize>,
    event_tx: Option<tokio::sync::mpsc::UnboundedSender<Event>>,
    event_rx: Option<tokio::sync::mpsc::UnboundedReceiver<Event>>,
    drain_task: Option<TelemetryDrainTask>,
    // Remains observable after deregister transfers the join handle to the supervisor.
    drain_status: Option<tokio::task::AbortHandle>,
    registered: bool,
    runtime_id: Uuid,
    bound_scopes: Arc<RwLock<HashSet<Uuid>>>,
    registrations: Vec<ComponentRegistration>,
}

struct TelemetryDrainTask {
    handle: tokio::task::JoinHandle<()>,
    runtime: tokio::runtime::Handle,
}

async fn finish_drain(mut handle: tokio::task::JoinHandle<()>, diagnostics: RuntimeDiagnostics) {
    match tokio::time::timeout(TELEMETRY_DRAIN_TIMEOUT, &mut handle).await {
        Ok(Ok(())) => {}
        Ok(Err(_)) => {
            diagnostics.failed(
                RuntimeOperation::DrainFailed,
                "Telemetry drain task panicked or was cancelled",
            );
            log::warn!(
                target: "nemo_relay.runtime",
                event = "adaptive_telemetry_drain_failed";
                "Adaptive telemetry drain task failed"
            );
        }
        Err(_) => {
            handle.abort();
            diagnostics.failed(
                RuntimeOperation::DrainTimeout,
                "Telemetry drain timed out and remaining work was aborted",
            );
            log::warn!(
                target: "nemo_relay.runtime",
                event = "adaptive_telemetry_drain_timeout";
                "Adaptive runtime timed out while draining telemetry; aborting remaining work"
            );
        }
    }
}

impl fmt::Debug for AdaptiveRuntime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AdaptiveRuntime")
            .field("runtime_id", &self.runtime_id)
            .field("registered", &self.registered)
            .finish_non_exhaustive()
    }
}

struct RegistrationContext<'a> {
    runtime: &'a mut AdaptiveRuntime,
    registrations: HostedRegistrationContext,
}

impl<'a> RegistrationContext<'a> {
    fn new(runtime: &'a mut AdaptiveRuntime) -> Self {
        let registrations =
            HostedRegistrationContext::with_diagnostics(&runtime.diagnostic_context);
        Self {
            runtime,
            registrations,
        }
    }

    fn register_subscriber(&mut self, name: &str, callback: EventSubscriberFn) -> Result<()> {
        self.registrations
            .register_subscriber(name, callback)
            .map_err(Into::into)
    }

    fn register_llm_request_intercept(
        &mut self,
        name: &str,
        priority: i32,
        break_chain: bool,
        callback: LlmRequestInterceptFn,
    ) -> Result<()> {
        self.registrations
            .register_llm_request_intercept(name, priority, break_chain, callback)
            .map_err(Into::into)
    }

    fn register_llm_execution_intercept(
        &mut self,
        name: &str,
        priority: i32,
        callback: LlmExecutionFn,
    ) -> Result<()> {
        self.registrations
            .register_llm_execution_intercept(name, priority, callback)
            .map_err(Into::into)
    }

    fn register_llm_stream_execution_intercept(
        &mut self,
        name: &str,
        priority: i32,
        callback: LlmStreamExecutionFn,
    ) -> Result<()> {
        self.registrations
            .register_llm_stream_execution_intercept(name, priority, callback)
            .map_err(Into::into)
    }

    fn register_tool_execution_intercept(
        &mut self,
        name: &str,
        priority: i32,
        callback: ToolExecutionFn,
    ) -> Result<()> {
        self.registrations
            .register_tool_execution_intercept(name, priority, callback)
            .map_err(Into::into)
    }

    fn take_event_receiver(&mut self) -> Result<tokio::sync::mpsc::UnboundedReceiver<Event>> {
        self.runtime
            .event_rx
            .take()
            .ok_or_else(|| AdaptiveError::Internal("telemetry already registered".into()))
    }

    fn set_drain_task(
        &mut self,
        handle: tokio::task::JoinHandle<()>,
        runtime: tokio::runtime::Handle,
    ) {
        self.runtime.drain_status = Some(handle.abort_handle());
        self.runtime.drain_task = Some(TelemetryDrainTask { handle, runtime });
    }

    fn finish(self) -> Vec<ComponentRegistration> {
        self.registrations.into_registrations()
    }
}

trait AdaptiveFeature: Send + Sync + 'static {
    fn register<'a>(
        &'a mut self,
        ctx: &'a mut RegistrationContext<'_>,
    ) -> Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>>;
}

impl AdaptiveRuntime {
    /// Create a new adaptive runtime from configuration.
    ///
    /// # Parameters
    /// - `config`: Adaptive runtime configuration to validate and apply.
    ///
    /// # Returns
    /// A [`Result`] containing a new [`AdaptiveRuntime`].
    ///
    /// # Errors
    /// Returns [`AdaptiveError::InvalidConfig`] when validation reports errors,
    /// or any backend-construction error produced while building the configured
    /// state backend.
    pub async fn new(config: AdaptiveConfig) -> Result<Self> {
        Self::new_with_diagnostics(config, Diagnostics::selected_process_default()).await
    }

    pub(crate) async fn new_with_diagnostics(
        config: AdaptiveConfig,
        context: Option<&Diagnostics>,
    ) -> Result<Self> {
        let report = validate_config(&config);
        if report.has_errors() {
            let joined = report
                .diagnostics
                .iter()
                .filter(|diagnostic| diagnostic.level == DiagnosticLevel::Error)
                .map(|diagnostic| diagnostic.message.clone())
                .collect::<Vec<_>>()
                .join("; ");
            return Err(AdaptiveError::InvalidConfig(joined));
        }

        let backend = match config.state.as_ref() {
            Some(state) => Some(build_backend(&state.backend).await?),
            None => None,
        };
        let (event_tx, event_rx) = tokio::sync::mpsc::unbounded_channel();

        Ok(Self {
            diagnostic_context: context.cloned().unwrap_or_default(),
            diagnostics: AcgDiagnostics::new(context, config.acg.is_some()),
            runtime_diagnostics: RuntimeDiagnostics::default(),
            config,
            report,
            registered_agent_id: None,
            backend,
            hot_cache: Arc::new(RwLock::new(HotCache {
                plan: None,
                trie: None,
                agent_hints_default: None,
                acg_profiles: std::collections::HashMap::new(),
                acg_profile_observation_counts: std::collections::HashMap::new(),
                acg_stability: None,
                acg_observation_count: 0,
            })),
            cache_diagnostics_tracker: Arc::new(RwLock::new(CacheDiagnosticsTracker::default())),
            pending_events: Arc::new(AtomicUsize::new(0)),
            event_tx: Some(event_tx),
            event_rx: Some(event_rx),
            drain_task: None,
            drain_status: None,
            registered: false,
            runtime_id: Uuid::now_v7(),
            bound_scopes: Arc::new(RwLock::new(HashSet::new())),
            registrations: vec![],
        })
    }

    /// Validate an adaptive runtime configuration without constructing a runtime.
    ///
    /// # Parameters
    /// - `config`: Configuration to validate.
    ///
    /// # Returns
    /// A [`ConfigReport`] containing validation diagnostics.
    pub fn validate_config(config: &AdaptiveConfig) -> ConfigReport {
        validate_config(config)
    }

    /// Parse and validate an adaptive config document from a binding or FFI caller.
    ///
    /// Unlike deserializing into [`AdaptiveConfig`] directly, this reports the
    /// former `response_cache` section as the `adaptive.response_cache_moved`
    /// error instead of silently dropping it.
    ///
    /// # Errors
    /// Returns the deserialization error when the document is not an adaptive config.
    pub fn validate_document(
        document: serde_json::Value,
    ) -> serde_json::Result<(AdaptiveConfig, ConfigReport)> {
        let moved = document
            .as_object()
            .and_then(crate::plugin_component::response_cache_moved);
        let config: AdaptiveConfig = serde_json::from_value(document)?;
        let mut report = validate_config(&config);
        report.diagnostics.splice(0..0, moved);
        Ok((config, report))
    }

    /// Return the configuration report captured during construction.
    ///
    /// # Returns
    /// The [`ConfigReport`] associated with this runtime.
    pub fn report(&self) -> &ConfigReport {
        &self.report
    }

    /// Block until the telemetry drain processes all pending events or exits.
    ///
    /// # Notes
    /// This method performs a simple polling wait and is intended for tests,
    /// shutdown paths, or other coordination points.
    pub fn wait_for_idle(&self) {
        loop {
            if self.pending_events.load(Ordering::SeqCst) == 0
                || self
                    .drain_status
                    .as_ref()
                    .is_some_and(|task| task.is_finished())
            {
                return;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[must_use]
    /// Build cache-diagnostics facts for an annotated request.
    ///
    /// # Parameters
    /// - `agent_id`: Agent identifier associated with the request.
    /// - `provider`: Logical provider name associated with the request.
    /// - `annotated_request`: Annotated request to analyze.
    ///
    /// # Returns
    /// `Some(CacheRequestFacts)` when enough hot-cache state is available to
    /// derive them and `None` otherwise.
    pub fn build_cache_request_facts(
        &self,
        agent_id: &str,
        provider: &str,
        annotated_request: &AnnotatedLlmRequest,
    ) -> Option<CacheRequestFacts> {
        self.diagnostics.register_for_request_facts();
        cache_diagnostics::build_cache_request_facts_with_diagnostics(
            agent_id,
            provider,
            annotated_request,
            &self.hot_cache,
            &self.cache_diagnostics_tracker,
            &self.diagnostics,
        )
    }

    fn acg_scope_registration_name(&self, scope_uuid: Uuid) -> String {
        format!(
            "adaptive_{}_acg_scope_request_{scope_uuid}",
            self.runtime_id
        )
    }

    /// Bind the runtime's ACG request rewrite to an active scope.
    ///
    /// External framework integrations can bind the runtime to a session scope
    /// and then invoke ``nemo_relay.llm.request_intercepts(...)`` explicitly at
    /// the provider boundary. Once any scope is bound, this runtime's hosted
    /// ACG execution intercept becomes pass-through so external frameworks do
    /// not double-translate requests.
    ///
    /// # Errors
    /// Returns an error when the runtime is not yet registered, when ACG is
    /// not configured for this runtime, or when the scope-local request
    /// intercept cannot be constructed or registered.
    pub fn bind_scope(&mut self, scope_uuid: Uuid) -> Result<()> {
        if !self.registered {
            return Err(AdaptiveError::RegistrationFailed(
                "adaptive runtime must be registered before binding ACG request intercepts".into(),
            ));
        }

        let agent_id = self.registered_agent_id.as_deref().ok_or_else(|| {
            AdaptiveError::Internal("adaptive runtime missing registered agent id".into())
        })?;
        let acg_config = self.config.acg.as_ref().ok_or_else(|| {
            AdaptiveError::InvalidConfig(
                "adaptive runtime does not enable scope-bound ACG request intercepts".into(),
            )
        })?;
        if self
            .bound_scopes
            .read()
            .map_err(|error| AdaptiveError::Internal(error.to_string()))?
            .contains(&scope_uuid)
        {
            return Ok(());
        }

        let provider = acg_config.provider.clone();
        let priority = acg_config.priority;
        let plugin = build_provider_plugin(&provider)?;
        let registration_name = self.acg_scope_registration_name(scope_uuid);
        scope_register_llm_request_intercept(
            &scope_uuid,
            &registration_name,
            priority,
            false,
            create_acg_llm_request_intercept(
                self.diagnostics.clone(),
                self.hot_cache.clone(),
                agent_id.to_string(),
                provider.clone(),
                plugin,
            ),
        )
        .map_err(|error| {
            AdaptiveError::RegistrationFailed(format!(
                "scope-bound ACG llm request intercept: {error}"
            ))
        })?;

        self.bound_scopes
            .write()
            .map_err(|error| AdaptiveError::Internal(error.to_string()))?
            .insert(scope_uuid);

        let bound_scopes = self.bound_scopes.clone();
        self.registrations.push(ComponentRegistration::new(
            "adaptive_scope",
            registration_name.clone(),
            Box::new(move || {
                if let Ok(mut guard) = bound_scopes.write() {
                    guard.remove(&scope_uuid);
                }
                scope_deregister_llm_request_intercept(&scope_uuid, &registration_name)
                    .map(|_| ())
                    .map_err(|error| {
                        PluginError::RegistrationFailed(format!(
                            "scope-bound ACG llm request intercept deregistration failed: {error}"
                        ))
                    })
            }),
        ));

        Ok(())
    }
    /// Register all configured adaptive features with the shared runtime.
    ///
    /// # Returns
    /// A [`Result`] that is `Ok(())` when registration succeeds.
    ///
    /// # Errors
    /// Returns any error raised while seeding state or registering features.
    pub async fn register(&mut self) -> Result<()> {
        if self.registered {
            return Ok(());
        }

        let agent_id = self.agent_id();
        self.registered_agent_id = Some(agent_id.clone());
        self.runtime_diagnostics = RuntimeDiagnostics::new(
            &self.diagnostic_context,
            &self.config,
            self.backend.is_some(),
        );
        self.seed_hot_cache(&agent_id).await;

        if self.config.acg.is_some()
            && let Some(backend) = self.backend.as_ref()
            && let Err(_) = load_persisted_acg_state(
                &self.diagnostics,
                &agent_id,
                backend.as_ref(),
                &self.hot_cache,
            )
            .await
        {
            log::warn!(
                target: "nemo_relay.runtime",
                event = "adaptive_acg_cache_seed_failed";
                "Adaptive runtime could not seed the ACG hot cache"
            );
        }

        let mut pending = self.pending_features(&agent_id);

        for feature in &mut pending {
            self.register_feature(feature).await?;
        }

        self.registered = true;
        Ok(())
    }

    fn agent_id(&self) -> String {
        self.config
            .agent_id
            .clone()
            .or_else(resolve_agent_id)
            .unwrap_or_else(|| "default-agent".to_string())
    }

    async fn seed_hot_cache(&mut self, agent_id: &str) {
        let Some(backend) = &self.backend else {
            return;
        };

        match backend.load_plan_dyn(agent_id).await {
            Ok(plan) => match self.hot_cache.write() {
                Ok(mut guard) => guard.plan = plan,
                Err(error) => {
                    drop(error);
                    self.runtime_diagnostics.poisoned_cache(
                        RuntimeOperation::PlanSeed,
                        "Could not seed the execution plan because the hot-cache lock is poisoned",
                    );
                }
            },
            Err(error) => {
                self.runtime_diagnostics.storage_failure(
                    RuntimeOperation::PlanSeed,
                    &error,
                    "Could not load the persisted execution plan during activation",
                    "Could not decode the persisted execution plan during activation",
                );
                log::warn!(
                    target: "nemo_relay.runtime",
                    event = "adaptive_hot_cache_seed_failed";
                    "Adaptive runtime could not seed the hot cache"
                );
            }
        }
    }

    fn pending_features(&self, agent_id: &str) -> Vec<Box<dyn AdaptiveFeature>> {
        let mut pending: Vec<Box<dyn AdaptiveFeature>> = vec![];
        if let Some(config) = self.config.telemetry.clone()
            && self.backend.is_some()
        {
            pending.push(Box::new(TelemetryFeature::new(
                &self.diagnostics,
                &self.runtime_diagnostics,
                config,
                agent_id.to_string(),
                self.runtime_id,
                self.config.acg.clone(),
            )));
        }
        if let Some(config) = self.config.adaptive_hints.clone() {
            pending.push(Box::new(AdaptiveHintsFeature::new(
                config,
                self.hot_cache.clone(),
                agent_id.to_string(),
                self.runtime_id,
            )));
        }
        if let Some(config) = self.config.tool_parallelism.clone() {
            pending.push(Box::new(ToolParallelismFeature::new(
                config,
                self.hot_cache.clone(),
                self.runtime_id,
            )));
        }
        if let Some(config) = self.config.acg.clone()
            && self.backend.is_some()
        {
            pending.push(Box::new(AcgFeature::new(
                config,
                self.hot_cache.clone(),
                self.bound_scopes.clone(),
                agent_id.to_string(),
                self.runtime_id,
            )));
        }
        pending
    }

    async fn register_feature(&mut self, feature: &mut Box<dyn AdaptiveFeature>) -> Result<()> {
        let mut ctx = RegistrationContext::new(self);
        if let Err(error) = feature.register(&mut ctx).await {
            let mut just_registered = ctx.finish();
            rollback_registrations(&mut just_registered);
            rollback_registrations(&mut self.registrations);
            if let Some(task) = self.drain_task.take() {
                task.handle.abort();
            }
            self.runtime_diagnostics = RuntimeDiagnostics::default();
            self.registered = false;
            return Err(error);
        }

        let completed = ctx.finish();
        self.registrations.extend(completed);
        Ok(())
    }

    /// Deregister all previously registered adaptive features.
    ///
    /// # Returns
    /// A [`Result`] that is `Ok(())` after registrations have been rolled back.
    ///
    /// # Errors
    /// Returns any rollback error surfaced by the hosted plugin system.
    ///
    /// # Runtime lifecycle
    /// This method returns before the telemetry drain finishes. Callers using a
    /// Tokio `current_thread` runtime must keep that runtime alive and driven
    /// until the drain completes. Call [`Self::shutdown`] when completion must
    /// be observed before the runtime is dropped.
    pub fn deregister(&mut self) -> Result<()> {
        rollback_registrations(&mut self.registrations);
        if let Ok(mut guard) = self.bound_scopes.write() {
            guard.clear();
        }
        // Remove every sender so the drain can process the queued events and
        // finish naturally. The synchronous API cannot await it, so supervise
        // the detached drain with the same bounded timeout as shutdown.
        self.event_tx.take();
        let diagnostics = std::mem::take(&mut self.runtime_diagnostics);
        if let Some(task) = self.drain_task.take() {
            task.runtime.spawn(finish_drain(task.handle, diagnostics));
        }
        self.registered = false;
        Ok(())
    }

    /// Deregister the runtime and consume it.
    ///
    /// # Returns
    /// A [`Result`] that is `Ok(())` when shutdown completes.
    ///
    /// # Errors
    /// This method currently always returns `Ok(())` after deregistering
    /// features and either draining or aborting telemetry work.
    pub async fn shutdown(mut self) -> Result<()> {
        rollback_registrations(&mut self.registrations);
        if let Ok(mut guard) = self.bound_scopes.write() {
            guard.clear();
        }
        self.event_tx.take();
        self.registered = false;
        if let Some(task) = self.drain_task.take() {
            finish_drain(task.handle, std::mem::take(&mut self.runtime_diagnostics)).await;
        }

        Ok(())
    }
}

impl Drop for AdaptiveRuntime {
    fn drop(&mut self) {
        let _ = self.deregister();
    }
}

struct TelemetryFeature {
    agent_id: String,
    subscriber_name: String,
    learners: Vec<Box<dyn Learner>>,
}

impl TelemetryFeature {
    fn new(
        diagnostics: &AcgDiagnostics,
        runtime_diagnostics: &RuntimeDiagnostics,
        config: TelemetryComponentConfig,
        agent_id: String,
        runtime_id: Uuid,
        acg_config: Option<AcgComponentConfig>,
    ) -> Self {
        let subscriber_name = config
            .subscriber_name
            .unwrap_or_else(|| format!("adaptive_{runtime_id}_subscriber"));
        Self {
            learners: build_learners(
                diagnostics,
                runtime_diagnostics,
                &agent_id,
                &config.learners,
                acg_config.as_ref(),
            ),
            agent_id,
            subscriber_name,
        }
    }
}

impl AdaptiveFeature for TelemetryFeature {
    fn register<'a>(
        &'a mut self,
        ctx: &'a mut RegistrationContext<'_>,
    ) -> Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>> {
        Box::pin(async move {
            let backend = ctx.runtime.backend.as_ref().cloned().ok_or_else(|| {
                AdaptiveError::InvalidConfig("telemetry requires state backend".into())
            })?;
            let rx = ctx.take_event_receiver()?;
            let cache = ctx.runtime.hot_cache.clone();
            let agent_id = self.agent_id.clone();
            let learners = std::mem::take(&mut self.learners);
            let pending_events = ctx.runtime.pending_events.clone();
            let diagnostics = ctx.runtime.runtime_diagnostics.clone();
            let runtime = tokio::runtime::Handle::current();
            ctx.set_drain_task(
                runtime.spawn(async move {
                    crate::drain::drain_task_with_counter(
                        rx,
                        backend,
                        cache,
                        pending_events,
                        agent_id,
                        learners,
                        diagnostics,
                    )
                    .await;
                }),
                runtime,
            );
            ctx.register_subscriber(
                &self.subscriber_name,
                create_subscriber_with_counter(
                    ctx.runtime
                        .event_tx
                        .as_ref()
                        .ok_or_else(|| {
                            AdaptiveError::Internal("telemetry sender is unavailable".into())
                        })?
                        .clone(),
                    ctx.runtime.pending_events.clone(),
                    ctx.runtime.runtime_diagnostics.clone(),
                ),
            )
        })
    }
}

struct AdaptiveHintsFeature {
    name: String,
    priority: i32,
    break_chain: bool,
    inject_header: bool,
    inject_body_path: String,
    hot_cache: Arc<RwLock<HotCache>>,
    agent_id: String,
}

impl AdaptiveHintsFeature {
    fn new(
        config: AdaptiveHintsComponentConfig,
        hot_cache: Arc<RwLock<HotCache>>,
        agent_id: String,
        runtime_id: Uuid,
    ) -> Self {
        Self {
            name: format!("adaptive_{runtime_id}_adaptive_hints_request"),
            priority: config.priority,
            break_chain: config.break_chain,
            inject_header: config.inject_header,
            inject_body_path: config.inject_body_path,
            hot_cache,
            agent_id,
        }
    }
}

impl AdaptiveFeature for AdaptiveHintsFeature {
    fn register<'a>(
        &'a mut self,
        ctx: &'a mut RegistrationContext<'_>,
    ) -> Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>> {
        Box::pin(async move {
            let adaptive_hints =
                AdaptiveHintsIntercept::new(self.hot_cache.clone(), self.agent_id.clone())
                    .with_injection(self.inject_header, &self.inject_body_path)
                    .with_diagnostics(ctx.runtime.runtime_diagnostics.clone());
            ctx.register_llm_request_intercept(
                &self.name,
                self.priority,
                self.break_chain,
                adaptive_hints.into_request_fn(),
            )
        })
    }
}

struct ToolParallelismFeature {
    name: String,
    priority: i32,
    hot_cache: Arc<RwLock<HotCache>>,
    mode: String,
}

impl ToolParallelismFeature {
    fn new(
        config: ToolParallelismComponentConfig,
        hot_cache: Arc<RwLock<HotCache>>,
        runtime_id: Uuid,
    ) -> Self {
        Self {
            name: format!("adaptive_{runtime_id}_tool_execution"),
            priority: config.priority,
            hot_cache,
            mode: config.mode,
        }
    }
}

impl AdaptiveFeature for ToolParallelismFeature {
    fn register<'a>(
        &'a mut self,
        ctx: &'a mut RegistrationContext<'_>,
    ) -> Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>> {
        Box::pin(async move {
            ctx.register_tool_execution_intercept(
                &self.name,
                self.priority,
                create_tool_execution_intercept_with_mode(
                    self.hot_cache.clone(),
                    self.mode.clone(),
                    ctx.runtime.runtime_diagnostics.clone(),
                ),
            )
        })
    }
}

struct AcgFeature {
    execution_name: String,
    stream_name: String,
    priority: i32,
    hot_cache: Arc<RwLock<HotCache>>,
    bound_scopes: Arc<RwLock<HashSet<Uuid>>>,
    agent_id: String,
    provider: String,
}

impl AcgFeature {
    fn new(
        config: AcgComponentConfig,
        hot_cache: Arc<RwLock<HotCache>>,
        bound_scopes: Arc<RwLock<HashSet<Uuid>>>,
        agent_id: String,
        runtime_id: Uuid,
    ) -> Self {
        Self {
            execution_name: format!("adaptive_{runtime_id}_acg_llm_execution"),
            stream_name: format!("adaptive_{runtime_id}_acg_llm_stream_execution"),
            priority: config.priority,
            hot_cache,
            bound_scopes,
            agent_id,
            provider: config.provider,
        }
    }
}

/// A poisoned scope registry cannot tell the hosted intercept whether a scope owns the rewrite.
fn skip_hosted_acg(bound_scopes: &RwLock<HashSet<Uuid>>, diagnostics: &AcgDiagnostics) -> bool {
    match bound_scopes.read() {
        Ok(scopes) => !scopes.is_empty(),
        Err(_) => {
            diagnostics.record(Operation::Rewrite, Failure::BoundScopesPoisoned);
            true
        }
    }
}

impl AdaptiveFeature for AcgFeature {
    fn register<'a>(
        &'a mut self,
        ctx: &'a mut RegistrationContext<'_>,
    ) -> Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>> {
        Box::pin(async move {
            let plugin = build_provider_plugin(&self.provider)?;
            let execution_intercept = create_acg_llm_execution_intercept(
                ctx.runtime.diagnostics.clone(),
                self.hot_cache.clone(),
                self.agent_id.clone(),
                self.provider.clone(),
                plugin.clone(),
            );
            let bound_scopes = self.bound_scopes.clone();
            let diagnostics = ctx.runtime.diagnostics.clone();
            ctx.register_llm_execution_intercept(
                &self.execution_name,
                self.priority,
                Arc::new(move |name, request, context, next| {
                    let execution_intercept = execution_intercept.clone();
                    let bound_scopes = bound_scopes.clone();
                    let diagnostics = diagnostics.clone();
                    let name = name.to_string();
                    Box::pin(async move {
                        if skip_hosted_acg(&bound_scopes, &diagnostics) {
                            return next(request).await;
                        }
                        execution_intercept(&name, request, context, next).await
                    })
                }),
            )?;
            let stream_intercept = create_acg_llm_stream_execution_intercept(
                ctx.runtime.diagnostics.clone(),
                self.hot_cache.clone(),
                self.agent_id.clone(),
                self.provider.clone(),
                plugin,
            );
            let bound_scopes = self.bound_scopes.clone();
            let diagnostics = ctx.runtime.diagnostics.clone();
            ctx.register_llm_stream_execution_intercept(
                &self.stream_name,
                self.priority,
                Arc::new(move |name, request, context, next| {
                    let stream_intercept = stream_intercept.clone();
                    let bound_scopes = bound_scopes.clone();
                    let diagnostics = diagnostics.clone();
                    let name = name.to_string();
                    Box::pin(async move {
                        if skip_hosted_acg(&bound_scopes, &diagnostics) {
                            return next(request).await;
                        }
                        stream_intercept(&name, request, context, next).await
                    })
                }),
            )
        })
    }
}

fn build_learners(
    diagnostics: &AcgDiagnostics,
    runtime_diagnostics: &RuntimeDiagnostics,
    agent_id: &str,
    learners: &[String],
    acg_config: Option<&AcgComponentConfig>,
) -> Vec<Box<dyn Learner>> {
    let mut built: Vec<Box<dyn Learner>> = vec![];
    for learner in learners {
        match learner.as_str() {
            "latency_sensitivity" => built.push(Box::new(
                LatencySensitivityLearner::new(
                    agent_id,
                    crate::trie::builder::SensitivityConfig::default(),
                )
                .with_diagnostics(runtime_diagnostics.clone()),
            )),
            "tool_parallelism" => built.push(Box::new(
                ToolParallelismLearner::new(agent_id).with_diagnostics(runtime_diagnostics.clone()),
            )),
            "acg" => {
                if let Some(config) = acg_config {
                    built.push(Box::new(
                        AcgLearner::new(
                            agent_id,
                            config.observation_window,
                            config.stability_thresholds.clone(),
                        )
                        .with_diagnostics(diagnostics.clone()),
                    ));
                }
            }
            _ => {}
        }
    }
    built
}

#[cfg(test)]
#[path = "../../tests/unit/runtime_features_tests.rs"]
mod tests;
