// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Middleware registry helpers for global and scope-local guardrails,
//! intercepts, and subscribers.

use crate::api::runtime::{
    ConditionalMiddlewareGuardrailFn, EventMetadataInjectorFn, EventSanitizeFn, LlmConditionalFn,
    LlmExecutionFn, LlmRequestInterceptFn, LlmSanitizeRequestFn, LlmSanitizeResponseFn,
    LlmStreamExecutionFn, ToolConditionalFn, ToolExecutionFn, ToolInterceptFn, ToolSanitizeFn,
};
use crate::api::runtime::{current_scope_stack, global_context};
use crate::api::shared::ensure_runtime_owner;
use crate::context::registries::ScopeLocalRegistries;
use crate::error::{FlowError, Result};
use crate::json::Json;
use crate::registry::{RegistryEntry, SortedRegistry};
pub use nemo_relay_types::api::registry::{
    RuntimeRegistrationIdentity, RuntimeRegistrationKind, RuntimeRegistrationOwner,
    RuntimeRegistrationOwnerKind,
};
use std::collections::{BTreeMap, BTreeSet};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, OnceLock, RwLock};

#[derive(Clone)]
struct ConditionalMiddlewareGuardrail {
    kinds: BTreeSet<RuntimeRegistrationKind>,
    registration_name: String,
    callback: ConditionalMiddlewareGuardrailFn,
}

static CONDITIONAL_MIDDLEWARE_GUARDRAILS: OnceLock<
    RwLock<BTreeMap<String, ConditionalMiddlewareGuardrail>>,
> = OnceLock::new();

fn conditional_middleware_guardrails()
-> &'static RwLock<BTreeMap<String, ConditionalMiddlewareGuardrail>> {
    CONDITIONAL_MIDDLEWARE_GUARDRAILS.get_or_init(|| RwLock::new(BTreeMap::new()))
}

/// Register a global conditional middleware guardrail.
pub fn register_conditional_middleware_guardrail(
    name: &str,
    kinds: BTreeSet<RuntimeRegistrationKind>,
    registration_name: &str,
    guardrail: ConditionalMiddlewareGuardrailFn,
) -> Result<()> {
    ensure_runtime_owner()?;
    if kinds.is_empty() {
        return Err(FlowError::InvalidArgument(
            "conditional middleware guardrail kinds must not be empty".to_string(),
        ));
    }
    let mut gates = conditional_middleware_guardrails()
        .write()
        .map_err(|error| FlowError::Internal(error.to_string()))?;
    if gates.contains_key(name) {
        return Err(FlowError::AlreadyExists(format!(
            "{name} conditional middleware guardrail already exists"
        )));
    }
    gates.insert(
        name.to_string(),
        ConditionalMiddlewareGuardrail {
            kinds,
            registration_name: registration_name.to_string(),
            callback: guardrail,
        },
    );
    Ok(())
}

/// Deregister a global conditional middleware guardrail.
pub fn deregister_conditional_middleware_guardrail(name: &str) -> Result<bool> {
    ensure_runtime_owner()?;
    let mut gates = conditional_middleware_guardrails()
        .write()
        .map_err(|error| FlowError::Internal(error.to_string()))?;
    Ok(gates.remove(name).is_some())
}

/// Return whether one global runtime registration is enabled by every
/// matching conditional middleware guardrail.
pub fn runtime_registration_is_enabled(
    kind: RuntimeRegistrationKind,
    effective_name: &str,
) -> bool {
    let Some(registry) = CONDITIONAL_MIDDLEWARE_GUARDRAILS.get() else {
        return true;
    };
    let matching = match registry.read() {
        Ok(gates) => gates
            .iter()
            .filter(|(_, gate)| {
                gate.kinds.contains(&kind) && gate.registration_name == effective_name
            })
            .map(|(name, gate)| (name.clone(), gate.kinds.clone(), gate.callback.clone()))
            .collect::<Vec<_>>(),
        Err(error) => {
            log::error!(
                target: "nemo_relay.runtime",
                event = "conditional_middleware_guardrail_registry_failed",
                registration_kind = kind.as_str(),
                registration_name = effective_name;
                "Conditional middleware guardrail registry read failed; enabling target: {error}"
            );
            return true;
        }
    };

    for (gate_name, kinds, callback) in matching {
        match catch_unwind(AssertUnwindSafe(|| callback(&kinds, effective_name))) {
            Ok(None) => {}
            Ok(Some(reason)) => {
                log::debug!(
                    target: "nemo_relay.runtime",
                    event = "runtime_registration_disabled",
                    gate = gate_name.as_str(),
                    registration_kind = kind.as_str(),
                    registration_name = effective_name,
                    reason = reason.as_str();
                    "Conditional middleware guardrail disabled runtime registration"
                );
                return false;
            }
            Err(_) => log::error!(
                target: "nemo_relay.runtime",
                event = "conditional_middleware_guardrail_panicked",
                gate = gate_name.as_str(),
                registration_kind = kind.as_str(),
                registration_name = effective_name;
                "Conditional middleware guardrail panicked; enabling target"
            ),
        }
    }
    true
}

fn registration_identity(
    kind: RuntimeRegistrationKind,
    effective_name: &str,
) -> RuntimeRegistrationIdentity {
    let Some((plugin_kind, component_ordinal, local_name)) =
        nemo_relay_types::plugin::decode_plugin_component_effective_name(effective_name)
    else {
        return RuntimeRegistrationIdentity {
            kind,
            local_name: effective_name.to_string(),
            effective_name: effective_name.to_string(),
            owner: RuntimeRegistrationOwner {
                kind: RuntimeRegistrationOwnerKind::GlobalApi,
                plugin_kind: None,
                component_ordinal: None,
            },
        };
    };
    RuntimeRegistrationIdentity {
        kind,
        local_name,
        effective_name: effective_name.to_string(),
        owner: RuntimeRegistrationOwner {
            kind: RuntimeRegistrationOwnerKind::Plugin,
            plugin_kind: Some(plugin_kind),
            component_ordinal: Some(component_ordinal),
        },
    }
}

/// Check which global registration kinds have entries, without allocating.
///
/// Entries count even if their gate is disabled, as in discovery. This function
/// checks all kinds under one read lock. It does not run gates or copy callbacks.
/// Later registry changes appear on the next call.
#[doc(hidden)]
pub fn runtime_registration_presence<const N: usize>(
    kinds: [RuntimeRegistrationKind; N],
) -> Result<[bool; N]> {
    ensure_runtime_owner()?;
    let context = global_context();
    let state = context
        .read()
        .map_err(|error| FlowError::Internal(error.to_string()))?;
    Ok(kinds.map(|kind| match kind {
        RuntimeRegistrationKind::Subscriber => !state.event_subscribers.is_empty(),
        RuntimeRegistrationKind::EventMetadataInjector => {
            !state.event_metadata_injectors.is_empty()
        }
        RuntimeRegistrationKind::MarkSanitizeGuardrail => {
            !state.mark_sanitize_guardrails.is_empty()
        }
        RuntimeRegistrationKind::ScopeSanitizeStartGuardrail => {
            !state.scope_sanitize_start_guardrails.is_empty()
        }
        RuntimeRegistrationKind::ScopeSanitizeEndGuardrail => {
            !state.scope_sanitize_end_guardrails.is_empty()
        }
        RuntimeRegistrationKind::ToolSanitizeRequestGuardrail => {
            !state.tool_sanitize_request_guardrails.is_empty()
        }
        RuntimeRegistrationKind::ToolSanitizeResponseGuardrail => {
            !state.tool_sanitize_response_guardrails.is_empty()
        }
        RuntimeRegistrationKind::ToolConditionalExecutionGuardrail => {
            !state.tool_conditional_execution_guardrails.is_empty()
        }
        RuntimeRegistrationKind::ToolRequestIntercept => !state.tool_request_intercepts.is_empty(),
        RuntimeRegistrationKind::ToolExecutionIntercept => {
            !state.tool_execution_intercepts.is_empty()
        }
        RuntimeRegistrationKind::LlmSanitizeRequestGuardrail => {
            !state.llm_sanitize_request_guardrails.is_empty()
        }
        RuntimeRegistrationKind::LlmSanitizeResponseGuardrail => {
            !state.llm_sanitize_response_guardrails.is_empty()
        }
        RuntimeRegistrationKind::LlmConditionalExecutionGuardrail => {
            !state.llm_conditional_execution_guardrails.is_empty()
        }
        RuntimeRegistrationKind::LlmRequestIntercept => !state.llm_request_intercepts.is_empty(),
        RuntimeRegistrationKind::LlmExecutionIntercept => {
            !state.llm_execution_intercepts.is_empty()
        }
        RuntimeRegistrationKind::LlmStreamExecutionIntercept => {
            !state.llm_stream_execution_intercepts.is_empty()
        }
    }))
}

/// List a deterministic snapshot of global gateable runtime registrations.
pub fn list_runtime_registrations(
    kinds: Option<&BTreeSet<RuntimeRegistrationKind>>,
) -> Result<Vec<RuntimeRegistrationIdentity>> {
    ensure_runtime_owner()?;
    let context = global_context();
    let state = context
        .read()
        .map_err(|error| FlowError::Internal(error.to_string()))?;
    let mut registrations = Vec::new();
    macro_rules! collect_registry {
        ($kind:expr, $field:ident) => {
            if kinds.is_none_or(|selected| selected.contains(&$kind)) {
                registrations.extend(
                    state
                        .$field
                        .values()
                        .map(|entry| registration_identity($kind, &entry.name)),
                );
            }
        };
    }
    if kinds.is_none_or(|selected| selected.contains(&RuntimeRegistrationKind::Subscriber)) {
        registrations.extend(
            state
                .event_subscribers
                .keys()
                .map(|name| registration_identity(RuntimeRegistrationKind::Subscriber, name)),
        );
    }
    collect_registry!(
        RuntimeRegistrationKind::EventMetadataInjector,
        event_metadata_injectors
    );
    collect_registry!(
        RuntimeRegistrationKind::MarkSanitizeGuardrail,
        mark_sanitize_guardrails
    );
    collect_registry!(
        RuntimeRegistrationKind::ScopeSanitizeStartGuardrail,
        scope_sanitize_start_guardrails
    );
    collect_registry!(
        RuntimeRegistrationKind::ScopeSanitizeEndGuardrail,
        scope_sanitize_end_guardrails
    );
    collect_registry!(
        RuntimeRegistrationKind::ToolSanitizeRequestGuardrail,
        tool_sanitize_request_guardrails
    );
    collect_registry!(
        RuntimeRegistrationKind::ToolSanitizeResponseGuardrail,
        tool_sanitize_response_guardrails
    );
    collect_registry!(
        RuntimeRegistrationKind::ToolConditionalExecutionGuardrail,
        tool_conditional_execution_guardrails
    );
    collect_registry!(
        RuntimeRegistrationKind::ToolRequestIntercept,
        tool_request_intercepts
    );
    collect_registry!(
        RuntimeRegistrationKind::ToolExecutionIntercept,
        tool_execution_intercepts
    );
    collect_registry!(
        RuntimeRegistrationKind::LlmSanitizeRequestGuardrail,
        llm_sanitize_request_guardrails
    );
    collect_registry!(
        RuntimeRegistrationKind::LlmSanitizeResponseGuardrail,
        llm_sanitize_response_guardrails
    );
    collect_registry!(
        RuntimeRegistrationKind::LlmConditionalExecutionGuardrail,
        llm_conditional_execution_guardrails
    );
    collect_registry!(
        RuntimeRegistrationKind::LlmRequestIntercept,
        llm_request_intercepts
    );
    collect_registry!(
        RuntimeRegistrationKind::LlmExecutionIntercept,
        llm_execution_intercepts
    );
    collect_registry!(
        RuntimeRegistrationKind::LlmStreamExecutionIntercept,
        llm_stream_execution_intercepts
    );
    registrations.sort_by(|left, right| {
        left.kind
            .cmp(&right.kind)
            .then_with(|| left.effective_name.cmp(&right.effective_name))
    });
    Ok(registrations)
}

/// A priority-ordered registration record.
///
/// Registry records carry the common entry metadata used by all middleware
/// registries plus the caller-provided payload.
#[derive(Clone)]
pub struct RegistryRecord<T> {
    /// Unique middleware name within its registry.
    pub name: String,
    /// Lower values run earlier in the chain.
    pub priority: i32,
    /// The caller-provided registry payload.
    pub payload: T,
}

impl<T> RegistryRecord<T> {
    /// Create a new priority-ordered registry record.
    pub fn new(name: impl Into<String>, priority: i32, payload: T) -> Self {
        Self {
            name: name.into(),
            priority,
            payload,
        }
    }
}

impl<T> RegistryEntry for RegistryRecord<T> {
    fn name(&self) -> &str {
        &self.name
    }

    fn priority(&self) -> i32 {
        self.priority
    }
}

/// Request-intercept-specific registration payload.
///
/// Request intercepts carry one extra chain-control flag that does not apply
/// to guardrails or execution intercepts.
#[derive(Clone)]
pub(crate) struct RequestIntercept<F> {
    /// Whether this intercept stops later request intercepts after it returns.
    pub(crate) break_chain: bool,
    /// The caller-provided request intercept callback.
    pub(crate) callable: F,
}

impl<F> RequestIntercept<F> {
    /// Create a new request intercept payload.
    pub(crate) fn new(break_chain: bool, callable: F) -> Self {
        Self {
            break_chain,
            callable,
        }
    }
}

/// A priority-ordered guardrail registration record.
pub(crate) type Guardrail<F> = RegistryRecord<F>;

/// Conditional-execution guardrail payload.
///
/// Conditional guardrails carry optional registration metadata that Relay adds
/// to the metadata of each guardrail scope they emit.
#[derive(Clone)]
pub(crate) struct ConditionalGuardrail<F> {
    /// The caller-provided guardrail callback.
    pub(crate) callback: F,
    /// Optional JSON object merged into emitted guardrail scope metadata.
    ///
    /// Shared so registry snapshots copy a pointer instead of the object.
    pub(crate) metadata: Option<Arc<Json>>,
}

impl<F> From<F> for ConditionalGuardrail<F> {
    fn from(callback: F) -> Self {
        Self {
            callback,
            metadata: None,
        }
    }
}

/// A registered tool conditional-execution guardrail.
pub(crate) type ToolConditionalGuardrail = Guardrail<ConditionalGuardrail<ToolConditionalFn>>;

/// A registered LLM conditional-execution guardrail.
pub(crate) type LlmConditionalGuardrail = Guardrail<ConditionalGuardrail<LlmConditionalFn>>;

/// A priority-ordered Event metadata injector registration record.
pub(crate) type EventMetadataInjector = RegistryRecord<EventMetadataInjectorFn>;

/// A priority-ordered request intercept registration record.
pub(crate) type Intercept<F> = RegistryRecord<RequestIntercept<F>>;

/// A priority-ordered execution intercept registration record.
pub(crate) type ExecutionIntercept<F> = RegistryRecord<F>;

macro_rules! global_guardrail_registry_api {
    (
        $(#[$register_meta:meta])*
        $register_name:ident,
        $(#[$deregister_meta:meta])*
        $deregister_name:ident,
        $field:ident,
        $fn_type:ty
    ) => {
        $(#[$register_meta])*
        ///
        /// # Parameters
        /// - `name`: Unique middleware name in the global registry.
        /// - `priority`: Lower values run earlier in the chain.
        /// - `guardrail`: Guardrail callback stored under `name`.
        ///
        /// # Returns
        /// A [`Result`] that is `Ok(())` when the guardrail was registered.
        ///
        /// # Errors
        /// Returns [`FlowError::AlreadyExists`] when the name is already in
        /// use or an internal error if the runtime state cannot be updated.
        pub fn $register_name(name: &str, priority: i32, guardrail: $fn_type) -> Result<()> {
            ensure_runtime_owner()?;
            let context = global_context();
            let mut state = context
                .write()
                .map_err(|error| FlowError::Internal(error.to_string()))?;
            state
                .$field
                .register(
                    Guardrail::new(name, priority, guardrail.into()),
                )
                .map_err(FlowError::AlreadyExists)
        }

        $(#[$deregister_meta])*
        ///
        /// # Parameters
        /// - `name`: Global middleware name to remove.
        ///
        /// # Returns
        /// A [`Result`] containing `true` when a guardrail was removed and
        /// `false` when the name was not registered.
        ///
        /// # Errors
        /// Returns an internal error if the runtime state cannot be updated.
        pub fn $deregister_name(name: &str) -> Result<bool> {
            ensure_runtime_owner()?;
            let context = global_context();
            let mut state = context
                .write()
                .map_err(|error| FlowError::Internal(error.to_string()))?;
            Ok(state.$field.deregister(name))
        }
    };
}

macro_rules! global_intercept_registry_api {
    (
        $(#[$register_meta:meta])*
        $register_name:ident,
        $(#[$deregister_meta:meta])*
        $deregister_name:ident,
        $field:ident,
        $fn_type:ty
    ) => {
        $(#[$register_meta])*
        ///
        /// # Parameters
        /// - `name`: Unique middleware name in the global registry.
        /// - `priority`: Lower values run earlier in the chain.
        /// - `break_chain`: Whether the intercept should stop later request
        ///   intercepts after it returns.
        /// - `callable`: Intercept callback stored under `name`.
        ///
        /// # Returns
        /// A [`Result`] that is `Ok(())` when the intercept was registered.
        ///
        /// # Errors
        /// Returns [`FlowError::AlreadyExists`] when the name is already in
        /// use or an internal error if the runtime state cannot be updated.
        pub fn $register_name(
            name: &str,
            priority: i32,
            break_chain: bool,
            callable: $fn_type,
        ) -> Result<()> {
            ensure_runtime_owner()?;
            let context = global_context();
            let mut state = context
                .write()
                .map_err(|error| FlowError::Internal(error.to_string()))?;
            state
                .$field
                .register(
                    Intercept::new(name, priority, RequestIntercept::new(break_chain, callable)),
                )
                .map_err(FlowError::AlreadyExists)
        }

        $(#[$deregister_meta])*
        ///
        /// # Parameters
        /// - `name`: Global middleware name to remove.
        ///
        /// # Returns
        /// A [`Result`] containing `true` when an intercept was removed and
        /// `false` when the name was not registered.
        ///
        /// # Errors
        /// Returns an internal error if the runtime state cannot be updated.
        pub fn $deregister_name(name: &str) -> Result<bool> {
            ensure_runtime_owner()?;
            let context = global_context();
            let mut state = context
                .write()
                .map_err(|error| FlowError::Internal(error.to_string()))?;
            Ok(state.$field.deregister(name))
        }
    };
}

macro_rules! global_execution_registry_api {
    (
        $(#[$register_meta:meta])*
        $register_name:ident,
        $(#[$deregister_meta:meta])*
        $deregister_name:ident,
        $field:ident,
        $fn_type:ty
    ) => {
        $(#[$register_meta])*
        ///
        /// # Parameters
        /// - `name`: Unique middleware name in the global registry.
        /// - `priority`: Lower values run earlier in the chain.
        /// - `callable`: Execution intercept callback stored under `name`.
        ///
        /// # Returns
        /// A [`Result`] that is `Ok(())` when the intercept was registered.
        ///
        /// # Errors
        /// Returns [`FlowError::AlreadyExists`] when the name is already in
        /// use or an internal error if the runtime state cannot be updated.
        pub fn $register_name(name: &str, priority: i32, callable: $fn_type) -> Result<()> {
            ensure_runtime_owner()?;
            let context = global_context();
            let mut state = context
                .write()
                .map_err(|error| FlowError::Internal(error.to_string()))?;
            state
                .$field
                .register(ExecutionIntercept::new(name, priority, callable))
                .map_err(FlowError::AlreadyExists)
        }

        $(#[$deregister_meta])*
        ///
        /// # Parameters
        /// - `name`: Global middleware name to remove.
        ///
        /// # Returns
        /// A [`Result`] containing `true` when an execution intercept was
        /// removed and `false` when the name was not registered.
        ///
        /// # Errors
        /// Returns an internal error if the runtime state cannot be updated.
        pub fn $deregister_name(name: &str) -> Result<bool> {
            ensure_runtime_owner()?;
            let context = global_context();
            let mut state = context
                .write()
                .map_err(|error| FlowError::Internal(error.to_string()))?;
            Ok(state.$field.deregister(name))
        }
    };
}

macro_rules! scope_guardrail_registry_api {
    (
        $(#[$register_meta:meta])*
        $register_name:ident,
        $(#[$deregister_meta:meta])*
        $deregister_name:ident,
        $field:ident,
        $fn_type:ty
    ) => {
        $(#[$register_meta])*
        ///
        /// # Parameters
        /// - `scope_uuid`: UUID of the active scope that owns the middleware.
        /// - `name`: Unique middleware name within that scope.
        /// - `priority`: Lower values run earlier in the chain.
        /// - `guardrail`: Guardrail callback stored under `name`.
        ///
        /// # Returns
        /// A [`Result`] that is `Ok(())` when the guardrail was registered.
        ///
        /// # Errors
        /// Returns [`FlowError::NotFound`] when the scope is not active,
        /// [`FlowError::AlreadyExists`] when the name is already in use on
        /// that scope, or an internal error if the runtime owner check fails.
        pub fn $register_name(
            scope_uuid: &uuid::Uuid,
            name: &str,
            priority: i32,
            guardrail: $fn_type,
        ) -> Result<()> {
            ensure_runtime_owner()?;
            let scope_stack = current_scope_stack();
            let mut guard = scope_stack.write().expect("scope stack lock poisoned");
            let registries = guard
                .local_registries_mut(scope_uuid)
                .ok_or_else(|| FlowError::NotFound(format!("scope {scope_uuid} not found")))?;
            registries
                .$field
                .register(
                    Guardrail::new(name, priority, guardrail.into()),
                )
                .map_err(FlowError::AlreadyExists)
        }

        $(#[$deregister_meta])*
        ///
        /// # Parameters
        /// - `scope_uuid`: UUID of the active scope that owns the middleware.
        /// - `name`: Scope-local middleware name to remove.
        ///
        /// # Returns
        /// A [`Result`] containing `true` when a guardrail was removed and
        /// `false` when the name was not registered on that scope.
        ///
        /// # Errors
        /// Returns [`FlowError::NotFound`] when the scope is not active or an
        /// internal error if the runtime owner check fails.
        pub fn $deregister_name(scope_uuid: &uuid::Uuid, name: &str) -> Result<bool> {
            ensure_runtime_owner()?;
            let scope_stack = current_scope_stack();
            let mut guard = scope_stack.write().expect("scope stack lock poisoned");
            let registries = guard
                .local_registries_mut(scope_uuid)
                .ok_or_else(|| FlowError::NotFound(format!("scope {scope_uuid} not found")))?;
            Ok(registries.$field.deregister(name))
        }
    };
}

macro_rules! scope_intercept_registry_api {
    (
        $(#[$register_meta:meta])*
        $register_name:ident,
        $(#[$deregister_meta:meta])*
        $deregister_name:ident,
        $field:ident,
        $fn_type:ty
    ) => {
        $(#[$register_meta])*
        ///
        /// # Parameters
        /// - `scope_uuid`: UUID of the active scope that owns the middleware.
        /// - `name`: Unique middleware name within that scope.
        /// - `priority`: Lower values run earlier in the chain.
        /// - `break_chain`: Whether the intercept should stop later request
        ///   intercepts after it returns.
        /// - `callable`: Intercept callback stored under `name`.
        ///
        /// # Returns
        /// A [`Result`] that is `Ok(())` when the intercept was registered.
        ///
        /// # Errors
        /// Returns [`FlowError::NotFound`] when the scope is not active,
        /// [`FlowError::AlreadyExists`] when the name is already in use on
        /// that scope, or an internal error if the runtime owner check fails.
        pub fn $register_name(
            scope_uuid: &uuid::Uuid,
            name: &str,
            priority: i32,
            break_chain: bool,
            callable: $fn_type,
        ) -> Result<()> {
            ensure_runtime_owner()?;
            let scope_stack = current_scope_stack();
            let mut guard = scope_stack.write().expect("scope stack lock poisoned");
            let registries = guard
                .local_registries_mut(scope_uuid)
                .ok_or_else(|| FlowError::NotFound(format!("scope {scope_uuid} not found")))?;
            registries
                .$field
                .register(
                    Intercept::new(name, priority, RequestIntercept::new(break_chain, callable)),
                )
                .map_err(FlowError::AlreadyExists)
        }

        $(#[$deregister_meta])*
        ///
        /// # Parameters
        /// - `scope_uuid`: UUID of the active scope that owns the middleware.
        /// - `name`: Scope-local middleware name to remove.
        ///
        /// # Returns
        /// A [`Result`] containing `true` when an intercept was removed and
        /// `false` when the name was not registered on that scope.
        ///
        /// # Errors
        /// Returns [`FlowError::NotFound`] when the scope is not active or an
        /// internal error if the runtime owner check fails.
        pub fn $deregister_name(scope_uuid: &uuid::Uuid, name: &str) -> Result<bool> {
            ensure_runtime_owner()?;
            let scope_stack = current_scope_stack();
            let mut guard = scope_stack.write().expect("scope stack lock poisoned");
            let registries = guard
                .local_registries_mut(scope_uuid)
                .ok_or_else(|| FlowError::NotFound(format!("scope {scope_uuid} not found")))?;
            Ok(registries.$field.deregister(name))
        }
    };
}

macro_rules! scope_execution_registry_api {
    (
        $(#[$register_meta:meta])*
        $register_name:ident,
        $(#[$deregister_meta:meta])*
        $deregister_name:ident,
        $field:ident,
        $fn_type:ty
    ) => {
        $(#[$register_meta])*
        ///
        /// # Parameters
        /// - `scope_uuid`: UUID of the active scope that owns the middleware.
        /// - `name`: Unique middleware name within that scope.
        /// - `priority`: Lower values run earlier in the chain.
        /// - `callable`: Execution intercept callback stored under `name`.
        ///
        /// # Returns
        /// A [`Result`] that is `Ok(())` when the intercept was registered.
        ///
        /// # Errors
        /// Returns [`FlowError::NotFound`] when the scope is not active,
        /// [`FlowError::AlreadyExists`] when the name is already in use on
        /// that scope, or an internal error if the runtime owner check fails.
        pub fn $register_name(
            scope_uuid: &uuid::Uuid,
            name: &str,
            priority: i32,
            callable: $fn_type,
        ) -> Result<()> {
            ensure_runtime_owner()?;
            let scope_stack = current_scope_stack();
            let mut guard = scope_stack.write().expect("scope stack lock poisoned");
            let registries = guard
                .local_registries_mut(scope_uuid)
                .ok_or_else(|| FlowError::NotFound(format!("scope {scope_uuid} not found")))?;
            registries
                .$field
                .register(ExecutionIntercept::new(name, priority, callable))
                .map_err(FlowError::AlreadyExists)
        }

        $(#[$deregister_meta])*
        ///
        /// # Parameters
        /// - `scope_uuid`: UUID of the active scope that owns the middleware.
        /// - `name`: Scope-local middleware name to remove.
        ///
        /// # Returns
        /// A [`Result`] containing `true` when an execution intercept was
        /// removed and `false` when the name was not registered on that scope.
        ///
        /// # Errors
        /// Returns [`FlowError::NotFound`] when the scope is not active or an
        /// internal error if the runtime owner check fails.
        pub fn $deregister_name(scope_uuid: &uuid::Uuid, name: &str) -> Result<bool> {
            ensure_runtime_owner()?;
            let scope_stack = current_scope_stack();
            let mut guard = scope_stack.write().expect("scope stack lock poisoned");
            let registries = guard
                .local_registries_mut(scope_uuid)
                .ok_or_else(|| FlowError::NotFound(format!("scope {scope_uuid} not found")))?;
            Ok(registries.$field.deregister(name))
        }
    };
}

global_guardrail_registry_api!(
    /// Register a global mark event sanitizer.
    register_mark_sanitize_guardrail,
    /// Deregister a global mark event sanitizer.
    deregister_mark_sanitize_guardrail,
    mark_sanitize_guardrails,
    EventSanitizeFn
);

/// Register a global Event metadata injector.
///
/// Injectors run in ascending priority order on every Event before Event
/// sanitizers. Returned metadata is insert-only.
pub fn register_event_metadata_injector(
    name: &str,
    priority: i32,
    injector: EventMetadataInjectorFn,
) -> Result<()> {
    ensure_runtime_owner()?;
    let context = global_context();
    let mut state = context
        .write()
        .map_err(|error| FlowError::Internal(error.to_string()))?;
    state
        .event_metadata_injectors
        .register(EventMetadataInjector::new(name, priority, injector))
        .map_err(FlowError::AlreadyExists)
}

/// Deregister a global Event metadata injector.
pub fn deregister_event_metadata_injector(name: &str) -> Result<bool> {
    ensure_runtime_owner()?;
    let context = global_context();
    let mut state = context
        .write()
        .map_err(|error| FlowError::Internal(error.to_string()))?;
    Ok(state.event_metadata_injectors.deregister(name))
}

global_guardrail_registry_api!(
    /// Register a global scope-start event sanitizer.
    register_scope_sanitize_start_guardrail,
    /// Deregister a global scope-start event sanitizer.
    deregister_scope_sanitize_start_guardrail,
    scope_sanitize_start_guardrails,
    EventSanitizeFn
);
global_guardrail_registry_api!(
    /// Register a global scope-end event sanitizer.
    register_scope_sanitize_end_guardrail,
    /// Deregister a global scope-end event sanitizer.
    deregister_scope_sanitize_end_guardrail,
    scope_sanitize_end_guardrails,
    EventSanitizeFn
);

global_guardrail_registry_api!(
    /// Register a global tool sanitize-request guardrail.
    /// The guardrail rewrites only the tool input recorded on emitted start
    /// events.
    register_tool_sanitize_request_guardrail,
    /// Deregister a global tool sanitize-request guardrail.
    deregister_tool_sanitize_request_guardrail,
    tool_sanitize_request_guardrails,
    ToolSanitizeFn
);
global_guardrail_registry_api!(
    /// Register a global tool sanitize-response guardrail.
    /// The guardrail rewrites only the tool output recorded on emitted end
    /// events.
    register_tool_sanitize_response_guardrail,
    /// Deregister a global tool sanitize-response guardrail.
    deregister_tool_sanitize_response_guardrail,
    tool_sanitize_response_guardrails,
    ToolSanitizeFn
);
global_guardrail_registry_api!(
    /// Register a global tool conditional-execution guardrail.
    /// The guardrail can block tool execution before intercepts or the tool
    /// callback run.
    register_tool_conditional_execution_guardrail,
    /// Deregister a global tool conditional-execution guardrail.
    deregister_tool_conditional_execution_guardrail,
    tool_conditional_execution_guardrails,
    ToolConditionalFn
);
global_intercept_registry_api!(
    /// Register a global tool request intercept.
    /// Request intercepts can rewrite tool arguments before execution.
    register_tool_request_intercept,
    /// Deregister a global tool request intercept.
    deregister_tool_request_intercept,
    tool_request_intercepts,
    ToolInterceptFn
);
global_execution_registry_api!(
    /// Register a global tool execution intercept that receives the full
    /// [`ToolExecutionContext`](nemo_relay_types::api::runtime::ToolExecutionContext), including the managed `tool_call_id`.
    /// Execution intercepts can wrap or replace the tool callback. Each
    /// callback returns a canonical tool execution outcome, while its
    /// continuation resolves to the downstream
    /// [`ToolExecutionResult`](crate::api::tool::ToolExecutionResult).
    register_tool_execution_intercept,
    /// Deregister a global tool execution intercept.
    deregister_tool_execution_intercept,
    tool_execution_intercepts,
    ToolExecutionFn
);

global_guardrail_registry_api!(
    /// Register a global LLM sanitize-request guardrail.
    /// The guardrail rewrites only the request payload recorded on emitted
    /// start events.
    register_llm_sanitize_request_guardrail,
    /// Deregister a global LLM sanitize-request guardrail.
    deregister_llm_sanitize_request_guardrail,
    llm_sanitize_request_guardrails,
    LlmSanitizeRequestFn
);
global_guardrail_registry_api!(
    /// Register a global LLM sanitize-response guardrail.
    /// The guardrail rewrites only the response payload recorded on emitted
    /// end events.
    register_llm_sanitize_response_guardrail,
    /// Deregister a global LLM sanitize-response guardrail.
    deregister_llm_sanitize_response_guardrail,
    llm_sanitize_response_guardrails,
    LlmSanitizeResponseFn
);
global_guardrail_registry_api!(
    /// Register a global LLM conditional-execution guardrail.
    /// The guardrail can block LLM execution before intercepts or the provider
    /// callback run.
    register_llm_conditional_execution_guardrail,
    /// Deregister a global LLM conditional-execution guardrail.
    deregister_llm_conditional_execution_guardrail,
    llm_conditional_execution_guardrails,
    LlmConditionalFn
);
global_intercept_registry_api!(
    /// Register a global LLM request intercept.
    /// Request intercepts can rewrite or annotate the outgoing LLM request and
    /// schedule lifecycle marks for the resulting LLM scope.
    register_llm_request_intercept,
    /// Deregister a global LLM request intercept.
    deregister_llm_request_intercept,
    llm_request_intercepts,
    LlmRequestInterceptFn
);
global_execution_registry_api!(
    /// Register a global LLM execution intercept.
    /// Execution intercepts can wrap or replace the non-streaming provider
    /// callback.
    register_llm_execution_intercept,
    /// Deregister a global LLM execution intercept.
    deregister_llm_execution_intercept,
    llm_execution_intercepts,
    LlmExecutionFn
);
global_execution_registry_api!(
    /// Register a global streaming LLM execution intercept.
    /// Execution intercepts can wrap or replace the streaming provider
    /// callback.
    register_llm_stream_execution_intercept,
    /// Deregister a global streaming LLM execution intercept.
    deregister_llm_stream_execution_intercept,
    llm_stream_execution_intercepts,
    LlmStreamExecutionFn
);

scope_guardrail_registry_api!(
    /// Register a scope-local mark event sanitizer.
    scope_register_mark_sanitize_guardrail,
    /// Deregister a scope-local mark event sanitizer.
    scope_deregister_mark_sanitize_guardrail,
    mark_sanitize_guardrails,
    EventSanitizeFn
);

/// Register an Event metadata injector owned by an active scope.
pub fn scope_register_event_metadata_injector(
    scope_uuid: &uuid::Uuid,
    name: &str,
    priority: i32,
    injector: EventMetadataInjectorFn,
) -> Result<()> {
    ensure_runtime_owner()?;
    let scope_stack = current_scope_stack();
    let mut guard = scope_stack.write().expect("scope stack lock poisoned");
    let registries = guard
        .local_registries_mut(scope_uuid)
        .ok_or_else(|| FlowError::NotFound(format!("scope {scope_uuid} not found")))?;
    registries
        .event_metadata_injectors
        .register(EventMetadataInjector::new(name, priority, injector))
        .map_err(FlowError::AlreadyExists)
}

/// Deregister an Event metadata injector owned by an active scope.
pub fn scope_deregister_event_metadata_injector(
    scope_uuid: &uuid::Uuid,
    name: &str,
) -> Result<bool> {
    ensure_runtime_owner()?;
    let scope_stack = current_scope_stack();
    let mut guard = scope_stack.write().expect("scope stack lock poisoned");
    let registries = guard
        .local_registries_mut(scope_uuid)
        .ok_or_else(|| FlowError::NotFound(format!("scope {scope_uuid} not found")))?;
    Ok(registries.event_metadata_injectors.deregister(name))
}
scope_guardrail_registry_api!(
    /// Register a scope-local scope-start event sanitizer.
    scope_register_scope_sanitize_start_guardrail,
    /// Deregister a scope-local scope-start event sanitizer.
    scope_deregister_scope_sanitize_start_guardrail,
    scope_sanitize_start_guardrails,
    EventSanitizeFn
);
scope_guardrail_registry_api!(
    /// Register a scope-local scope-end event sanitizer.
    scope_register_scope_sanitize_end_guardrail,
    /// Deregister a scope-local scope-end event sanitizer.
    scope_deregister_scope_sanitize_end_guardrail,
    scope_sanitize_end_guardrails,
    EventSanitizeFn
);

scope_guardrail_registry_api!(
    /// Register a scope-local tool sanitize-request guardrail.
    /// The guardrail rewrites only tool input emitted under the owning scope.
    scope_register_tool_sanitize_request_guardrail,
    /// Deregister a scope-local tool sanitize-request guardrail.
    scope_deregister_tool_sanitize_request_guardrail,
    tool_sanitize_request_guardrails,
    ToolSanitizeFn
);
scope_guardrail_registry_api!(
    /// Register a scope-local tool sanitize-response guardrail.
    /// The guardrail rewrites only tool output emitted under the owning scope.
    scope_register_tool_sanitize_response_guardrail,
    /// Deregister a scope-local tool sanitize-response guardrail.
    scope_deregister_tool_sanitize_response_guardrail,
    tool_sanitize_response_guardrails,
    ToolSanitizeFn
);
scope_guardrail_registry_api!(
    /// Register a scope-local tool conditional-execution guardrail.
    /// The guardrail can block tool execution inside the owning scope.
    scope_register_tool_conditional_execution_guardrail,
    /// Deregister a scope-local tool conditional-execution guardrail.
    scope_deregister_tool_conditional_execution_guardrail,
    tool_conditional_execution_guardrails,
    ToolConditionalFn
);
scope_intercept_registry_api!(
    /// Register a scope-local tool request intercept.
    /// Request intercepts can rewrite tool arguments inside the owning scope.
    scope_register_tool_request_intercept,
    /// Deregister a scope-local tool request intercept.
    scope_deregister_tool_request_intercept,
    tool_request_intercepts,
    ToolInterceptFn
);
scope_execution_registry_api!(
    /// Register a scope-local tool execution intercept that receives the full
    /// [`ToolExecutionContext`](nemo_relay_types::api::runtime::ToolExecutionContext), including the managed `tool_call_id`.
    /// Execution intercepts can wrap or replace the tool callback inside the
    /// owning scope. Each callback returns a canonical tool execution outcome,
    /// while its continuation resolves to the downstream
    /// [`ToolExecutionResult`](crate::api::tool::ToolExecutionResult).
    scope_register_tool_execution_intercept,
    /// Deregister a scope-local tool execution intercept.
    scope_deregister_tool_execution_intercept,
    tool_execution_intercepts,
    ToolExecutionFn
);

scope_guardrail_registry_api!(
    /// Register a scope-local LLM sanitize-request guardrail.
    /// The guardrail rewrites only request payloads emitted under the owning
    /// scope.
    scope_register_llm_sanitize_request_guardrail,
    /// Deregister a scope-local LLM sanitize-request guardrail.
    scope_deregister_llm_sanitize_request_guardrail,
    llm_sanitize_request_guardrails,
    LlmSanitizeRequestFn
);
scope_guardrail_registry_api!(
    /// Register a scope-local LLM sanitize-response guardrail.
    /// The guardrail rewrites only response payloads emitted under the owning
    /// scope.
    scope_register_llm_sanitize_response_guardrail,
    /// Deregister a scope-local LLM sanitize-response guardrail.
    scope_deregister_llm_sanitize_response_guardrail,
    llm_sanitize_response_guardrails,
    LlmSanitizeResponseFn
);
scope_guardrail_registry_api!(
    /// Register a scope-local LLM conditional-execution guardrail.
    /// The guardrail can block LLM execution inside the owning scope.
    scope_register_llm_conditional_execution_guardrail,
    /// Deregister a scope-local LLM conditional-execution guardrail.
    scope_deregister_llm_conditional_execution_guardrail,
    llm_conditional_execution_guardrails,
    LlmConditionalFn
);
scope_intercept_registry_api!(
    /// Register a scope-local LLM request intercept.
    /// Request intercepts can rewrite or annotate LLM requests inside the
    /// owning scope and schedule lifecycle marks for the resulting LLM scope.
    scope_register_llm_request_intercept,
    /// Deregister a scope-local LLM request intercept.
    scope_deregister_llm_request_intercept,
    llm_request_intercepts,
    LlmRequestInterceptFn
);
scope_execution_registry_api!(
    /// Register a scope-local LLM execution intercept.
    /// Execution intercepts can wrap or replace the non-streaming provider
    /// callback inside the owning scope.
    scope_register_llm_execution_intercept,
    /// Deregister a scope-local LLM execution intercept.
    scope_deregister_llm_execution_intercept,
    llm_execution_intercepts,
    LlmExecutionFn
);
scope_execution_registry_api!(
    /// Register a scope-local streaming LLM execution intercept.
    /// Execution intercepts can wrap or replace the streaming provider
    /// callback inside the owning scope.
    scope_register_llm_stream_execution_intercept,
    /// Deregister a scope-local streaming LLM execution intercept.
    scope_deregister_llm_stream_execution_intercept,
    llm_stream_execution_intercepts,
    LlmStreamExecutionFn
);

/// Status, error, and outcome keys that conditional-guardrail registration
/// metadata cannot set. Relay owns these keys on guardrail scope events.
const RESERVED_CONDITIONAL_GUARDRAIL_STATUS_KEYS: [&str; 5] = [
    "otel.status_code",
    "otel.status_description",
    "error.type",
    "exception.type",
    nemo_relay_types::api::event::GUARDRAIL_OUTCOME_METADATA_KEY,
];

/// Session identity keys that conditional-guardrail registration metadata
/// cannot set.
///
/// Exporters read these keys to attribute a trace to a session, user, agent,
/// or conversation, so they must come from the call.
const RESERVED_CONDITIONAL_GUARDRAIL_IDENTITY_KEYS: [&str; 6] = [
    "session_id",
    "user_id",
    "agent_kind",
    "conversation_id",
    "thread_id",
    "gen_ai.conversation.id",
];

/// Container keys that conditional-guardrail registration metadata cannot set.
///
/// The GenAI exporter also searches these objects for session identity keys,
/// so a registration could otherwise add identity keys inside them.
const RESERVED_CONDITIONAL_GUARDRAIL_CONTAINER_KEYS: [&str; 3] = ["usage", "request", "response"];

/// Validate optional conditional-guardrail registration metadata.
///
/// Metadata must be a JSON object within the runtime depth limit. It must not
/// set a key in [`RESERVED_CONDITIONAL_GUARDRAIL_STATUS_KEYS`],
/// [`RESERVED_CONDITIONAL_GUARDRAIL_IDENTITY_KEYS`], or
/// [`RESERVED_CONDITIONAL_GUARDRAIL_CONTAINER_KEYS`]. An empty object is
/// treated as no metadata so emitted events stay unchanged.
fn conditional_guardrail_metadata(metadata: Option<Json>) -> Result<Option<Arc<Json>>> {
    let Some(mut metadata) = metadata else {
        return Ok(None);
    };
    // Check depth first: it discards an over-deep value iteratively, so the
    // error returns below never drop deeply nested JSON recursively.
    crate::json::enforce_json_depth([&mut metadata])?;
    let Json::Object(object) = metadata else {
        return Err(FlowError::InvalidArgument(
            "conditional guardrail metadata must be a JSON object".to_string(),
        ));
    };
    if object.is_empty() {
        return Ok(None);
    }
    if let Some(key) = RESERVED_CONDITIONAL_GUARDRAIL_STATUS_KEYS
        .iter()
        .chain(&RESERVED_CONDITIONAL_GUARDRAIL_IDENTITY_KEYS)
        .chain(&RESERVED_CONDITIONAL_GUARDRAIL_CONTAINER_KEYS)
        .find(|key| object.contains_key(**key))
    {
        return Err(FlowError::InvalidArgument(format!(
            "conditional guardrail metadata must not set reserved key '{key}'"
        )));
    }
    Ok(Some(Arc::new(Json::Object(object))))
}

/// Validate conditional-guardrail registration metadata without registering.
///
/// Language bindings call this before registering so they can report invalid
/// metadata separately from other registration failures. Registration runs
/// the same validation.
///
/// # Returns
/// The metadata to register: `None` for absent or empty metadata, otherwise
/// the unchanged JSON object.
///
/// # Errors
/// Returns [`FlowError::InvalidArgument`] when `metadata` exceeds the JSON
/// depth limit, is not a JSON object, or sets a reserved key.
#[doc(hidden)]
pub fn validate_conditional_guardrail_metadata(metadata: Option<Json>) -> Result<Option<Json>> {
    conditional_guardrail_metadata(metadata).map(|metadata| metadata.map(Arc::unwrap_or_clone))
}

fn register_global_conditional_guardrail<F>(
    name: &str,
    priority: i32,
    callback: F,
    metadata: Option<Json>,
    registry: impl FnOnce(
        &mut crate::api::runtime::NemoRelayContextState,
    ) -> &mut SortedRegistry<Guardrail<ConditionalGuardrail<F>>>,
) -> Result<()>
where
    F: Clone,
{
    // Validate first: an earlier error return would drop unvalidated, possibly
    // deeply nested metadata recursively.
    let metadata = conditional_guardrail_metadata(metadata)?;
    ensure_runtime_owner()?;
    let context = global_context();
    let mut state = context
        .write()
        .map_err(|error| FlowError::Internal(error.to_string()))?;
    registry(&mut state)
        .register(Guardrail::new(
            name,
            priority,
            ConditionalGuardrail { callback, metadata },
        ))
        .map_err(FlowError::AlreadyExists)
}

fn register_scope_conditional_guardrail<F>(
    scope_uuid: &uuid::Uuid,
    name: &str,
    priority: i32,
    callback: F,
    metadata: Option<Json>,
    registry: impl FnOnce(
        &mut ScopeLocalRegistries,
    ) -> &mut SortedRegistry<Guardrail<ConditionalGuardrail<F>>>,
) -> Result<()>
where
    F: Clone,
{
    // Validate first: an earlier error return would drop unvalidated, possibly
    // deeply nested metadata recursively.
    let metadata = conditional_guardrail_metadata(metadata)?;
    ensure_runtime_owner()?;
    let scope_stack = current_scope_stack();
    let mut guard = scope_stack.write().expect("scope stack lock poisoned");
    let registries = guard
        .local_registries_mut(scope_uuid)
        .ok_or_else(|| FlowError::NotFound(format!("scope {scope_uuid} not found")))?;
    registry(registries)
        .register(Guardrail::new(
            name,
            priority,
            ConditionalGuardrail { callback, metadata },
        ))
        .map_err(FlowError::AlreadyExists)
}

/// Register a global tool conditional-execution guardrail with metadata.
///
/// Behaves like [`register_tool_conditional_execution_guardrail`] and also
/// adds `metadata` to the metadata of every guardrail scope this guardrail
/// emits. Call metadata keys take precedence over registration metadata keys
/// with the same name. `null` call metadata counts as absent. Other call
/// metadata that is not a JSON object is kept unchanged, except on the end
/// event of a rejected or failed guardrail, which carries the error status.
///
/// # Parameters
/// - `name`: Unique middleware name in the global registry.
/// - `priority`: Lower values run earlier in the chain.
/// - `guardrail`: Guardrail callback stored under `name`.
/// - `metadata`: Optional JSON object, such as a policy ID and version.
///
/// # Returns
/// A [`Result`] that is `Ok(())` when the guardrail was registered.
///
/// # Errors
/// Returns [`FlowError::InvalidArgument`] when `metadata` is not a JSON
/// object, exceeds the JSON depth limit, or sets a reserved key,
/// [`FlowError::AlreadyExists`] when the name is already in use, or an
/// internal error if the runtime state cannot be updated.
pub fn register_tool_conditional_execution_guardrail_with_metadata(
    name: &str,
    priority: i32,
    guardrail: ToolConditionalFn,
    metadata: Option<Json>,
) -> Result<()> {
    register_global_conditional_guardrail(name, priority, guardrail, metadata, |state| {
        &mut state.tool_conditional_execution_guardrails
    })
}

/// Register a global LLM conditional-execution guardrail with metadata.
///
/// Behaves like [`register_llm_conditional_execution_guardrail`] and also adds
/// `metadata` to the metadata of every guardrail scope this guardrail emits.
/// Call metadata keys take precedence over registration metadata keys with
/// the same name. `null` call metadata counts as absent. Other call metadata
/// that is not a JSON object is kept unchanged, except on the end event of a
/// rejected or failed guardrail, which carries the error status.
///
/// # Parameters
/// - `name`: Unique middleware name in the global registry.
/// - `priority`: Lower values run earlier in the chain.
/// - `guardrail`: Guardrail callback stored under `name`.
/// - `metadata`: Optional JSON object, such as a policy ID and version.
///
/// # Returns
/// A [`Result`] that is `Ok(())` when the guardrail was registered.
///
/// # Errors
/// Returns [`FlowError::InvalidArgument`] when `metadata` is not a JSON
/// object, exceeds the JSON depth limit, or sets a reserved key,
/// [`FlowError::AlreadyExists`] when the name is already in use, or an
/// internal error if the runtime state cannot be updated.
pub fn register_llm_conditional_execution_guardrail_with_metadata(
    name: &str,
    priority: i32,
    guardrail: LlmConditionalFn,
    metadata: Option<Json>,
) -> Result<()> {
    register_global_conditional_guardrail(name, priority, guardrail, metadata, |state| {
        &mut state.llm_conditional_execution_guardrails
    })
}

/// Register a scope-local tool conditional-execution guardrail with metadata.
///
/// Behaves like [`scope_register_tool_conditional_execution_guardrail`] and
/// also adds `metadata` to the metadata of every guardrail scope this
/// guardrail emits. Call metadata keys take precedence over registration
/// metadata keys with the same name. `null` call metadata counts as absent.
/// Other call metadata that is not a JSON object is kept unchanged, except on
/// the end event of a rejected or failed guardrail, which carries the error
/// status.
///
/// # Parameters
/// - `scope_uuid`: UUID of the active scope that owns the middleware.
/// - `name`: Unique middleware name within that scope.
/// - `priority`: Lower values run earlier in the chain.
/// - `guardrail`: Guardrail callback stored under `name`.
/// - `metadata`: Optional JSON object, such as a policy ID and version.
///
/// # Returns
/// A [`Result`] that is `Ok(())` when the guardrail was registered.
///
/// # Errors
/// Returns [`FlowError::InvalidArgument`] when `metadata` is not a JSON
/// object, exceeds the JSON depth limit, or sets a reserved key,
/// [`FlowError::NotFound`] when the scope is not active,
/// [`FlowError::AlreadyExists`] when the name is already in use on that scope,
/// or an internal error if the runtime owner check fails.
pub fn scope_register_tool_conditional_execution_guardrail_with_metadata(
    scope_uuid: &uuid::Uuid,
    name: &str,
    priority: i32,
    guardrail: ToolConditionalFn,
    metadata: Option<Json>,
) -> Result<()> {
    register_scope_conditional_guardrail(
        scope_uuid,
        name,
        priority,
        guardrail,
        metadata,
        |registries| &mut registries.tool_conditional_execution_guardrails,
    )
}

/// Register a scope-local LLM conditional-execution guardrail with metadata.
///
/// Behaves like [`scope_register_llm_conditional_execution_guardrail`] and
/// also adds `metadata` to the metadata of every guardrail scope this
/// guardrail emits. Call metadata keys take precedence over registration
/// metadata keys with the same name. `null` call metadata counts as absent.
/// Other call metadata that is not a JSON object is kept unchanged, except on
/// the end event of a rejected or failed guardrail, which carries the error
/// status.
///
/// # Parameters
/// - `scope_uuid`: UUID of the active scope that owns the middleware.
/// - `name`: Unique middleware name within that scope.
/// - `priority`: Lower values run earlier in the chain.
/// - `guardrail`: Guardrail callback stored under `name`.
/// - `metadata`: Optional JSON object, such as a policy ID and version.
///
/// # Returns
/// A [`Result`] that is `Ok(())` when the guardrail was registered.
///
/// # Errors
/// Returns [`FlowError::InvalidArgument`] when `metadata` is not a JSON
/// object, exceeds the JSON depth limit, or sets a reserved key,
/// [`FlowError::NotFound`] when the scope is not active,
/// [`FlowError::AlreadyExists`] when the name is already in use on that scope,
/// or an internal error if the runtime owner check fails.
pub fn scope_register_llm_conditional_execution_guardrail_with_metadata(
    scope_uuid: &uuid::Uuid,
    name: &str,
    priority: i32,
    guardrail: LlmConditionalFn,
    metadata: Option<Json>,
) -> Result<()> {
    register_scope_conditional_guardrail(
        scope_uuid,
        name,
        priority,
        guardrail,
        metadata,
        |registries| &mut registries.llm_conditional_execution_guardrails,
    )
}
