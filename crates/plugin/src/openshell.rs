// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! OpenShell contracts and native component registration.

use std::future::Future;

pub use nemo_relay_types::api::openshell::*;

/// A registration view borrowing one native plugin component's context.
pub struct Registration<'registration, 'component> {
    context: &'registration mut crate::checked::PluginContext<'component>,
}

impl Registration<'_, '_> {
    /// Register a named OpenShell check with the component's existing ownership.
    pub fn register_check<F, Fut>(&mut self, name: &str, callback: F) -> crate::Result<()>
    where
        F: Fn(HookInput) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = crate::Result<HookOutcome>> + Send + 'static,
    {
        self.context.register_openshell_check(name, callback)
    }
}

impl<'component> crate::checked::PluginContext<'component> {
    /// Access this component's OpenShell hook registrations.
    pub fn openshell(&mut self) -> Registration<'_, 'component> {
        Registration { context: self }
    }
}
