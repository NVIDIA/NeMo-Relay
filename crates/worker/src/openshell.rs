// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! OpenShell hook contracts and worker component registration.

use std::future::Future;

pub use nemo_relay_types::api::openshell::*;

/// A registration view borrowing one worker plugin component's context.
pub struct Registration<'registration> {
    context: &'registration mut crate::PluginContext,
}

impl Registration<'_> {
    /// Register a named OpenShell check with the component's existing ownership.
    pub fn register_check<F, Fut>(&mut self, name: &str, callback: F)
    where
        F: Fn(HookInput) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = crate::Result<HookOutcome>> + Send + 'static,
    {
        self.context.register_openshell_check(name, callback);
    }
}

impl crate::PluginContext {
    /// Access this component's OpenShell hook registrations.
    pub fn openshell(&mut self) -> Registration<'_> {
        Registration { context: self }
    }
}
