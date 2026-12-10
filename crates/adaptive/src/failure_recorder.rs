// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded admission for the adaptive crate's fixed failure catalogues.

use std::num::NonZeroU64;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use nemo_relay_diagnostics::{
    ComponentRecorder, ComponentRegistration, DiagnosticAvailability, DiagnosticOutcome,
    Diagnostics, ExtensionHandle, ExtensionRegistration, FailureClass, Observation,
};
use tokio::time::Instant;

const ADMISSION_RETRY_INTERVAL: Duration = Duration::from_secs(1);

type Code = (&'static str, &'static str);

#[derive(Clone)]
pub(crate) struct FailureRecorder<const N: usize>(Option<Arc<State<N>>>);

impl<const N: usize> Default for FailureRecorder<N> {
    fn default() -> Self {
        Self(None)
    }
}

struct State<const N: usize> {
    context: Diagnostics,
    component_key: &'static str,
    namespace: &'static str,
    descriptors: [Option<Code>; N],
    component: OnceLock<ComponentRecorder>,
    codes: [OnceLock<ExtensionHandle>; N],
    retry_after: Mutex<Option<Instant>>,
}

impl<const N: usize> State<N> {
    fn recorder(&self, operation: usize) -> Option<(&ComponentRecorder, ExtensionHandle)> {
        self.descriptors[operation]?;
        let code = &self.codes[operation];
        if code.get().is_none() {
            self.register_missing(code);
        }
        Some((self.component.get()?, *code.get()?))
    }

    fn register_missing(&self, requested: &OnceLock<ExtensionHandle>) {
        // The first caller admits the component and its codes. Recheck after
        // acquiring the lock in case another caller admitted the requested code.
        let mut retry_after = self.retry_after.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        if requested.get().is_some() || retry_after.is_some_and(|deadline| now < deadline) {
            return;
        }
        *retry_after = Some(now + ADMISSION_RETRY_INTERVAL);
        let component = match self.component.get() {
            Some(component) => component,
            None => {
                let Ok(component) = self
                    .context
                    .register_component(ComponentRegistration::new(self.component_key, &[]))
                else {
                    return;
                };
                self.component.get_or_init(|| component)
            }
        };
        for (descriptor, slot) in self.descriptors.iter().zip(&self.codes) {
            let Some((name, description)) = descriptor else {
                continue;
            };
            if slot.get().is_some() {
                continue;
            }
            if let Ok(Some(handle)) = component.register_extension(ExtensionRegistration {
                namespace: self.namespace,
                name,
                description,
                allowed_classes: &[FailureClass::InvalidState, FailureClass::ExecutionFailed],
                outcome: DiagnosticOutcome::Failure,
            }) {
                let _ = slot.set(handle);
            }
        }
    }
}

impl<const N: usize> FailureRecorder<N> {
    pub(crate) fn new(
        context: Option<&Diagnostics>,
        component_key: &'static str,
        namespace: &'static str,
        descriptors: [Option<Code>; N],
    ) -> Self {
        let Some(context) =
            context.filter(|c| c.reader().availability() == DiagnosticAvailability::Available)
        else {
            return Self::default();
        };
        Self(Some(Arc::new(State {
            context: context.clone(),
            component_key,
            namespace,
            descriptors,
            component: OnceLock::new(),
            codes: std::array::from_fn(|_| OnceLock::new()),
            retry_after: Mutex::default(),
        })))
    }

    pub(crate) fn admit(&self, operation: usize) {
        if let Some(state) = &self.0 {
            state.recorder(operation);
        }
    }

    pub(crate) fn record(
        &self,
        operation: usize,
        failure: impl FnOnce() -> (FailureClass, &'static str),
    ) {
        if let Some((component, code)) = self.0.as_ref().and_then(|state| state.recorder(operation))
        {
            let _ = component.record_without_projection_lazy(|| {
                let (class, detail) = failure();
                Observation::extension(
                    code,
                    Some(class),
                    DiagnosticOutcome::Failure,
                    detail,
                    NonZeroU64::MIN,
                )
            });
        }
    }
}
