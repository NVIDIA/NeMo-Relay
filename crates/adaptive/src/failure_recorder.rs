// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded admission for the adaptive crate's fixed failure catalogues.

use std::num::NonZeroU64;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use nemo_relay_diagnostics::{
    ComponentRecorder, ComponentRegistration, DiagnosticAvailability, DiagnosticError,
    DiagnosticOutcome, Diagnostics, ExtensionHandle, ExtensionRegistration, FailureClass,
    Observation,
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
    admission: Mutex<Admission<N>>,
}

struct Admission<const N: usize> {
    retry_after: Option<Instant>,
    overflow: [bool; N],
}

impl<const N: usize> State<N> {
    fn recorder(&self, operation: usize) -> Option<(&ComponentRecorder, Option<ExtensionHandle>)> {
        self.descriptors[operation]?;
        let code = &self.codes[operation];
        if let Some(handle) = code.get() {
            return Some((self.component.get()?, Some(*handle)));
        }
        let mut admission = self.admission.lock().unwrap_or_else(|e| e.into_inner());
        self.register_missing(code, &mut admission);
        // Only capacity rejection permits a summary without an extension handle.
        if code.get().is_none() && !admission.overflow[operation] {
            return None;
        }
        Some((self.component.get()?, code.get().copied()))
    }

    fn register_missing(
        &self,
        requested: &OnceLock<ExtensionHandle>,
        admission: &mut Admission<N>,
    ) {
        // The first caller admits the component and its codes. Recheck after
        // acquiring the lock in case another caller admitted the requested code.
        let now = Instant::now();
        if requested.get().is_some() || admission.retry_after.is_some_and(|deadline| now < deadline)
        {
            return;
        }
        admission.retry_after = Some(now + ADMISSION_RETRY_INTERVAL);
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
        for (index, (descriptor, slot)) in self.descriptors.iter().zip(&self.codes).enumerate() {
            let Some((name, description)) = descriptor else {
                continue;
            };
            if slot.get().is_some() {
                continue;
            }
            match component.register_extension(ExtensionRegistration {
                namespace: self.namespace,
                name,
                description,
                allowed_classes: &[FailureClass::InvalidState, FailureClass::ExecutionFailed],
                outcome: DiagnosticOutcome::Failure,
            }) {
                Ok(Some(handle)) => {
                    let _ = slot.set(handle);
                }
                Err(DiagnosticError::KeyCapacity | DiagnosticError::MetadataCapacity) => {
                    admission.overflow[index] = true
                }
                _ => admission.overflow[index] = false,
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
            admission: Mutex::new(Admission {
                retry_after: None,
                overflow: [false; N],
            }),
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
                let Some(code) = code else {
                    return Observation::classification_overflow(
                        DiagnosticOutcome::Failure,
                        NonZeroU64::MIN,
                    );
                };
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
