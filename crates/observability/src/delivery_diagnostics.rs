// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::num::NonZeroU64;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use nemo_relay_diagnostics::{
    ComponentRecorder, ComponentRegistration, DiagnosticAvailability, DiagnosticOutcome,
    Diagnostics, ExtensionHandle, ExtensionRegistration, FailureClass, Observation,
};
use nemo_relay_plugin::component::PluginRegistrationContext;
use tokio::time::Instant;

#[derive(Clone, Copy)]
pub(crate) enum Operation {
    Serialize,
    Write,
    ConfigureWorker,
    Connect,
    Export,
    DropEvents,
    Flush,
    Close,
    RenderDestination,
    Upload,
    WriteFallback,
    RejectItems,
}

impl Operation {
    const ATOF: &'static [Self] = &[
        Self::Serialize,
        Self::Write,
        Self::ConfigureWorker,
        Self::Connect,
        Self::Export,
        Self::DropEvents,
        Self::Flush,
        Self::Close,
    ];
    const ATIF: &'static [Self] = &[
        Self::Serialize,
        Self::Write,
        Self::RenderDestination,
        Self::Upload,
        Self::WriteFallback,
    ];
    const OTEL: &'static [Self] = &[Self::Export, Self::RejectItems];
    const COUNT: usize = Self::RejectItems as usize + 1;

    fn descriptor(self) -> (&'static str, &'static str) {
        match self {
            Self::Serialize => ("serialization_failed", "Failed to prepare output"),
            Self::Write => (
                "file_write_failed",
                "Failed to write output to a local file",
            ),
            Self::ConfigureWorker => ("worker_disabled", "Delivery worker became unavailable"),
            Self::Connect => ("connect_failed", "Failed to connect to the receiver"),
            Self::Export => ("export_failed", "Failed to export output"),
            Self::DropEvents => ("events_dropped", "Events permanently dropped"),
            Self::Flush => ("flush_failed", "Failed to flush pending output"),
            Self::Close => ("close_failed", "Failed to close the delivery stream"),
            Self::RenderDestination => (
                "destination_render_failed",
                "Failed to render a destination",
            ),
            Self::Upload => ("upload_failed", "Failed to upload output to remote storage"),
            Self::WriteFallback => (
                "fallback_write_failed",
                "Failed to write the local recovery file",
            ),
            Self::RejectItems => (
                "items_rejected",
                "Items rejected in a successful export response",
            ),
        }
    }
}

const RETRY_INTERVAL: Duration = Duration::from_secs(1);
const CLASSES: &[FailureClass] = &[
    FailureClass::Authentication,
    FailureClass::ExecutionFailed,
    FailureClass::Internal,
    FailureClass::InvalidState,
    FailureClass::Io,
    FailureClass::PermissionDenied,
    FailureClass::ResourceExhausted,
    FailureClass::Timeout,
    FailureClass::Unavailable,
];

#[derive(Clone, Default)]
pub(crate) struct DeliveryDiagnostics(Option<Arc<State>>);

impl std::fmt::Debug for DeliveryDiagnostics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeliveryDiagnostics")
            .field("enabled", &self.0.is_some())
            .finish()
    }
}

struct State {
    context: Diagnostics,
    key: &'static str,
    operations: &'static [Operation],
    component: OnceLock<ComponentRecorder>,
    codes: [OnceLock<ExtensionHandle>; Operation::COUNT],
    retry_after: Mutex<Option<Instant>>,
}

impl State {
    fn admit(&self, requested: Operation) {
        let mut retry_after = self.retry_after.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        if self.codes[requested as usize].get().is_some()
            || retry_after.is_some_and(|deadline| now < deadline)
        {
            return;
        }
        *retry_after = Some(now + RETRY_INTERVAL);
        let component = match self.component.get() {
            Some(component) => component,
            None => {
                let Ok(component) = self
                    .context
                    .register_component(ComponentRegistration::new(self.key, &[]))
                else {
                    return;
                };
                self.component.get_or_init(|| component)
            }
        };
        for &operation in self.operations {
            let slot = &self.codes[operation as usize];
            if slot.get().is_some() {
                continue;
            }
            let (name, description) = operation.descriptor();
            if let Ok(Some(handle)) = component.register_extension(ExtensionRegistration {
                namespace: "exporter_delivery",
                name,
                description,
                allowed_classes: CLASSES,
                outcome: DiagnosticOutcome::Failure,
            }) {
                let _ = slot.set(handle);
            }
        }
    }
}

impl DeliveryDiagnostics {
    pub(crate) fn atof(ctx: &dyn PluginRegistrationContext) -> Self {
        Self::new(ctx, "observability.atof.delivery", Operation::ATOF)
    }

    pub(crate) fn atif(ctx: &dyn PluginRegistrationContext) -> Self {
        Self::new(ctx, "observability.atif.delivery", Operation::ATIF)
    }

    pub(crate) fn otel(ctx: &dyn PluginRegistrationContext, key: &'static str) -> Self {
        Self::new(ctx, key, Operation::OTEL)
    }

    fn new(
        ctx: &dyn PluginRegistrationContext,
        key: &'static str,
        operations: &'static [Operation],
    ) -> Self {
        let context = ctx
            .diagnostics_context()
            .and_then(|context| context.downcast_ref::<Diagnostics>());
        Self::with_context(context, key, operations)
    }

    pub(crate) fn with_context(
        context: Option<&Diagnostics>,
        key: &'static str,
        operations: &'static [Operation],
    ) -> Self {
        let Some(context) = context
            .filter(|context| context.reader().availability() == DiagnosticAvailability::Available)
        else {
            return Self::default();
        };
        let state = Arc::new(State {
            context: context.clone(),
            key,
            operations,
            component: OnceLock::new(),
            codes: Default::default(),
            retry_after: Mutex::default(),
        });
        state.admit(operations[0]);
        Self(Some(state))
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.0.is_some()
    }

    pub(crate) fn record(
        &self,
        operation: Operation,
        class: FailureClass,
        detail: &'static str,
        occurrences: u64,
    ) {
        let (Some(state), Some(occurrences)) = (&self.0, NonZeroU64::new(occurrences)) else {
            return;
        };
        let code = &state.codes[operation as usize];
        if code.get().is_none() {
            state.admit(operation);
        }
        if let (Some(component), Some(&code)) = (state.component.get(), code.get()) {
            let _ = component.record_without_projection_lazy(|| {
                Observation::extension(
                    code,
                    Some(class),
                    DiagnosticOutcome::Failure,
                    detail,
                    occurrences,
                )
            });
        }
    }
}

pub(crate) fn io_class(error: &std::io::Error) -> FailureClass {
    match error.kind() {
        std::io::ErrorKind::PermissionDenied => FailureClass::PermissionDenied,
        std::io::ErrorKind::TimedOut => FailureClass::Timeout,
        std::io::ErrorKind::StorageFull => FailureClass::ResourceExhausted,
        _ => FailureClass::Io,
    }
}

pub(crate) fn request_class(error: &reqwest::Error) -> FailureClass {
    if error.is_timeout() {
        FailureClass::Timeout
    } else if error.is_connect() {
        FailureClass::Unavailable
    } else {
        FailureClass::ExecutionFailed
    }
}

pub(crate) fn http_class(status: reqwest::StatusCode) -> FailureClass {
    match status.as_u16() {
        401 => FailureClass::Authentication,
        403 => FailureClass::PermissionDenied,
        429 => FailureClass::ResourceExhausted,
        503 => FailureClass::Unavailable,
        504 => FailureClass::Timeout,
        _ => FailureClass::ExecutionFailed,
    }
}

#[cfg(test)]
pub(crate) fn test_context() -> Diagnostics {
    Diagnostics::from_settings(
        Diagnostics::default().source().clone(),
        nemo_relay_diagnostics::DiagnosticsSettings {
            enabled: true,
            ..Default::default()
        },
    )
    .unwrap()
}

#[cfg(test)]
#[path = "../tests/unit/delivery_diagnostics_tests.rs"]
mod tests;
