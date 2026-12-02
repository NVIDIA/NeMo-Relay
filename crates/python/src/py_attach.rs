// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, PoisonError};

use nemo_relay_adaptive::error::AdaptiveError;
use nemo_relay_types::error::FlowError;
use nemo_relay_types::plugin::PluginError;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

const CLOSED: usize = 1 << (usize::BITS - 1);
const DRAINING: usize = 1 << (usize::BITS - 2);
const SHUTDOWN_MESSAGE: &str = "Python interpreter is shutting down";

static ENTRIES: AtomicUsize = AtomicUsize::new(0);
static DRAINED: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

#[derive(Debug, Clone, Copy)]
pub(crate) struct InterpreterShutdown;

impl std::fmt::Display for InterpreterShutdown {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(SHUTDOWN_MESSAGE)
    }
}

impl From<InterpreterShutdown> for FlowError {
    fn from(_: InterpreterShutdown) -> Self {
        Self::Internal(SHUTDOWN_MESSAGE.into())
    }
}

impl From<InterpreterShutdown> for PyErr {
    fn from(_: InterpreterShutdown) -> Self {
        PyRuntimeError::new_err(SHUTDOWN_MESSAGE)
    }
}

impl From<InterpreterShutdown> for AdaptiveError {
    fn from(_: InterpreterShutdown) -> Self {
        Self::Internal(SHUTDOWN_MESSAGE.into())
    }
}

impl From<InterpreterShutdown> for PluginError {
    fn from(_: InterpreterShutdown) -> Self {
        Self::Internal(SHUTDOWN_MESSAGE.into())
    }
}

struct Entry;

impl Entry {
    fn admit() -> Option<Self> {
        ENTRIES
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |state| {
                (state & CLOSED == 0).then_some(state + 1)
            })
            .ok()
            .map(|_| Self)
    }
}

impl Drop for Entry {
    fn drop(&mut self) {
        if ENTRIES.fetch_sub(1, Ordering::AcqRel) == DRAINING + 1
            && ENTRIES
                .compare_exchange(DRAINING, CLOSED, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            let (lock, drained) = &DRAINED;
            drop(lock.lock().unwrap_or_else(PoisonError::into_inner));
            drained.notify_all();
        }
    }
}

pub(crate) fn try_attach<F, R>(f: F) -> Option<R>
where
    F: for<'py> FnOnce(Python<'py>) -> R,
{
    // SAFETY: PyGILState_GetThisThreadState only reads this thread's state slot and needs no GIL.
    let has_python_state = !unsafe { pyo3::ffi::PyGILState_GetThisThreadState() }.is_null();
    let _entry = if has_python_state {
        None
    } else {
        Some(Entry::admit()?)
    };
    Some(Python::attach(f))
}

pub(crate) fn attach<F, T, E>(f: F) -> Result<T, E>
where
    F: for<'py> FnOnce(Python<'py>) -> Result<T, E>,
    E: From<InterpreterShutdown>,
{
    try_attach(f).unwrap_or_else(|| Err(InterpreterShutdown.into()))
}

#[pyfunction]
fn close_native_entries(py: Python<'_>) {
    let _ = ENTRIES.fetch_update(Ordering::AcqRel, Ordering::Acquire, |state| match state {
        0 => Some(CLOSED),
        _ if state & CLOSED == 0 => Some(state | DRAINING),
        _ => None,
    });
    py.detach(|| {
        let (lock, drained) = &DRAINED;
        let guard = lock.lock().unwrap_or_else(PoisonError::into_inner);
        let _guard = drained
            .wait_while(guard, |()| ENTRIES.load(Ordering::Acquire) & CLOSED == 0)
            .unwrap_or_else(PoisonError::into_inner);
    });
}

#[cfg(unix)]
#[pyfunction]
fn reset_native_entries() {
    let state = ENTRIES.load(Ordering::Acquire);
    let reset = if state & (CLOSED | DRAINING) == 0 {
        0
    } else {
        CLOSED
    };
    ENTRIES.store(reset, Ordering::Release);
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    py.import("atexit")?.call_method1(
        "register",
        (wrap_pyfunction!(close_native_entries, module)?,),
    )?;
    #[cfg(unix)]
    {
        let kwargs = pyo3::types::PyDict::new(py);
        kwargs.set_item(
            "after_in_child",
            wrap_pyfunction!(reset_native_entries, module)?,
        )?;
        py.import("os")?
            .call_method("register_at_fork", (), Some(&kwargs))?;
    }
    Ok(())
}
