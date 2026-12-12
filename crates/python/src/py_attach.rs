// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[cfg(unix)]
use std::cell::Cell;
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::ops::Deref;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, PoisonError};

use nemo_relay_types::error::FlowError;
use nemo_relay_types::plugin::PluginError;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

const CLOSED: u64 = 1 << 63;
const DRAINING: u64 = 1 << 62;
const REMAINING_SHIFT: u32 = 31;
const COUNT_MASK: u64 = (1 << REMAINING_SHIFT) - 1;
const SHUTDOWN_MESSAGE: &str = "Python interpreter is shutting down";

static NATIVE_ENTRIES: NativeEntries = NativeEntries::new();

#[cfg(unix)]
thread_local! {
    static HOLDS_ENTRY: Cell<bool> = const { Cell::new(false) };
}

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

impl From<InterpreterShutdown> for PluginError {
    fn from(_: InterpreterShutdown) -> Self {
        Self::Internal(SHUTDOWN_MESSAGE.into())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Open,
    Draining,
    Closed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Admission {
    BeforeDrain,
    DuringDrain,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Entries {
    phase: Phase,
    active: u32,
    remaining: u32,
}

impl Entries {
    fn decode(bits: u64) -> Self {
        let phase = if bits & CLOSED != 0 {
            Phase::Closed
        } else if bits & DRAINING != 0 {
            Phase::Draining
        } else {
            Phase::Open
        };
        Self {
            phase,
            active: (bits & COUNT_MASK) as u32,
            remaining: ((bits >> REMAINING_SHIFT) & COUNT_MASK) as u32,
        }
    }

    fn encode(self) -> u64 {
        let phase = match self.phase {
            Phase::Open => 0,
            Phase::Draining => DRAINING,
            Phase::Closed => CLOSED,
        };
        phase | (u64::from(self.remaining) << REMAINING_SHIFT) | u64::from(self.active)
    }

    fn draining(active: u32, remaining: u32) -> Self {
        let phase = if active == 0 {
            Phase::Closed
        } else {
            Phase::Draining
        };
        Self {
            phase,
            active,
            remaining,
        }
    }

    fn admitted(self) -> Option<(Self, Admission)> {
        let admission = match self.phase {
            Phase::Open => Admission::BeforeDrain,
            Phase::Draining if self.remaining > 0 => Admission::DuringDrain,
            Phase::Draining | Phase::Closed => return None,
        };
        let active = self.active + 1;
        Some((Self { active, ..self }, admission))
    }

    fn released(self, admission: Admission) -> Self {
        let active = self.active - 1;
        if self.phase != Phase::Draining {
            return Self { active, ..self };
        }
        let remaining = match admission {
            Admission::BeforeDrain => self.remaining - 1,
            Admission::DuringDrain => self.remaining,
        };
        Self::draining(active, remaining)
    }

    fn closing(self) -> Self {
        match self.phase {
            Phase::Open => Self::draining(self.active, self.active),
            Phase::Draining | Phase::Closed => self,
        }
    }

    #[cfg(unix)]
    fn forked(self, holds_entry: bool) -> Self {
        let phase = match self.phase {
            Phase::Open => Phase::Open,
            Phase::Draining | Phase::Closed => Phase::Closed,
        };
        Self {
            phase,
            active: u32::from(holds_entry),
            remaining: 0,
        }
    }
}

struct NativeEntries {
    state: AtomicU64,
    lock: Mutex<()>,
    closed: Condvar,
}

impl NativeEntries {
    const fn new() -> Self {
        Self {
            state: AtomicU64::new(0),
            lock: Mutex::new(()),
            closed: Condvar::new(),
        }
    }

    fn load(&self) -> Entries {
        Entries::decode(self.state.load(Ordering::Acquire))
    }

    fn transition(&self, next: impl Fn(Entries) -> Entries) -> Entries {
        let (Ok(bits) | Err(bits)) =
            self.state
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |bits| {
                    Some(next(Entries::decode(bits)).encode())
                });
        Entries::decode(bits)
    }

    fn admit(&self) -> Option<Admission> {
        let previous = self
            .state
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |bits| {
                Entries::decode(bits)
                    .admitted()
                    .map(|(next, _)| next.encode())
            })
            .ok()?;
        Entries::decode(previous)
            .admitted()
            .map(|(_, admission)| admission)
    }

    fn release(&self, admission: Admission) {
        let previous = self.transition(|entries| entries.released(admission));
        if previous.phase == Phase::Draining && previous.released(admission).phase == Phase::Closed
        {
            drop(self.lock.lock().unwrap_or_else(PoisonError::into_inner));
            self.closed.notify_all();
        }
    }

    fn admits(&self) -> bool {
        self.load().admitted().is_some()
    }

    fn close(&self) {
        self.transition(Entries::closing);
    }

    fn wait_closed(&self) {
        if self.load().phase == Phase::Closed {
            return;
        }
        let guard = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
        let _guard = self
            .closed
            .wait_while(guard, |()| self.load().phase != Phase::Closed)
            .unwrap_or_else(PoisonError::into_inner);
    }

    #[cfg(unix)]
    fn reset_after_fork(&self, holds_entry: bool) {
        self.state
            .store(self.load().forked(holds_entry).encode(), Ordering::Release);
    }
}

struct Entry(Admission);

impl Entry {
    fn admit() -> Option<Self> {
        let admission = NATIVE_ENTRIES.admit()?;
        #[cfg(unix)]
        HOLDS_ENTRY.set(true);
        Some(Self(admission))
    }
}

impl Drop for Entry {
    fn drop(&mut self) {
        #[cfg(unix)]
        HOLDS_ENTRY.set(false);
        NATIVE_ENTRIES.release(self.0);
    }
}

struct PendingException<'py> {
    parts: [*mut pyo3::ffi::PyObject; 3],
    _py: PhantomData<Python<'py>>,
}

impl<'py> PendingException<'py> {
    fn take(py: Python<'py>) -> Option<Self> {
        PyErr::occurred(py).then(|| {
            let mut parts = [std::ptr::null_mut(); 3];
            let [kind, value, traceback] = &mut parts;
            // SAFETY: The GIL is held while PyErr_Fetch transfers references into
            // these slots and clears the error indicator.
            unsafe { pyo3::ffi::PyErr_Fetch(kind, value, traceback) };
            Self {
                parts,
                _py: PhantomData,
            }
        })
    }
}

impl Drop for PendingException<'_> {
    fn drop(&mut self) {
        let [kind, value, traceback] = self.parts;
        // SAFETY: The GIL is still held while PyErr_Restore takes back the
        // references from take and replaces any error raised since.
        unsafe { pyo3::ffi::PyErr_Restore(kind, value, traceback) };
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
    Some(Python::attach(|py| {
        let _pending = PendingException::take(py);
        f(py)
    }))
}

pub(crate) fn attach<F, T, E>(f: F) -> Result<T, E>
where
    F: for<'py> FnOnce(Python<'py>) -> Result<T, E>,
    E: From<InterpreterShutdown>,
{
    try_attach(f).unwrap_or_else(|| Err(InterpreterShutdown.into()))
}

pub(crate) struct DetachedDrop<T: Send>(ManuallyDrop<T>);

impl<T: Send> DetachedDrop<T> {
    pub(crate) fn new(value: T) -> Self {
        Self(ManuallyDrop::new(value))
    }
}

impl<T: Send> Deref for DetachedDrop<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T: Send> Drop for DetachedDrop<T> {
    fn drop(&mut self) {
        // SAFETY: `drop` runs at most once and does not use `self.0` after taking the value.
        let value = unsafe { ManuallyDrop::take(&mut self.0) };
        try_attach(|py| py.detach(|| drop(value)));
    }
}

pub(crate) fn ensure_native_delivery() -> Result<(), InterpreterShutdown> {
    NATIVE_ENTRIES
        .admits()
        .then_some(())
        .ok_or(InterpreterShutdown)
}

#[pyfunction]
fn close_native_entries(py: Python<'_>) {
    NATIVE_ENTRIES.close();
    py.detach(|| NATIVE_ENTRIES.wait_closed());
}

#[cfg(unix)]
#[pyfunction]
fn reset_native_entries() {
    NATIVE_ENTRIES.reset_after_fork(HOLDS_ENTRY.get());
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

#[cfg(test)]
#[path = "../tests/unit/py_attach_tests.rs"]
mod tests;
