// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reject inherited Tokio runtimes without PID lookups.

use std::sync::atomic::{AtomicU8, Ordering};

use pyo3::prelude::*;

const INITIALIZED: u8 = 1;
const FORKED: u8 = 2;
static STATE: AtomicU8 = AtomicU8::new(0);

fn checked_state() -> PyResult<u8> {
    let state = STATE.load(Ordering::Acquire);
    if state & FORKED != 0 {
        return Err(pyo3::exceptions::PyRuntimeError::new_err(
            "NeMo Relay cannot reuse its async runtime after fork. Use the 'spawn' \
             multiprocessing start method, or fork before the first Relay runtime call.",
        ));
    }
    Ok(state)
}

pub(crate) fn ensure_runtime_usable() -> PyResult<()> {
    checked_state().map(|_| ())
}

pub(crate) fn get_runtime() -> PyResult<&'static tokio::runtime::Runtime> {
    let state = checked_state()?;
    if state & INITIALIZED == 0 {
        // Publish initialization before touching Tokio, including a fork while
        // another thread is still initializing the runtime.
        STATE.fetch_or(INITIALIZED, Ordering::AcqRel);
    }
    Ok(pyo3_async_runtimes::tokio::get_runtime())
}

#[cfg(unix)]
extern "C" fn after_fork_child() {
    // Runs inside libc fork, before Python invokes any child callbacks. Only
    // touch lock-free atomic state here: inherited locks and workers are unusable.
    if STATE.load(Ordering::Acquire) != 0 {
        STATE.store(FORKED, Ordering::Release);
    }
}

pub(crate) fn register(_module: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(unix)]
    {
        // SAFETY: The callback has a process-lifetime address and only accesses
        // lock-free atomic state, without allocating or calling Python.
        let result = unsafe { libc::pthread_atfork(None, None, Some(after_fork_child)) };
        if result != 0 {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                "failed to register NeMo Relay fork guard: {}",
                std::io::Error::from_raw_os_error(result),
            )));
        }
    }
    Ok(())
}
