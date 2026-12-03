// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reject inherited Tokio runtimes using Python's fork notification, without PID lookups.

use std::sync::atomic::{AtomicU8, Ordering};

use pyo3::prelude::*;

const INITIALIZED: u8 = 1;
const FORKED: u8 = 2;
static STATE: AtomicU8 = AtomicU8::new(0);

pub(crate) fn get_runtime() -> PyResult<&'static tokio::runtime::Runtime> {
    let mut state = STATE.load(Ordering::Acquire);
    if state == 0 {
        // Mark initialization before touching Tokio, including a fork while
        // another thread is still initializing the runtime.
        state = STATE.fetch_or(INITIALIZED, Ordering::AcqRel);
    }
    if state & FORKED != 0 {
        return Err(pyo3::exceptions::PyRuntimeError::new_err(
            "NeMo Relay cannot reuse its async runtime after fork. Use the 'spawn' \
             multiprocessing start method, or fork before the first Relay runtime call.",
        ));
    }
    Ok(pyo3_async_runtimes::tokio::get_runtime())
}

#[cfg(unix)]
#[pyfunction]
fn after_fork_child() {
    // Do not touch inherited runtime locks or attempt to stop vanished workers.
    // Preserve the rejection through subsequent forks as well.
    if STATE.load(Ordering::Acquire) != 0 {
        STATE.store(FORKED, Ordering::Release);
    }
}

pub(crate) fn register(_module: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(unix)]
    {
        let module = _module;
        let kwargs = pyo3::types::PyDict::new(module.py());
        kwargs.set_item(
            "after_in_child",
            wrap_pyfunction!(after_fork_child, module)?,
        )?;
        module
            .py()
            .import("os")?
            .call_method("register_at_fork", (), Some(&kwargs))?;
    }
    Ok(())
}
