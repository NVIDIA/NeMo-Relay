// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reject inherited Tokio runtimes without PID lookups on the normal call path.

use std::sync::atomic::{AtomicU8, AtomicU32, Ordering};

use pyo3::prelude::*;

const INITIALIZED: u8 = 1;
const FORKED: u8 = 2;
const FORK_PENDING: u8 = 4;
static STATE: AtomicU8 = AtomicU8::new(0);
static OWNER_PID: AtomicU32 = AtomicU32::new(0);

fn inherited_runtime(state: u8) -> bool {
    state & INITIALIZED != 0 && OWNER_PID.load(Ordering::Acquire) != std::process::id()
}

fn checked_state() -> PyResult<u8> {
    let state = STATE.load(Ordering::Acquire);
    // Earlier application child callbacks run before our child hook. Only
    // during this window do calls need to check which process owns the runtime.
    if state & FORKED != 0 || (state & FORK_PENDING != 0 && inherited_runtime(state)) {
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
        // Publish ownership before touching Tokio, including a fork while
        // another thread is still initializing the runtime.
        OWNER_PID.store(std::process::id(), Ordering::Release);
        STATE.fetch_or(INITIALIZED, Ordering::AcqRel);
    }
    Ok(pyo3_async_runtimes::tokio::get_runtime())
}

#[cfg(unix)]
#[pyfunction]
fn before_fork() {
    STATE.fetch_or(FORK_PENDING, Ordering::AcqRel);
}

#[cfg(unix)]
#[pyfunction]
fn after_fork() {
    // Do not touch inherited runtime locks or attempt to stop vanished workers.
    // Preserve the rejection through subsequent forks as well.
    if inherited_runtime(STATE.load(Ordering::Acquire)) {
        STATE.store(FORKED, Ordering::Release);
    } else {
        // A runtime created by an earlier child callback belongs to this child.
        // This also restores the normal parent path, including failed forks.
        STATE.fetch_and(!FORK_PENDING, Ordering::AcqRel);
    }
}

pub(crate) fn register(_module: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(unix)]
    {
        let module = _module;
        let kwargs = pyo3::types::PyDict::new(module.py());
        kwargs.set_item("before", wrap_pyfunction!(before_fork, module)?)?;
        kwargs.set_item("after_in_parent", wrap_pyfunction!(after_fork, module)?)?;
        kwargs.set_item("after_in_child", wrap_pyfunction!(after_fork, module)?)?;
        module
            .py()
            .import("os")?
            .call_method("register_at_fork", (), Some(&kwargs))?;
    }
    Ok(())
}
