// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::{Mutex, MutexGuard, PoisonError, TryLockError};

use pyo3::prelude::*;
use pyo3::pyclass::{PyTraverseError, PyVisit};

use super::{PyAtofExporterMode, PyLogSeverity, PyMetricTemporality};

pub(crate) trait CloneRef {
    fn clone_ref(&self, py: Python<'_>) -> Self;
}

impl<T> CloneRef for Py<T> {
    fn clone_ref(&self, py: Python<'_>) -> Self {
        Py::clone_ref(self, py)
    }
}

impl<T: CloneRef> CloneRef for Option<T> {
    fn clone_ref(&self, py: Python<'_>) -> Self {
        self.as_ref().map(|value| value.clone_ref(py))
    }
}

macro_rules! clone_ref_by_clone {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl CloneRef for $ty {
                fn clone_ref(&self, _py: Python<'_>) -> Self {
                    self.clone()
                }
            }
        )+
    };
}

clone_ref_by_clone!(
    bool,
    u64,
    usize,
    String,
    PyAtofExporterMode,
    PyLogSeverity,
    PyMetricTemporality,
);

pub(crate) struct Settable<T>(Mutex<T>);

impl<T> Settable<T> {
    pub(crate) fn new(value: T) -> Self {
        Self(Mutex::new(value))
    }

    pub(crate) fn set(&self, value: T) {
        let previous = std::mem::replace(&mut *self.lock(), value);
        drop(previous);
    }

    fn lock(&self) -> MutexGuard<'_, T> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn try_lock(&self) -> Option<MutexGuard<'_, T>> {
        match self.0.try_lock() {
            Ok(value) => Some(value),
            Err(TryLockError::Poisoned(poisoned)) => Some(poisoned.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }
}

impl<T: CloneRef> Settable<T> {
    pub(crate) fn get(&self, py: Python<'_>) -> T {
        self.lock().clone_ref(py)
    }
}

impl<T> Settable<Py<T>> {
    pub(crate) fn traverse(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.try_lock().map_or(Ok(()), |value| visit.call(&*value))
    }
}

impl<T> Settable<Option<Py<T>>> {
    pub(crate) fn traverse(&self, visit: &PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.try_lock().map_or(Ok(()), |value| visit.call(&*value))
    }
}

impl<'py, T> IntoPyObject<'py> for &Settable<T>
where
    T: CloneRef + IntoPyObject<'py>,
{
    type Target = T::Target;
    type Output = T::Output;
    type Error = T::Error;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        self.get(py).into_pyobject(py)
    }
}
