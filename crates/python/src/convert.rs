// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bidirectional conversion between Python objects and `serde_json::Value`.
//!
//! Uses the [`pythonize`] crate under the hood.  The four public helpers cover
//! the required/optional × to-json/from-json matrix used throughout the PyO3
//! binding layer.

use std::collections::HashSet;
use std::fmt::Display;
use std::marker::PhantomData;

use chrono::{DateTime, Utc};
use nemo_relay_types::api::{llm, tool};
use nemo_relay_types::error::FlowError;
use nemo_relay_types::{JSON_DEPTH_EXCEEDED, MAX_JSON_DEPTH};
use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyUnicodeEncodeError, PyValueError};
use pyo3::types::{
    PyBool, PyByteArray, PyBytes, PyDict, PyFloat, PyFrozenSet, PyInt, PyMapping, PySequence,
    PySet, PyString,
};
use pyo3::{intern, prelude::*};
use serde::de::DeserializeOwned;
use serde_json::Value as Json;

use crate::py_attach::{InterpreterShutdown, try_attach};

const SERDE_JSON_RAW_VALUE_KEY: &str = "$serde_json::private::RawValue";

/// Convert a [`FlowError`] into Python exception the caller sees.
///
/// A callback exception is re-raised as the original object, a guardrail
/// rejection as `nemo_relay.guardrails.GuardrailRejectedError`, and all
/// others as `RuntimeError`.
pub(crate) fn flow_error_to_py_err(error: FlowError) -> PyErr {
    flow_error_to_py_err_with_tool(error, None, None)
}

/// Like [`flow_error_to_py_err`], recording the tool name and tool-call ID
/// when the tool call itself was rejected.
///
/// Only a native [`FlowError::GuardrailRejected`] gets the tool fields. A
/// callback exception, including a nested call's rejection, is re-raised
/// unchanged.
pub(crate) fn flow_error_to_py_err_with_tool(
    error: FlowError,
    tool_name: Option<&str>,
    tool_call_id: Option<&str>,
) -> PyErr {
    try_attach(move |py| {
        let original = match &error {
            FlowError::CallbackException {
                source: Some(source),
                ..
            } => source
                .downcast_ref::<PyErr>()
                .map(|original| original.clone_ref(py)),
            _ => None,
        };
        match original {
            Some(original) => {
                // drop runtime error while attached so shared reference
                // is released now instead of queued until next attach.
                drop(error);
                original
            }
            None => match &error {
                FlowError::GuardrailRejected(reason) => {
                    guardrail_rejected_py_err(py, reason, tool_name, tool_call_id)
                        .unwrap_or_else(|_| PyRuntimeError::new_err(error.to_string()))
                }
                _ => PyRuntimeError::new_err(error.to_string()),
            },
        }
    })
    .unwrap_or_else(|| InterpreterShutdown.into())
}

/// Build `nemo_relay.guardrails.GuardrailRejectedError` for a rejection.
fn guardrail_rejected_py_err(
    py: Python<'_>,
    reason: &str,
    tool_name: Option<&str>,
    tool_call_id: Option<&str>,
) -> PyResult<PyErr> {
    let error_type = py
        .import(intern!(py, "nemo_relay.guardrails"))?
        .getattr(intern!(py, "GuardrailRejectedError"))?;
    let kwargs = PyDict::new(py);
    kwargs.set_item(intern!(py, "tool_name"), tool_name)?;
    kwargs.set_item(intern!(py, "tool_call_id"), tool_call_id)?;
    Ok(PyErr::from_value(
        error_type.call((reason,), Some(&kwargs))?,
    ))
}

pub(crate) fn depythonize<T: DeserializeOwned>(
    obj: &Bound<'_, PyAny>,
    describe: impl FnOnce(serde_json::Error) -> String,
) -> PyResult<T> {
    serde_json::from_value(py_to_json(obj)?).map_err(|error| PyValueError::new_err(describe(error)))
}

/// Convert a Python object to serde_json::Value via pythonize.
pub fn py_to_json(obj: &Bound<'_, PyAny>) -> PyResult<Json> {
    JsonSnapshot::new(JsonSource::Value).capture(obj, 0)
}

pub(crate) fn py_tool_arguments_to_json(obj: &Bound<'_, PyAny>) -> PyResult<Json> {
    JsonSnapshot::new(JsonSource::ToolArguments).capture(obj, 0)
}

fn depythonize_json(obj: &Bound<'_, PyAny>) -> PyResult<Json> {
    pythonize::depythonize(obj).map_err(json_conversion_error)
}

pub(crate) fn invalid_argument_to_py_err(error: FlowError) -> PyErr {
    match error {
        FlowError::InvalidArgument(_) => PyValueError::new_err(error.to_string()),
        other => flow_error_to_py_err(other),
    }
}

fn json_conversion_error(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(format!("Failed to convert to JSON: {error}"))
}

#[derive(Clone, Copy)]
enum JsonSource {
    ToolArguments,
    Value,
}

impl JsonSource {
    fn depth_exceeded(self) -> PyErr {
        match self {
            Self::ToolArguments => PyValueError::new_err(format!(
                "tool arguments exceed maximum JSON nesting depth of {MAX_JSON_DEPTH} containers"
            )),
            Self::Value => json_conversion_error(JSON_DEPTH_EXCEEDED),
        }
    }

    fn reserved_key(self) -> PyErr {
        json_conversion_error(match self {
            Self::ToolArguments => "reserved RawValue key in tool arguments",
            Self::Value => "reserved RawValue key",
        })
    }
}

struct JsonSnapshot {
    source: JsonSource,
    active: HashSet<usize>,
}

impl JsonSnapshot {
    fn new(source: JsonSource) -> Self {
        Self {
            source,
            active: HashSet::new(),
        }
    }

    fn capture(&mut self, value: &Bound<'_, PyAny>, parent_depth: usize) -> PyResult<Json> {
        if value.is_none()
            || value.is_instance_of::<PyBool>()
            || value.is_instance_of::<PyInt>()
            || value.is_instance_of::<PyFloat>()
            || value.is_instance_of::<PyString>()
            || value.is_instance_of::<PyBytes>()
            || value.is_instance_of::<PyByteArray>()
        {
            return depythonize_json(value);
        }

        if parent_depth == MAX_JSON_DEPTH {
            return Err(self.source.depth_exceeded());
        }
        let depth = parent_depth + 1;
        let identity = value.as_ptr() as usize;
        if !self.active.insert(identity) {
            return Err(PyValueError::new_err(
                "Failed to convert to JSON: circular reference detected",
            ));
        }
        let snapshot = self.capture_container(value, depth);
        self.active.remove(&identity);
        snapshot
    }

    fn capture_container(&mut self, value: &Bound<'_, PyAny>, depth: usize) -> PyResult<Json> {
        let py = value.py();
        if value.is_instance_of::<PySet>() || value.is_instance_of::<PyFrozenSet>() {
            return self.capture_items(value.try_iter()?, depth);
        }
        // Match Pythonize's precedence for dictionaries and generic sequences.
        if !value.is_instance_of::<PyDict>()
            && let Ok(sequence) = value.cast::<PySequence>()
        {
            let items = (0..sequence.len()?).map(|index| sequence.get_item(index));
            return self.capture_items(items, depth);
        }
        if let Ok(Some(fields)) = value.getattr_opt(intern!(py, "__dataclass_fields__")) {
            let fields = fields.cast::<PyDict>()?.keys();
            let attributes = value
                .getattr(intern!(py, "__dict__"))?
                .cast_into::<PyDict>()?;
            let entries = fields.iter().map(|key| {
                let child = attributes.get_item(&key)?.ok_or_else(|| {
                    json_conversion_error(PyKeyError::new_err(key.clone().unbind()))
                })?;
                Ok((key, child))
            });
            return self.capture_entries(entries, depth);
        }
        if let Ok(mapping) = value.cast::<PyMapping>() {
            // Use the same order and pairing as Pythonize's PyMappingAccess.
            let keys = mapping.keys()?;
            let values = mapping.values()?;
            let entries = (0..mapping.len()?)
                .map(|index| Ok((keys.get_item(index)?, values.get_item(index)?)));
            return self.capture_entries(entries, depth);
        }
        let name = value.get_type().qualname()?;
        Err(PyValueError::new_err(format!(
            "Failed to convert to JSON: unsupported type {name}"
        )))
    }

    fn capture_items<'py>(
        &mut self,
        items: impl Iterator<Item = PyResult<Bound<'py, PyAny>>>,
        depth: usize,
    ) -> PyResult<Json> {
        let mut values = Vec::new();
        for item in items {
            values.push(self.capture(&item?, depth)?);
        }
        Ok(Json::Array(values))
    }

    fn capture_entries<'py>(
        &mut self,
        entries: impl Iterator<Item = PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)>>,
        depth: usize,
    ) -> PyResult<Json> {
        let mut fields = serde_json::Map::new();
        for entry in entries {
            let (key, child) = entry?;
            let key = key.cast::<PyString>().map_err(json_conversion_error)?;
            let key = key.to_cow().map_err(json_conversion_error)?;
            if key == SERDE_JSON_RAW_VALUE_KEY {
                return Err(self.source.reserved_key());
            }
            fields.insert(key.into_owned(), self.capture(&child, depth)?);
        }
        Ok(Json::Object(fields))
    }
}

pub(crate) trait ContextError: Sized + Display {
    const INVALID_SCHEMA: Self;
    const TOO_DEEP: Self;
    const TOO_LARGE: Self;
}

impl ContextError for tool::application_context::ApplicationExecutionContextError {
    const INVALID_SCHEMA: Self = Self::InvalidSchema;
    const TOO_DEEP: Self = Self::TooDeep;
    const TOO_LARGE: Self = Self::TooLarge;
}

impl ContextError for llm::ApplicationExecutionContextError {
    const INVALID_SCHEMA: Self = Self::InvalidSchema;
    const TOO_DEEP: Self = Self::TooDeep;
    const TOO_LARGE: Self = Self::TooLarge;
}

fn context_error(error: impl Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}

/// Convert bounded execution context before recursive JSON conversion can overflow.
///
/// The shared Rust type validates its schema and serialized byte budget. This
/// conversion checks the exact bytes and depth of each copied value, including
/// cyclic containers, without reading application values a second time.
pub(crate) fn py_application_execution_context<C>(
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<C>>
where
    C: TryFrom<Json, Error: ContextError>,
{
    let Some(value) = obj.filter(|value| !value.is_none()) else {
        return Ok(None);
    };
    let json = ContextSnapshot::<C::Error>::new().capture(value, 0)?;
    C::try_from(json).map(Some).map_err(context_error)
}

struct ContextSnapshot<E> {
    remaining_bytes: usize,
    error: PhantomData<E>,
}

impl<E: ContextError> ContextSnapshot<E> {
    fn new() -> Self {
        Self {
            remaining_bytes: 16_384,
            error: PhantomData,
        }
    }

    fn charge(&mut self, amount: usize) -> PyResult<()> {
        self.remaining_bytes = self
            .remaining_bytes
            .checked_sub(amount)
            .ok_or_else(|| context_error(E::TOO_LARGE))?;
        Ok(())
    }

    fn validate_length(&self, length: usize) -> PyResult<()> {
        if length > self.remaining_bytes {
            return Err(context_error(E::TOO_LARGE));
        }
        Ok(())
    }

    fn capture(&mut self, value: &Bound<'_, PyAny>, parent_depth: usize) -> PyResult<Json> {
        if value.is_none() {
            self.charge(4)?;
            return Ok(Json::Null);
        }
        if value.is_instance_of::<PyBool>() {
            let boolean: bool = value.extract()?;
            self.charge(if boolean { 4 } else { 5 })?;
            return Ok(Json::Bool(boolean));
        }
        if value.is_instance_of::<PyFloat>() {
            let number: f64 = value.extract()?;
            let number = serde_json::Number::from_f64(number)
                .ok_or_else(|| context_error(E::INVALID_SCHEMA))?;
            self.charge(number.to_string().len())?;
            return Ok(Json::Number(number));
        }
        if value.is_instance_of::<PyInt>() {
            let number: Json =
                pythonize::depythonize(value).map_err(|_| context_error(E::INVALID_SCHEMA))?;
            self.charge(number.to_string().len())?;
            return Ok(number);
        }
        if let Ok(text) = value.cast::<PyString>() {
            return self.capture_text(value, text);
        }
        if value.is_instance_of::<PyBytes>() || value.is_instance_of::<PyByteArray>() {
            self.validate_length(value.len()?)?;
            return Err(context_error(E::INVALID_SCHEMA));
        }
        let depth = parent_depth + 1;
        if depth > 64 {
            return Err(context_error(E::TOO_DEEP));
        }
        self.charge(2)?;
        if let Ok(mapping) = value.cast::<PyMapping>() {
            return self.capture_mapping(value, mapping, depth);
        }
        if let Ok(sequence) = value.cast::<PySequence>() {
            let length = sequence.len()?;
            self.validate_length(length)?;
            let mut items = Vec::new();
            for index in 0..length {
                self.charge(usize::from(index > 0))?;
                let child = sequence.get_item(index)?;
                items.push(self.capture(&child, depth)?);
            }
            return Ok(Json::Array(items));
        }
        if let Ok(values) = value.cast::<PySet>() {
            self.validate_length(value.len()?)?;
            let mut items = Vec::new();
            for (index, child) in values.iter().enumerate() {
                self.charge(usize::from(index > 0))?;
                items.push(self.capture(&child, depth)?);
            }
            return Ok(Json::Array(items));
        }
        if let Ok(values) = value.cast::<PyFrozenSet>() {
            self.validate_length(value.len()?)?;
            let mut items = Vec::new();
            for (index, child) in values.iter().enumerate() {
                self.charge(usize::from(index > 0))?;
                items.push(self.capture(&child, depth)?);
            }
            return Ok(Json::Array(items));
        }
        if let Some(fields) = value
            .getattr_opt(intern!(value.py(), "__dataclass_fields__"))
            .ok()
            .flatten()
        {
            return self.capture_dataclass(value, &fields, depth);
        }
        Err(context_error(E::INVALID_SCHEMA))
    }
    fn capture_text(
        &mut self,
        value: &Bound<'_, PyAny>,
        text: &Bound<'_, PyString>,
    ) -> PyResult<Json> {
        // Check character length before creating a UTF-8 representation.
        self.validate_length(value.len()?)?;
        let text = text.to_cow().map_err(|error| {
            if error.is_instance_of::<PyUnicodeEncodeError>(value.py()) {
                context_error(E::INVALID_SCHEMA)
            } else {
                error
            }
        })?;
        self.charge(2)?;
        for character in text.chars() {
            let encoded_bytes = match character {
                '"' | '\\' | '\u{0008}' | '\u{000c}' | '\n' | '\r' | '\t' => 2,
                '\u{0000}'..='\u{001f}' => 6,
                _ => character.len_utf8(),
            };
            self.charge(encoded_bytes)?;
        }
        Ok(Json::String(text.into_owned()))
    }

    fn capture_mapping(
        &mut self,
        value: &Bound<'_, PyAny>,
        mapping: &Bound<'_, PyMapping>,
        depth: usize,
    ) -> PyResult<Json> {
        self.validate_length(value.len()?)?;
        let mut fields = serde_json::Map::new();
        for (index, key) in mapping.keys()?.iter().enumerate() {
            self.charge(1 + usize::from(index > 0))?;
            let Json::String(key) = self.capture(&key, depth)? else {
                return Err(context_error(E::INVALID_SCHEMA));
            };
            let child = mapping.get_item(&key)?;
            let child = self.capture(&child, depth)?;
            fields.insert(key, child);
        }
        Ok(Json::Object(fields))
    }

    fn capture_dataclass(
        &mut self,
        value: &Bound<'_, PyAny>,
        fields: &Bound<'_, PyAny>,
        depth: usize,
    ) -> PyResult<Json> {
        self.validate_length(fields.len()?)?;
        let attributes = value.getattr(intern!(value.py(), "__dict__"))?;
        let attributes = attributes.cast::<PyDict>()?;
        let mut snapshot = serde_json::Map::new();
        for (index, key) in fields.cast::<PyDict>()?.keys().iter().enumerate() {
            self.charge(1 + usize::from(index > 0))?;
            let Json::String(key) = self.capture(&key, depth)? else {
                return Err(context_error(E::INVALID_SCHEMA));
            };
            let child = attributes
                .get_item(&key)?
                .ok_or_else(|| context_error(E::INVALID_SCHEMA))?;
            snapshot.insert(key, self.capture(&child, depth)?);
        }
        Ok(Json::Object(snapshot))
    }
}

/// Convert a serde_json::Value to a Python object via pythonize.
pub fn json_to_py(py: Python<'_>, value: &Json) -> PyResult<Py<PyAny>> {
    let obj: Bound<'_, PyAny> = pythonize::pythonize(py, value).map_err(|e| {
        PyErr::new::<pyo3::exceptions::PyValueError, _>(format!("Failed to convert from JSON: {e}"))
    })?;
    Ok(obj.unbind())
}

/// Convert an optional Python object to Option<Json>.
pub fn opt_py_to_json(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Json>> {
    match obj {
        Some(o) if !o.is_none() => Ok(Some(py_to_json(o)?)),
        _ => Ok(None),
    }
}

/// Convert an Option<Json> to a Python object (or None).
pub fn opt_json_to_py(py: Python<'_>, value: &Option<Json>) -> PyResult<Py<PyAny>> {
    match value {
        Some(v) => json_to_py(py, v),
        None => Ok(py.None()),
    }
}

/// Convert an optional timezone-aware Python datetime to a UTC timestamp.
pub fn opt_py_to_timestamp(value: Option<&Bound<'_, PyAny>>) -> PyResult<Option<DateTime<Utc>>> {
    let Some(timestamp) = value.filter(|timestamp| !timestamp.is_none()) else {
        return Ok(None);
    };

    let py = timestamp.py();
    let datetime_type = py.import("datetime")?.getattr("datetime")?;
    if !timestamp.is_instance(&datetime_type)? {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "timestamp must be a datetime.datetime object",
        ));
    }
    if timestamp.getattr("tzinfo")?.is_none() || timestamp.call_method0("utcoffset")?.is_none() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "timestamp datetime must be timezone-aware",
        ));
    }

    let iso_timestamp: String = timestamp.call_method0("isoformat")?.extract()?;
    DateTime::parse_from_rfc3339(&iso_timestamp)
        .map(|timestamp| Some(timestamp.with_timezone(&Utc)))
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("invalid timestamp: {e}")))
}

#[cfg(test)]
#[path = "../tests/unit/convert_tests.rs"]
mod tests;
