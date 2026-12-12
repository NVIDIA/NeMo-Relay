// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use pyo3::prelude::*;
use pyo3::pyclass::{PyTraverseError, PyVisit};
use pyo3::types::{PyDict, PyList};
use std::path::PathBuf;
use std::sync::{Mutex, PoisonError};

use super::content::python_value;
use super::settable::Settable;
use super::{
    BTreeMap, Bound, Duration, HashMap, PyAny, PyLogSeverity, PyRef, PyResult, Python, json_to_py,
    py_string_map, py_to_json, to_python_json_string, to_python_json_value,
};
#[cfg(test)]
use super::{
    FORCE_ATIF_EXPORT_JSON_SERIALIZATION_ERROR, FORCE_ATIF_EXPORT_VALUE_SERIALIZATION_ERROR,
};
use crate::convert::depythonize;
use crate::py_attach::DetachedDrop;

fn string_dict(value: &Bound<'_, PyAny>, field_name: &str) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new(value.py());
    for (key, value) in py_string_map(value, field_name)? {
        dict.set_item(key, value)?;
    }
    Ok(dict.unbind())
}

fn string_map(dict: &Bound<'_, PyDict>, field_name: &str) -> PyResult<BTreeMap<String, String>> {
    dict.extract::<BTreeMap<String, String>>().map_err(|error| {
        if error.is_instance_of::<pyo3::exceptions::PyTypeError>(dict.py()) {
            pyo3::exceptions::PyValueError::new_err(format!(
                "{field_name} must be a dict[str, str]"
            ))
        } else {
            error
        }
    })
}

fn string_list(py: Python<'_>, values: Vec<String>) -> PyResult<Py<PyList>> {
    Ok(PyList::new(py, values)?.unbind())
}

fn parse_attribute_mappings(
    value: &Bound<'_, PyAny>,
) -> PyResult<Vec<nemo_relay_observability::OtlpAttributeMapping>> {
    let mappings: Vec<nemo_relay_observability::OtlpAttributeMapping> =
        depythonize(value, |error| {
            format!("attribute_mappings must be a list of mappings: {error}")
        })?;
    nemo_relay_observability::validate_attribute_mappings(&mappings)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(mappings)
}

fn metadata_promotion_prefixes(py: Python<'_>, prefixes: &Py<PyList>) -> PyResult<Vec<String>> {
    let prefixes: Vec<String> = prefixes.bind(py).extract()?;
    nemo_relay_observability::validate_metadata_promotion_prefixes(&prefixes)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(prefixes)
}

// ---------------------------------------------------------------------------
// AtifExporter
// ---------------------------------------------------------------------------

/// Paths to PEM certificate and private key files for one OTLP endpoint.
#[pyclass(name = "OpenTelemetryTlsConfig", module = "nemo_relay._native", frozen)]
pub struct PyOpenTelemetryTlsConfig {
    #[pyo3(get)]
    pub(crate) certificate: Settable<Option<String>>,
    #[pyo3(get)]
    pub(crate) client_certificate: Settable<Option<String>>,
    #[pyo3(get)]
    pub(crate) private_key: Settable<Option<String>>,
}

#[pymethods]
impl PyOpenTelemetryTlsConfig {
    #[new]
    #[pyo3(signature = (certificate=None, client_certificate=None, private_key=None))]
    fn new(
        certificate: Option<String>,
        client_certificate: Option<String>,
        private_key: Option<String>,
    ) -> Self {
        Self {
            certificate: Settable::new(certificate),
            client_certificate: Settable::new(client_certificate),
            private_key: Settable::new(private_key),
        }
    }

    #[setter]
    fn set_certificate(&self, certificate: Option<String>) {
        self.certificate.set(certificate);
    }

    #[setter]
    fn set_client_certificate(&self, client_certificate: Option<String>) {
        self.client_certificate.set(client_certificate);
    }

    #[setter]
    fn set_private_key(&self, private_key: Option<String>) {
        self.private_key.set(private_key);
    }
}

impl PyOpenTelemetryTlsConfig {
    fn to_rust(&self, py: Python<'_>) -> nemo_relay_observability::OpenTelemetryTlsConfig {
        nemo_relay_observability::OpenTelemetryTlsConfig {
            certificate: self.certificate.get(py),
            client_certificate: self.client_certificate.get(py),
            private_key: self.private_key.get(py),
        }
    }
}

/// One runtime diagnostic recorded by an exporter or subscriber.
#[pyclass(
    name = "ExporterRuntimeDiagnostic",
    module = "nemo_relay._native",
    frozen,
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyExporterRuntimeDiagnostic {
    inner: nemo_relay_observability::ExporterRuntimeDiagnostic,
}

#[pymethods]
impl PyExporterRuntimeDiagnostic {
    #[getter]
    fn code(&self) -> &str {
        &self.inner.code
    }

    #[getter]
    fn message(&self) -> &str {
        &self.inner.message
    }

    #[getter]
    fn count(&self) -> u64 {
        self.inner.count
    }
}

/// Snapshot of runtime diagnostics from an exporter or subscriber.
#[pyclass(
    name = "ExporterRuntimeDiagnostics",
    module = "nemo_relay._native",
    frozen,
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyExporterRuntimeDiagnostics {
    inner: nemo_relay_observability::ExporterRuntimeDiagnostics,
}

#[pymethods]
impl PyExporterRuntimeDiagnostics {
    /// Return diagnostics in stable code order.
    #[getter]
    fn entries(&self) -> Vec<PyExporterRuntimeDiagnostic> {
        self.inner
            .entries()
            .iter()
            .cloned()
            .map(|inner| PyExporterRuntimeDiagnostic { inner })
            .collect()
    }

    /// Return the diagnostic with ``code``, when present.
    fn get(&self, code: &str) -> Option<PyExporterRuntimeDiagnostic> {
        self.inner
            .get(code)
            .cloned()
            .map(|inner| PyExporterRuntimeDiagnostic { inner })
    }
}

/// ATIF trajectory exporter that collects events and exports ATIF trajectories.
///
/// Create an exporter, register it as an event subscriber, then call
/// ``export()`` or ``export_json()`` to produce an ATIF trajectory.
///
/// Example:
/// ```python
/// exporter = AtifExporter("session-1", "my-agent", "1.0.0", model_name="gpt-4")
/// exporter.register("atif")
/// # ... run agent ...
/// trajectory = exporter.export()
/// exporter.deregister("atif")
/// ```
#[pyclass(name = "AtifExporter", module = "nemo_relay._native", frozen)]
pub struct PyAtifExporter {
    inner: nemo_relay_observability::atif::AtifExporter,
}

#[pymethods]
impl PyAtifExporter {
    #[new]
    #[pyo3(signature = (session_id, agent_name, agent_version, *, model_name=None, tool_definitions=None, extra=None))]
    pub(crate) fn new(
        session_id: String,
        agent_name: String,
        agent_version: String,
        model_name: Option<String>,
        tool_definitions: Option<&Bound<'_, pyo3::types::PyList>>,
        extra: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let tool_defs = match tool_definitions {
            Some(list) => {
                let mut defs = Vec::new();
                for item in list.iter() {
                    defs.push(py_to_json(&item)?);
                }
                Some(defs)
            }
            None => None,
        };
        let extra_json = match extra {
            Some(obj) if !obj.is_none() => Some(py_to_json(obj)?),
            _ => None,
        };
        let agent_info = nemo_relay_observability::atif::AtifAgentInfo {
            name: agent_name,
            version: agent_version,
            model_name,
            tool_definitions: tool_defs,
            extra: extra_json,
        };
        Ok(Self {
            inner: nemo_relay_plugin_host::exporter::atif(session_id, agent_info),
        })
    }

    /// Register this exporter as an event subscriber with the given name.
    pub(crate) fn register(&self, name: String) -> PyResult<()> {
        let subscriber = self.inner.subscriber();
        nemo_relay_runtime::api::subscriber::register_subscriber(&name, subscriber)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
    }

    /// Deregister the event subscriber with the given name.
    ///
    /// Returns ``True`` if a subscriber with that name was found and removed.
    pub(crate) fn deregister(&self, name: String) -> PyResult<bool> {
        nemo_relay_runtime::api::subscriber::deregister_subscriber(&name)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
    }

    /// Export the collected events as an ATIF trajectory dict.
    ///
    /// Returns:
    ///     A dict representing the ATIF trajectory.
    pub(crate) fn export(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let trajectory = py
            .detach(|| self.inner.try_export())
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        let value = to_python_json_value(
            &trajectory,
            "Serialization error",
            #[cfg(test)]
            FORCE_ATIF_EXPORT_VALUE_SERIALIZATION_ERROR,
        )?;
        json_to_py(py, &value)
    }

    /// Export the collected events as a JSON string.
    ///
    /// Returns:
    ///     A JSON string representing the ATIF trajectory.
    pub(crate) fn export_json(&self, py: Python<'_>) -> PyResult<String> {
        let trajectory = py
            .detach(|| self.inner.try_export())
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        to_python_json_string(
            &trajectory,
            "Serialization error",
            #[cfg(test)]
            FORCE_ATIF_EXPORT_JSON_SERIALIZATION_ERROR,
        )
    }

    /// Clear all collected events.
    pub(crate) fn clear(&self) {
        self.inner.clear();
    }

    pub(crate) fn __repr__(&self) -> String {
        "<AtifExporter>".to_string()
    }
}

// ---------------------------------------------------------------------------
// ATOF JSONL exporter
// ---------------------------------------------------------------------------

/// File write behavior for ``AtofExporter``.
#[pyclass(
    name = "AtofExporterMode",
    module = "nemo_relay._native",
    frozen,
    eq,
    eq_int,
    from_py_object
)]
#[derive(Clone, PartialEq)]
pub enum PyAtofExporterMode {
    Append = 0,
    Overwrite = 1,
}

impl From<PyAtofExporterMode> for nemo_relay_observability::atof::AtofExporterMode {
    fn from(value: PyAtofExporterMode) -> Self {
        match value {
            PyAtofExporterMode::Append => Self::Append,
            PyAtofExporterMode::Overwrite => Self::Overwrite,
        }
    }
}

impl From<nemo_relay_observability::atof::AtofExporterMode> for PyAtofExporterMode {
    fn from(value: nemo_relay_observability::atof::AtofExporterMode) -> Self {
        match value {
            nemo_relay_observability::atof::AtofExporterMode::Append => Self::Append,
            nemo_relay_observability::atof::AtofExporterMode::Overwrite => Self::Overwrite,
        }
    }
}

/// Mutable configuration object for an ATOF streaming endpoint.
///
/// Configures a remote endpoint URL, transport (`http_post`, `websocket`, or
/// `ndjson`), optional string headers, and a positive timeout in milliseconds.
#[pyclass(name = "AtofStreamSinkConfig", module = "nemo_relay._native", frozen)]
pub struct PyAtofEndpointConfig {
    #[pyo3(get)]
    pub(crate) url: Settable<String>,
    #[pyo3(get)]
    pub(crate) transport: Settable<String>,
    #[pyo3(get)]
    pub(crate) headers: Settable<Py<PyDict>>,
    #[pyo3(get)]
    pub(crate) header_env: Settable<Py<PyDict>>,
    #[pyo3(get)]
    pub(crate) timeout_millis: Settable<u64>,
    #[pyo3(get)]
    pub(crate) field_name_policy: Settable<String>,
    #[pyo3(get)]
    pub(crate) allow_insecure: Settable<bool>,
}

impl PyAtofEndpointConfig {
    fn to_rust_config(
        &self,
        py: Python<'_>,
    ) -> PyResult<nemo_relay_observability::atof::AtofEndpointConfig> {
        let Some(transport) =
            nemo_relay_observability::atof::AtofEndpointTransport::parse(&self.transport.get(py))
        else {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "endpoint transport must be 'http_post', 'websocket', or 'ndjson'",
            ));
        };
        let mut config =
            nemo_relay_observability::atof::AtofEndpointConfig::new(self.url.get(py), transport)
                .with_timeout_millis(self.timeout_millis.get(py));
        let Some(field_name_policy) =
            nemo_relay_observability::atof::AtofEndpointFieldNamePolicy::parse(
                &self.field_name_policy.get(py),
            )
        else {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "endpoint field_name_policy must be 'preserve' or 'replace_dots'",
            ));
        };
        config = config
            .with_field_name_policy(field_name_policy)
            .with_allow_insecure(self.allow_insecure.get(py));
        for (key, value) in string_map(self.headers.get(py).bind(py), "headers")? {
            config = config.with_header(key, value);
        }
        for (key, variable) in string_map(self.header_env.get(py).bind(py), "header_env")? {
            config = config.with_header_env(key, variable);
        }
        Ok(config)
    }
}

#[pymethods]
impl PyAtofEndpointConfig {
    #[new]
    #[pyo3(signature = (url, *, transport="http_post", headers=None, header_env=None, timeout_millis=3000, field_name_policy="preserve", allow_insecure=false))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        py: Python<'_>,
        url: String,
        transport: &str,
        headers: Option<&Bound<'_, PyAny>>,
        header_env: Option<&Bound<'_, PyAny>>,
        timeout_millis: u64,
        field_name_policy: &str,
        allow_insecure: bool,
    ) -> PyResult<Self> {
        let headers = match headers {
            Some(headers) if !headers.is_none() => string_dict(headers, "headers")?,
            _ => PyDict::new(py).unbind(),
        };
        let header_env = match header_env {
            Some(header_env) if !header_env.is_none() => string_dict(header_env, "header_env")?,
            _ => PyDict::new(py).unbind(),
        };
        Ok(Self {
            url: Settable::new(url),
            transport: Settable::new(transport.to_string()),
            headers: Settable::new(headers),
            header_env: Settable::new(header_env),
            timeout_millis: Settable::new(timeout_millis),
            field_name_policy: Settable::new(field_name_policy.to_string()),
            allow_insecure: Settable::new(allow_insecure),
        })
    }

    #[setter]
    fn set_url(&self, url: String) {
        self.url.set(url);
    }

    #[setter]
    fn set_transport(&self, transport: String) {
        self.transport.set(transport);
    }

    #[setter]
    fn set_headers(&self, headers: &Bound<'_, PyAny>) -> PyResult<()> {
        self.headers.set(string_dict(headers, "headers")?);
        Ok(())
    }

    #[setter]
    fn set_header_env(&self, header_env: &Bound<'_, PyAny>) -> PyResult<()> {
        self.header_env.set(string_dict(header_env, "header_env")?);
        Ok(())
    }

    #[setter]
    fn set_timeout_millis(&self, timeout_millis: u64) {
        self.timeout_millis.set(timeout_millis);
    }

    #[setter]
    fn set_field_name_policy(&self, field_name_policy: String) {
        self.field_name_policy.set(field_name_policy);
    }

    #[setter]
    fn set_allow_insecure(&self, allow_insecure: bool) {
        self.allow_insecure.set(allow_insecure);
    }

    pub(crate) fn __repr__(&self, py: Python<'_>) -> String {
        format!(
            "<AtofStreamSinkConfig transport={:?} url={:?}>",
            self.transport.get(py),
            self.url.get(py)
        )
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.headers.traverse(&visit)?;
        self.header_env.traverse(&visit)
    }
}

/// One tagged ATOF sink configuration for the manual exporter API.
#[pyclass(name = "AtofExporterConfig", module = "nemo_relay._native", frozen)]
pub struct PyAtofExporterConfig {
    #[pyo3(get)]
    pub(crate) sink_type: Settable<String>,
    #[pyo3(get)]
    pub(crate) output_directory: Settable<String>,
    #[pyo3(get)]
    pub(crate) mode: Settable<PyAtofExporterMode>,
    #[pyo3(get)]
    pub(crate) filename: Settable<String>,
    #[pyo3(get)]
    pub(crate) url: Settable<String>,
    #[pyo3(get)]
    pub(crate) transport: Settable<String>,
    #[pyo3(get)]
    pub(crate) headers: Settable<Py<PyDict>>,
    #[pyo3(get)]
    pub(crate) header_env: Settable<Py<PyDict>>,
    #[pyo3(get)]
    pub(crate) timeout_millis: Settable<u64>,
    #[pyo3(get)]
    pub(crate) field_name_policy: Settable<String>,
    #[pyo3(get)]
    pub(crate) allow_insecure: Settable<bool>,
}

impl PyAtofExporterConfig {
    fn to_rust_config(
        &self,
        py: Python<'_>,
    ) -> PyResult<nemo_relay_observability::atof::AtofExporterConfig> {
        match self.sink_type.get(py).as_str() {
            "file" => Ok(nemo_relay_observability::atof::AtofExporterConfig::new()
                .with_output_directory(PathBuf::from(self.output_directory.get(py)))
                .with_mode(self.mode.get(py).into())
                .with_filename(self.filename.get(py))),
            "stream" => {
                let url = self.url.get(py);
                if url.trim().is_empty() {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "stream sink requires url",
                    ));
                }
                PyAtofEndpointConfig {
                    url: Settable::new(url),
                    transport: Settable::new(self.transport.get(py)),
                    headers: Settable::new(self.headers.get(py)),
                    header_env: Settable::new(self.header_env.get(py)),
                    timeout_millis: Settable::new(self.timeout_millis.get(py)),
                    field_name_policy: Settable::new(self.field_name_policy.get(py)),
                    allow_insecure: Settable::new(self.allow_insecure.get(py)),
                }
                .to_rust_config(py)
                .map(|sink| {
                    nemo_relay_observability::atof::AtofExporterConfig::new().with_stream_sink(sink)
                })
            }
            _ => Err(pyo3::exceptions::PyValueError::new_err(
                "sink_type must be 'file' or 'stream'",
            )),
        }
    }
}

#[pymethods]
impl PyAtofExporterConfig {
    #[new]
    pub(crate) fn new(py: Python<'_>) -> Self {
        let config = nemo_relay_observability::atof::AtofFileSinkConfig::new();
        Self {
            sink_type: Settable::new("file".to_string()),
            output_directory: Settable::new(config.output_directory.to_string_lossy().into_owned()),
            mode: Settable::new(config.mode.into()),
            filename: Settable::new(config.filename),
            url: Settable::new(String::new()),
            transport: Settable::new("http_post".to_string()),
            headers: Settable::new(PyDict::new(py).unbind()),
            header_env: Settable::new(PyDict::new(py).unbind()),
            timeout_millis: Settable::new(3000),
            field_name_policy: Settable::new("preserve".to_string()),
            allow_insecure: Settable::new(false),
        }
    }

    #[setter]
    fn set_sink_type(&self, sink_type: String) {
        self.sink_type.set(sink_type);
    }

    #[setter]
    fn set_output_directory(&self, output_directory: String) {
        self.output_directory.set(output_directory);
    }

    #[setter]
    fn set_mode(&self, mode: PyAtofExporterMode) {
        self.mode.set(mode);
    }

    #[setter]
    fn set_filename(&self, filename: String) {
        self.filename.set(filename);
    }

    #[setter]
    fn set_url(&self, url: String) {
        self.url.set(url);
    }

    #[setter]
    fn set_transport(&self, transport: String) {
        self.transport.set(transport);
    }

    #[setter]
    fn set_headers(&self, headers: &Bound<'_, PyAny>) -> PyResult<()> {
        self.headers.set(string_dict(headers, "headers")?);
        Ok(())
    }

    #[setter]
    fn set_header_env(&self, header_env: &Bound<'_, PyAny>) -> PyResult<()> {
        self.header_env.set(string_dict(header_env, "header_env")?);
        Ok(())
    }

    #[setter]
    fn set_timeout_millis(&self, timeout_millis: u64) {
        self.timeout_millis.set(timeout_millis);
    }

    #[setter]
    fn set_field_name_policy(&self, field_name_policy: String) {
        self.field_name_policy.set(field_name_policy);
    }

    #[setter]
    fn set_allow_insecure(&self, allow_insecure: bool) {
        self.allow_insecure.set(allow_insecure);
    }

    pub(crate) fn __repr__(&self, py: Python<'_>) -> String {
        format!(
            "<AtofExporterConfig sink_type={:?}>",
            self.sink_type.get(py)
        )
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.headers.traverse(&visit)?;
        self.header_env.traverse(&visit)
    }
}

/// Single-sink ATOF exporter.
///
/// Register the exporter under a subscriber name, run instrumented application
/// code, then deregister and shut down the exporter to flush output.
#[pyclass(name = "AtofExporter", module = "nemo_relay._native", frozen)]
pub struct PyAtofExporter {
    inner: nemo_relay_observability::atof::AtofExporter,
}

#[pymethods]
impl PyAtofExporter {
    #[new]
    pub(crate) fn new(config: PyRef<'_, PyAtofExporterConfig>) -> PyResult<Self> {
        let inner = nemo_relay_plugin_host::exporter::atof(config.to_rust_config(config.py())?)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    /// Return the JSONL output path, or ``None`` for a stream sink.
    #[getter]
    pub(crate) fn path(&self) -> Option<String> {
        self.inner
            .path()
            .map(|path| path.to_string_lossy().into_owned())
    }

    /// Register this exporter globally under ``name``.
    pub(crate) fn register(&self, name: String) -> PyResult<()> {
        self.inner
            .register(&name)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
    }

    /// Deregister a global subscriber by name.
    pub(crate) fn deregister(&self, name: String) -> PyResult<bool> {
        self.inner
            .deregister(&name)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
    }

    /// Outside subscriber and middleware callbacks, wait for queued subscriber delivery, then
    /// flush the file sink or ask the stream sink to drain for up to its timeout. A stream timeout
    /// is logged and does not by itself return an error.
    pub(crate) fn force_flush(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.inner.force_flush())
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
    }

    /// Outside subscriber and middleware callbacks, wait for queued subscriber delivery, then
    /// flush the file sink or ask the stream sink to drain and close up to its timeout. A stream
    /// timeout is logged and does not by itself return an error.
    pub(crate) fn shutdown(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.inner.shutdown())
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
    }

    /// Return delivery diagnostics recorded by a stream sink.
    pub(crate) fn runtime_diagnostics(&self) -> PyExporterRuntimeDiagnostics {
        PyExporterRuntimeDiagnostics {
            inner: self.inner.runtime_diagnostics(),
        }
    }

    pub(crate) fn __repr__(&self) -> String {
        "<AtofExporter>".to_string()
    }
}

// ---------------------------------------------------------------------------
// OpenTelemetry subscriber
// ---------------------------------------------------------------------------

/// Mutable configuration object for the OpenTelemetry subscriber.
///
/// Create the config, update fields as needed, then pass it to
/// ``OpenTelemetrySubscriber(config)``.
///
/// Example:
/// ```python
/// config = OpenTelemetryConfig("full", "http://localhost:4318/v1/traces")
/// config.service_name = "demo-agent"
/// ```
#[pyclass(name = "OpenTelemetryConfig", module = "nemo_relay._native", frozen)]
pub struct PyOpenTelemetryConfig {
    #[pyo3(get, name = "type")]
    pub(crate) otel_type: Settable<String>,
    #[pyo3(get)]
    pub(crate) transport: Settable<String>,
    #[pyo3(get)]
    pub(crate) endpoint: Settable<String>,
    #[pyo3(get)]
    pub(crate) tls: Settable<Option<Py<PyOpenTelemetryTlsConfig>>>,
    #[pyo3(get)]
    pub(crate) service_name: Settable<String>,
    #[pyo3(get)]
    pub(crate) service_namespace: Settable<Option<String>>,
    #[pyo3(get)]
    pub(crate) service_version: Settable<Option<String>>,
    #[pyo3(get)]
    pub(crate) instrumentation_scope: Settable<String>,
    #[pyo3(get)]
    pub(crate) timeout_millis: Settable<u64>,
    #[pyo3(get)]
    pub(crate) completed_span_context_ttl_millis: Settable<u64>,
    #[pyo3(get)]
    pub(crate) mark_projection: Settable<String>,
    #[pyo3(get)]
    pub(crate) mark_exclude_names: Settable<Py<PyList>>,
    #[pyo3(get)]
    pub(crate) headers: Settable<Py<PyDict>>,
    #[pyo3(get)]
    pub(crate) header_env: Settable<Py<PyDict>>,
    #[pyo3(get)]
    pub(crate) allow_insecure: Settable<bool>,
    #[pyo3(get)]
    pub(crate) resource_attributes: Settable<Py<PyDict>>,
    #[pyo3(get)]
    pub(crate) attribute_mappings: Settable<Py<PyAny>>,
    #[pyo3(get)]
    pub(crate) promote_metadata_prefixes: Settable<Py<PyList>>,
    #[pyo3(get)]
    pub(crate) promote_resource_metadata_prefixes: Settable<Py<PyList>>,
}

/// Configuration for an OpenTelemetry subscriber writing OTLP to a local file.
///
/// Example:
/// ```python
/// config = OpenTelemetryFileSinkConfig("full", "/tmp/relay-traces")
/// ```
#[pyclass(
    name = "OpenTelemetryFileSinkConfig",
    module = "nemo_relay._native",
    frozen
)]
pub(crate) struct PyOtlpFileSink {
    #[pyo3(get, name = "type")]
    pub(crate) otel_type: Settable<String>,
    #[pyo3(get)]
    pub(crate) service_name: Settable<String>,
    #[pyo3(get)]
    pub(crate) service_namespace: Settable<Option<String>>,
    #[pyo3(get)]
    pub(crate) service_version: Settable<Option<String>>,
    #[pyo3(get)]
    pub(crate) instrumentation_scope: Settable<String>,
    #[pyo3(get)]
    pub(crate) output_directory: Settable<String>,
    #[pyo3(get)]
    pub(crate) filename: Settable<Option<String>>,
    #[pyo3(get)]
    pub(crate) format: Settable<String>,
    #[pyo3(get)]
    pub(crate) mode: Settable<String>,
    #[pyo3(get)]
    pub(crate) completed_span_context_ttl_millis: Settable<u64>,
    #[pyo3(get)]
    pub(crate) mark_projection: Settable<String>,
    #[pyo3(get)]
    pub(crate) mark_exclude_names: Settable<Py<PyList>>,
    #[pyo3(get)]
    pub(crate) promote_metadata_prefixes: Settable<Py<PyList>>,
    #[pyo3(get)]
    pub(crate) promote_resource_metadata_prefixes: Settable<Py<PyList>>,
    pub(crate) resource_attributes: Mutex<HashMap<String, String>>,
    #[pyo3(get)]
    pub(crate) attribute_mappings: Settable<Py<PyAny>>,
}

#[pymethods]
impl PyOtlpFileSink {
    #[new]
    #[pyo3(signature = (otel_type, output_directory, filename=None, format="json_lines", mode="overwrite"))]
    pub(crate) fn new(
        py: Python<'_>,
        otel_type: String,
        output_directory: String,
        filename: Option<String>,
        format: &str,
        mode: &str,
    ) -> PyResult<Self> {
        Ok(Self {
            otel_type: Settable::new(otel_type),
            service_name: Settable::new("unknown_service".to_string()),
            service_namespace: Settable::new(None),
            service_version: Settable::new(None),
            instrumentation_scope: Settable::new("opentelemetry".to_string()),
            output_directory: Settable::new(output_directory),
            filename: Settable::new(filename),
            format: Settable::new(format.to_string()),
            mode: Settable::new(mode.to_string()),
            completed_span_context_ttl_millis: Settable::new(60_000),
            mark_projection: Settable::new("inherit".to_string()),
            mark_exclude_names: Settable::new(string_list(
                py,
                nemo_relay_observability::default_mark_exclude_names(),
            )?),
            promote_metadata_prefixes: Settable::new(PyList::empty(py).unbind()),
            promote_resource_metadata_prefixes: Settable::new(PyList::empty(py).unbind()),
            resource_attributes: Mutex::default(),
            attribute_mappings: Settable::new(PyList::empty(py).into_any().unbind()),
        })
    }

    /// Add an OpenTelemetry resource attribute.
    pub(crate) fn set_resource_attribute(&self, key: String, value: String) {
        self.resource_attributes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(key, value);
    }

    #[setter]
    #[pyo3(name = "type")]
    fn set_otel_type(&self, otel_type: String) {
        self.otel_type.set(otel_type);
    }

    #[setter]
    fn set_service_name(&self, service_name: String) {
        self.service_name.set(service_name);
    }

    #[setter]
    fn set_service_namespace(&self, service_namespace: Option<String>) {
        self.service_namespace.set(service_namespace);
    }

    #[setter]
    fn set_service_version(&self, service_version: Option<String>) {
        self.service_version.set(service_version);
    }

    #[setter]
    fn set_instrumentation_scope(&self, instrumentation_scope: String) {
        self.instrumentation_scope.set(instrumentation_scope);
    }

    #[setter]
    fn set_output_directory(&self, output_directory: String) {
        self.output_directory.set(output_directory);
    }

    #[setter]
    fn set_filename(&self, filename: Option<String>) {
        self.filename.set(filename);
    }

    #[setter]
    fn set_format(&self, format: String) {
        self.format.set(format);
    }

    #[setter]
    fn set_mode(&self, mode: String) {
        self.mode.set(mode);
    }

    #[setter]
    fn set_completed_span_context_ttl_millis(&self, completed_span_context_ttl_millis: u64) {
        self.completed_span_context_ttl_millis
            .set(completed_span_context_ttl_millis);
    }

    #[setter]
    fn set_mark_projection(&self, mark_projection: String) {
        self.mark_projection.set(mark_projection);
    }

    #[setter]
    fn set_mark_exclude_names(&self, py: Python<'_>, names: Vec<String>) -> PyResult<()> {
        self.mark_exclude_names.set(string_list(py, names)?);
        Ok(())
    }

    #[setter]
    fn set_promote_metadata_prefixes(&self, py: Python<'_>, prefixes: Vec<String>) -> PyResult<()> {
        self.promote_metadata_prefixes
            .set(string_list(py, prefixes)?);
        Ok(())
    }

    #[setter]
    fn set_promote_resource_metadata_prefixes(
        &self,
        py: Python<'_>,
        prefixes: Vec<String>,
    ) -> PyResult<()> {
        self.promote_resource_metadata_prefixes
            .set(string_list(py, prefixes)?);
        Ok(())
    }

    #[setter]
    pub(crate) fn set_attribute_mappings(&self, mappings: &Bound<'_, PyAny>) -> PyResult<()> {
        self.attribute_mappings.set(python_value(
            mappings.py(),
            &parse_attribute_mappings(mappings)?,
        )?);
        Ok(())
    }

    pub(crate) fn __repr__(&self, py: Python<'_>) -> String {
        format!(
            "<OpenTelemetryFileSinkConfig output_directory={:?} format={:?}>",
            self.output_directory.get(py),
            self.format.get(py)
        )
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.mark_exclude_names.traverse(&visit)?;
        self.promote_metadata_prefixes.traverse(&visit)?;
        self.promote_resource_metadata_prefixes.traverse(&visit)?;
        self.attribute_mappings.traverse(&visit)
    }
}

impl PyOtlpFileSink {
    pub(crate) fn to_rust_config(
        &self,
        py: Python<'_>,
    ) -> PyResult<nemo_relay_observability::otel::OpenTelemetryFileSinkConfig> {
        let otel_type = parse_py_otel_type(&self.otel_type.get(py))?;
        let mut config = nemo_relay_observability::otel::OpenTelemetryFileSinkConfig::new(
            otel_type,
            self.to_settings(py)?,
        )
        .with_instrumentation_scope(self.instrumentation_scope.get(py));
        let service_name = self.service_name.get(py);
        if service_name != "unknown_service" {
            config = config.with_service_name(service_name);
        }
        if let Some(namespace) = self.service_namespace.get(py) {
            config = config.with_service_namespace(namespace);
        }
        if let Some(version) = self.service_version.get(py) {
            config = config.with_service_version(version);
        }
        for (key, value) in self
            .resource_attributes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
        {
            config = config.with_resource_attribute(key.clone(), value.clone());
        }
        let completed_span_context_ttl_millis = self.completed_span_context_ttl_millis.get(py);
        if completed_span_context_ttl_millis == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "completed_span_context_ttl_millis must be greater than 0",
            ));
        }
        let mark_projection =
            serde_json::from_value(serde_json::Value::String(self.mark_projection.get(py)))
                .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
        let attribute_mappings =
            parse_attribute_mappings(self.attribute_mappings.get(py).bind(py))?;
        let promote_metadata_prefixes =
            metadata_promotion_prefixes(py, &self.promote_metadata_prefixes.get(py))?;
        let promote_resource_metadata_prefixes =
            metadata_promotion_prefixes(py, &self.promote_resource_metadata_prefixes.get(py))?;
        Ok(config
            .with_completed_span_context_ttl(std::time::Duration::from_millis(
                completed_span_context_ttl_millis,
            ))
            .with_mark_projection(mark_projection)
            .with_mark_exclude_names(
                self.mark_exclude_names
                    .get(py)
                    .bind(py)
                    .extract::<Vec<String>>()?,
            )
            .with_attribute_mappings(attribute_mappings)
            .with_promote_metadata_prefixes(promote_metadata_prefixes)
            .with_promote_resource_metadata_prefixes(promote_resource_metadata_prefixes))
    }
}

fn parse_py_otel_type(value: &str) -> PyResult<nemo_relay_observability::OpenTelemetryType> {
    match value {
        "full" => Ok(nemo_relay_observability::OpenTelemetryType::Full),
        "gen_ai" => Ok(nemo_relay_observability::OpenTelemetryType::GenAi),
        "openinference" => Ok(nemo_relay_observability::OpenTelemetryType::OpenInference),
        other => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "type must be 'full', 'gen_ai', or 'openinference', got {other:?}"
        ))),
    }
}

impl PyOtlpFileSink {
    fn to_settings(
        &self,
        py: Python<'_>,
    ) -> PyResult<nemo_relay_observability::otel::OtlpFileSinkSettings> {
        nemo_relay_observability::otel::OtlpFileSinkSettings::from_parts(
            &self.output_directory.get(py),
            self.filename.get(py).as_deref(),
            Some(self.format.get(py).as_str()),
            Some(self.mode.get(py).as_str()),
        )
        .map_err(pyo3::exceptions::PyValueError::new_err)
    }
}

impl PyOpenTelemetryConfig {
    pub(crate) fn to_rust_config(
        &self,
        py: Python<'_>,
    ) -> PyResult<nemo_relay_observability::otel::OpenTelemetryConfig> {
        let otel_type = match self.otel_type.get(py).as_str() {
            "full" => nemo_relay_observability::OpenTelemetryType::Full,
            "gen_ai" => nemo_relay_observability::OpenTelemetryType::GenAi,
            "openinference" => nemo_relay_observability::OpenTelemetryType::OpenInference,
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "type must be 'full', 'gen_ai', or 'openinference', got {other:?}"
                )));
            }
        };
        let endpoint = self.endpoint.get(py);
        validate_otel_signal_endpoint(&endpoint)?;
        let transport = parse_otel_signal_transport(&self.transport.get(py))?;
        let mut config =
            nemo_relay_observability::otel::OpenTelemetryConfig::new(otel_type, endpoint)
                .with_transport(transport)
                .with_timeout(Duration::from_millis(self.timeout_millis.get(py)));
        config = config
            .with_service_name(self.service_name.get(py))
            .with_instrumentation_scope(self.instrumentation_scope.get(py))
            .with_completed_span_context_ttl(Duration::from_millis(
                self.completed_span_context_ttl_millis.get(py),
            ));

        if let Some(namespace) = self.service_namespace.get(py) {
            config = config.with_service_namespace(namespace);
        }
        if let Some(version) = self.service_version.get(py) {
            config = config.with_service_version(version);
        }
        for (key, value) in string_map(self.headers.get(py).bind(py), "headers")? {
            config = config.with_header(key, value);
        }
        for (key, variable) in string_map(self.header_env.get(py).bind(py), "header_env")? {
            config = config.with_header_env(key, variable);
        }
        if let Some(tls) = self.tls.get(py) {
            config = config.with_tls(tls.get().to_rust(py));
        }
        config = config.with_allow_insecure(self.allow_insecure.get(py));
        for (key, value) in string_map(
            self.resource_attributes.get(py).bind(py),
            "resource_attributes",
        )? {
            config = config.with_resource_attribute(key, value);
        }
        let mark_projection =
            serde_json::from_value(serde_json::Value::String(self.mark_projection.get(py)))
                .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
        let attribute_mappings =
            parse_attribute_mappings(self.attribute_mappings.get(py).bind(py))?;
        let promote_metadata_prefixes =
            metadata_promotion_prefixes(py, &self.promote_metadata_prefixes.get(py))?;
        let promote_resource_metadata_prefixes =
            metadata_promotion_prefixes(py, &self.promote_resource_metadata_prefixes.get(py))?;
        Ok(config
            .with_mark_projection(mark_projection)
            .with_mark_exclude_names(
                self.mark_exclude_names
                    .get(py)
                    .bind(py)
                    .extract::<Vec<String>>()?,
            )
            .with_attribute_mappings(attribute_mappings)
            .with_promote_metadata_prefixes(promote_metadata_prefixes)
            .with_promote_resource_metadata_prefixes(promote_resource_metadata_prefixes))
    }
}

#[pymethods]
impl PyOpenTelemetryConfig {
    #[new]
    pub(crate) fn new(py: Python<'_>, otel_type: String, endpoint: String) -> PyResult<Self> {
        Ok(Self {
            otel_type: Settable::new(otel_type),
            transport: Settable::new("http_binary".to_string()),
            endpoint: Settable::new(endpoint),
            tls: Settable::new(None),
            service_name: Settable::new("unknown_service".to_string()),
            service_namespace: Settable::new(None),
            service_version: Settable::new(None),
            instrumentation_scope: Settable::new("opentelemetry".to_string()),
            timeout_millis: Settable::new(3_000),
            completed_span_context_ttl_millis: Settable::new(60_000),
            mark_projection: Settable::new("inherit".to_string()),
            mark_exclude_names: Settable::new(string_list(
                py,
                nemo_relay_observability::default_mark_exclude_names(),
            )?),
            headers: Settable::new(PyDict::new(py).unbind()),
            header_env: Settable::new(PyDict::new(py).unbind()),
            allow_insecure: Settable::new(false),
            resource_attributes: Settable::new(PyDict::new(py).unbind()),
            attribute_mappings: Settable::new(PyList::empty(py).into_any().unbind()),
            promote_metadata_prefixes: Settable::new(PyList::empty(py).unbind()),
            promote_resource_metadata_prefixes: Settable::new(PyList::empty(py).unbind()),
        })
    }

    #[setter]
    #[pyo3(name = "type")]
    fn set_otel_type(&self, otel_type: String) {
        self.otel_type.set(otel_type);
    }

    #[setter]
    fn set_transport(&self, transport: String) {
        self.transport.set(transport);
    }

    #[setter]
    fn set_endpoint(&self, endpoint: String) {
        self.endpoint.set(endpoint);
    }

    #[setter]
    fn set_tls(&self, tls: Option<Py<PyOpenTelemetryTlsConfig>>) {
        self.tls.set(tls);
    }

    #[setter]
    fn set_service_name(&self, service_name: String) {
        self.service_name.set(service_name);
    }

    #[setter]
    fn set_service_namespace(&self, service_namespace: Option<String>) {
        self.service_namespace.set(service_namespace);
    }

    #[setter]
    fn set_service_version(&self, service_version: Option<String>) {
        self.service_version.set(service_version);
    }

    #[setter]
    fn set_instrumentation_scope(&self, instrumentation_scope: String) {
        self.instrumentation_scope.set(instrumentation_scope);
    }

    #[setter]
    fn set_timeout_millis(&self, timeout_millis: u64) {
        self.timeout_millis.set(timeout_millis);
    }

    #[setter]
    fn set_completed_span_context_ttl_millis(&self, completed_span_context_ttl_millis: u64) {
        self.completed_span_context_ttl_millis
            .set(completed_span_context_ttl_millis);
    }

    #[setter]
    fn set_mark_projection(&self, mark_projection: String) {
        self.mark_projection.set(mark_projection);
    }

    #[setter]
    fn set_allow_insecure(&self, allow_insecure: bool) {
        self.allow_insecure.set(allow_insecure);
    }

    #[setter]
    pub(crate) fn set_headers(&self, headers: &Bound<'_, PyAny>) -> PyResult<()> {
        self.headers.set(string_dict(headers, "headers")?);
        Ok(())
    }

    #[setter]
    pub(crate) fn set_header_env(&self, header_env: &Bound<'_, PyAny>) -> PyResult<()> {
        self.header_env.set(string_dict(header_env, "header_env")?);
        Ok(())
    }

    #[setter]
    pub(crate) fn set_resource_attributes(
        &self,
        resource_attributes: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        self.resource_attributes
            .set(string_dict(resource_attributes, "resource_attributes")?);
        Ok(())
    }

    #[setter]
    fn set_mark_exclude_names(&self, py: Python<'_>, names: Vec<String>) -> PyResult<()> {
        self.mark_exclude_names.set(string_list(py, names)?);
        Ok(())
    }

    #[setter]
    fn set_promote_metadata_prefixes(&self, py: Python<'_>, prefixes: Vec<String>) -> PyResult<()> {
        self.promote_metadata_prefixes
            .set(string_list(py, prefixes)?);
        Ok(())
    }

    #[setter]
    fn set_promote_resource_metadata_prefixes(
        &self,
        py: Python<'_>,
        prefixes: Vec<String>,
    ) -> PyResult<()> {
        self.promote_resource_metadata_prefixes
            .set(string_list(py, prefixes)?);
        Ok(())
    }

    #[setter]
    pub(crate) fn set_attribute_mappings(&self, mappings: &Bound<'_, PyAny>) -> PyResult<()> {
        self.attribute_mappings.set(python_value(
            mappings.py(),
            &parse_attribute_mappings(mappings)?,
        )?);
        Ok(())
    }

    pub(crate) fn set_header(&self, py: Python<'_>, key: String, value: String) -> PyResult<()> {
        self.headers.get(py).bind(py).set_item(key, value)
    }

    pub(crate) fn set_header_from_env(
        &self,
        py: Python<'_>,
        key: String,
        variable: String,
    ) -> PyResult<()> {
        self.header_env.get(py).bind(py).set_item(key, variable)
    }

    pub(crate) fn set_resource_attribute(
        &self,
        py: Python<'_>,
        key: String,
        value: String,
    ) -> PyResult<()> {
        self.resource_attributes
            .get(py)
            .bind(py)
            .set_item(key, value)
    }

    pub(crate) fn __repr__(&self, py: Python<'_>) -> String {
        format!(
            "<OpenTelemetryConfig transport={:?} endpoint={:?}>",
            self.transport.get(py),
            self.endpoint.get(py)
        )
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.tls.traverse(&visit)?;
        self.mark_exclude_names.traverse(&visit)?;
        self.headers.traverse(&visit)?;
        self.header_env.traverse(&visit)?;
        self.resource_attributes.traverse(&visit)?;
        self.attribute_mappings.traverse(&visit)?;
        self.promote_metadata_prefixes.traverse(&visit)?;
        self.promote_resource_metadata_prefixes.traverse(&visit)
    }
}

/// OpenTelemetry-backed event subscriber.
///
/// Construct it from an ``OpenTelemetryConfig``, register it with a subscriber
/// name, then call ``force_flush()`` or ``shutdown()`` when appropriate.
#[pyclass(
    name = "OpenTelemetrySubscriber",
    module = "nemo_relay._native",
    frozen
)]
pub struct PyOpenTelemetrySubscriber {
    inner: DetachedDrop<nemo_relay_observability::otel::OpenTelemetrySubscriber>,
}

#[pymethods]
impl PyOpenTelemetrySubscriber {
    #[new]
    pub(crate) fn new(config: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(file_sink) = config.extract::<PyRef<'_, PyOtlpFileSink>>() {
            let rust_config = file_sink.to_rust_config(config.py())?;
            let inner = nemo_relay_plugin_host::exporter::opentelemetry_file(rust_config)
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
            return Ok(Self {
                inner: DetachedDrop::new(inner),
            });
        }
        let config = config
            .extract::<PyRef<'_, PyOpenTelemetryConfig>>()
            .map_err(|_| {
                pyo3::exceptions::PyTypeError::new_err(
                    "config must be an OpenTelemetryConfig or OpenTelemetryFileSinkConfig",
                )
            })?;
        let rust_config = config.to_rust_config(config.py())?;
        let inner = nemo_relay_plugin_host::exporter::opentelemetry(rust_config)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self {
            inner: DetachedDrop::new(inner),
        })
    }

    /// Register this subscriber globally with the given name.
    pub(crate) fn register(&self, name: String) -> PyResult<()> {
        self.inner
            .register(&name)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
    }

    /// Deregister a subscriber by name. Returns ``True`` if found.
    pub(crate) fn deregister(&self, name: String) -> PyResult<bool> {
        self.inner
            .deregister(&name)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
    }

    /// Force a flush of finished spans through the exporter.
    ///
    /// A successful flush updates ``runtime_diagnostics()`` with queue drops observed so far.
    pub(crate) fn force_flush(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.inner.force_flush())
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
    }

    /// Shut down the underlying tracer provider.
    pub(crate) fn shutdown(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.inner.shutdown())
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
    }

    /// Return a bounded snapshot of exporter and event-processing diagnostics.
    pub(crate) fn runtime_diagnostics(&self) -> PyExporterRuntimeDiagnostics {
        PyExporterRuntimeDiagnostics {
            inner: self.inner.runtime_diagnostics(),
        }
    }

    pub(crate) fn __repr__(&self) -> String {
        "<OpenTelemetrySubscriber>".to_string()
    }
}

fn parse_otel_signal_transport(
    transport: &str,
) -> PyResult<nemo_relay_observability::otel::OtlpTransport> {
    match transport {
        "http_binary" => Ok(nemo_relay_observability::otel::OtlpTransport::HttpBinary),
        "grpc" => Ok(nemo_relay_observability::otel::OtlpTransport::Grpc),
        other => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "transport must be 'http_binary' or 'grpc', got {other:?}"
        ))),
    }
}

fn validate_otel_signal_endpoint(endpoint: &str) -> PyResult<()> {
    if endpoint.trim().is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "endpoint is required and must be nonblank",
        ));
    }
    Ok(())
}

/// Mutable configuration for an OTLP log subscriber.
#[pyclass(name = "OpenTelemetryLogConfig", module = "nemo_relay._native", frozen)]
pub struct PyOpenTelemetryLogConfig {
    #[pyo3(get)]
    pub(crate) transport: Settable<String>,
    #[pyo3(get)]
    pub(crate) endpoint: Settable<String>,
    #[pyo3(get)]
    pub(crate) tls: Settable<Option<Py<PyOpenTelemetryTlsConfig>>>,
    #[pyo3(get)]
    pub(crate) service_name: Settable<String>,
    #[pyo3(get)]
    pub(crate) service_namespace: Settable<Option<String>>,
    #[pyo3(get)]
    pub(crate) service_version: Settable<Option<String>>,
    #[pyo3(get)]
    pub(crate) instrumentation_scope: Settable<String>,
    #[pyo3(get)]
    pub(crate) timeout_millis: Settable<u64>,
    #[pyo3(get)]
    pub(crate) minimum_severity: Settable<PyLogSeverity>,
    #[pyo3(get)]
    pub(crate) max_queue_size: Settable<usize>,
    #[pyo3(get)]
    pub(crate) max_export_batch_size: Settable<usize>,
    #[pyo3(get)]
    pub(crate) scheduled_delay_millis: Settable<u64>,
    #[pyo3(get)]
    pub(crate) completed_span_context_ttl_millis: Settable<u64>,
    #[pyo3(get)]
    pub(crate) headers: Settable<Py<PyDict>>,
    #[pyo3(get)]
    pub(crate) header_env: Settable<Py<PyDict>>,
    #[pyo3(get)]
    pub(crate) allow_insecure: Settable<bool>,
    #[pyo3(get)]
    pub(crate) resource_attributes: Settable<Py<PyDict>>,
}

impl PyOpenTelemetryLogConfig {
    fn to_rust_config(
        &self,
        py: Python<'_>,
    ) -> PyResult<nemo_relay_observability::otel_logs::OpenTelemetryLogConfig> {
        let endpoint = self.endpoint.get(py);
        validate_otel_signal_endpoint(&endpoint)?;
        let mut config = nemo_relay_observability::otel_logs::OpenTelemetryLogConfig::new(endpoint)
            .with_transport(parse_otel_signal_transport(&self.transport.get(py))?)
            .with_service_name(self.service_name.get(py))
            .with_instrumentation_scope(self.instrumentation_scope.get(py))
            .with_timeout(Duration::from_millis(self.timeout_millis.get(py)))
            .with_minimum_severity(self.minimum_severity.get(py).into())
            .with_max_queue_size(self.max_queue_size.get(py))
            .with_max_export_batch_size(self.max_export_batch_size.get(py))
            .with_scheduled_delay(Duration::from_millis(self.scheduled_delay_millis.get(py)))
            .with_completed_span_context_ttl(Duration::from_millis(
                self.completed_span_context_ttl_millis.get(py),
            ));
        if let Some(namespace) = self.service_namespace.get(py) {
            config = config.with_service_namespace(namespace);
        }
        if let Some(version) = self.service_version.get(py) {
            config = config.with_service_version(version);
        }
        for (key, value) in string_map(self.headers.get(py).bind(py), "headers")? {
            config = config.with_header(key, value);
        }
        for (key, variable) in string_map(self.header_env.get(py).bind(py), "header_env")? {
            config = config.with_header_env(key, variable);
        }
        if let Some(tls) = self.tls.get(py) {
            config = config.with_tls(tls.get().to_rust(py));
        }
        config = config.with_allow_insecure(self.allow_insecure.get(py));
        for (key, value) in string_map(
            self.resource_attributes.get(py).bind(py),
            "resource_attributes",
        )? {
            config = config.with_resource_attribute(key, value);
        }
        Ok(config)
    }
}

#[pymethods]
impl PyOpenTelemetryLogConfig {
    #[new]
    fn new(py: Python<'_>, endpoint: String) -> Self {
        Self {
            transport: Settable::new("http_binary".into()),
            endpoint: Settable::new(endpoint),
            tls: Settable::new(None),
            service_name: Settable::new("unknown_service".into()),
            service_namespace: Settable::new(None),
            service_version: Settable::new(None),
            instrumentation_scope: Settable::new("opentelemetry".into()),
            timeout_millis: Settable::new(3_000),
            minimum_severity: Settable::new(PyLogSeverity::Info),
            max_queue_size: Settable::new(2_048),
            max_export_batch_size: Settable::new(512),
            scheduled_delay_millis: Settable::new(1_000),
            completed_span_context_ttl_millis: Settable::new(60_000),
            headers: Settable::new(PyDict::new(py).unbind()),
            header_env: Settable::new(PyDict::new(py).unbind()),
            allow_insecure: Settable::new(false),
            resource_attributes: Settable::new(PyDict::new(py).unbind()),
        }
    }

    #[setter]
    fn set_transport(&self, transport: String) {
        self.transport.set(transport);
    }

    #[setter]
    fn set_endpoint(&self, endpoint: String) {
        self.endpoint.set(endpoint);
    }

    #[setter]
    fn set_tls(&self, tls: Option<Py<PyOpenTelemetryTlsConfig>>) {
        self.tls.set(tls);
    }

    #[setter]
    fn set_service_name(&self, service_name: String) {
        self.service_name.set(service_name);
    }

    #[setter]
    fn set_service_namespace(&self, service_namespace: Option<String>) {
        self.service_namespace.set(service_namespace);
    }

    #[setter]
    fn set_service_version(&self, service_version: Option<String>) {
        self.service_version.set(service_version);
    }

    #[setter]
    fn set_instrumentation_scope(&self, instrumentation_scope: String) {
        self.instrumentation_scope.set(instrumentation_scope);
    }

    #[setter]
    fn set_timeout_millis(&self, timeout_millis: u64) {
        self.timeout_millis.set(timeout_millis);
    }

    #[setter]
    fn set_minimum_severity(&self, minimum_severity: PyLogSeverity) {
        self.minimum_severity.set(minimum_severity);
    }

    #[setter]
    fn set_max_queue_size(&self, max_queue_size: usize) {
        self.max_queue_size.set(max_queue_size);
    }

    #[setter]
    fn set_max_export_batch_size(&self, max_export_batch_size: usize) {
        self.max_export_batch_size.set(max_export_batch_size);
    }

    #[setter]
    fn set_scheduled_delay_millis(&self, scheduled_delay_millis: u64) {
        self.scheduled_delay_millis.set(scheduled_delay_millis);
    }

    #[setter]
    fn set_completed_span_context_ttl_millis(&self, completed_span_context_ttl_millis: u64) {
        self.completed_span_context_ttl_millis
            .set(completed_span_context_ttl_millis);
    }

    #[setter]
    fn set_allow_insecure(&self, allow_insecure: bool) {
        self.allow_insecure.set(allow_insecure);
    }

    #[setter]
    fn set_headers(&self, headers: &Bound<'_, PyAny>) -> PyResult<()> {
        self.headers.set(string_dict(headers, "headers")?);
        Ok(())
    }

    #[setter]
    fn set_header_env(&self, header_env: &Bound<'_, PyAny>) -> PyResult<()> {
        self.header_env.set(string_dict(header_env, "header_env")?);
        Ok(())
    }

    #[setter]
    fn set_resource_attributes(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.resource_attributes
            .set(string_dict(value, "resource_attributes")?);
        Ok(())
    }

    fn set_header(&self, py: Python<'_>, key: String, value: String) -> PyResult<()> {
        self.headers.get(py).bind(py).set_item(key, value)
    }

    fn set_header_from_env(&self, py: Python<'_>, key: String, variable: String) -> PyResult<()> {
        self.header_env.get(py).bind(py).set_item(key, variable)
    }

    fn set_resource_attribute(&self, py: Python<'_>, key: String, value: String) -> PyResult<()> {
        self.resource_attributes
            .get(py)
            .bind(py)
            .set_item(key, value)
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.tls.traverse(&visit)?;
        self.headers.traverse(&visit)?;
        self.header_env.traverse(&visit)?;
        self.resource_attributes.traverse(&visit)
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        format!(
            "<OpenTelemetryLogConfig transport={:?} endpoint={:?}>",
            self.transport.get(py),
            self.endpoint.get(py)
        )
    }
}

/// OTLP log-backed Relay event subscriber.
#[pyclass(
    name = "OpenTelemetryLogSubscriber",
    module = "nemo_relay._native",
    frozen
)]
pub struct PyOpenTelemetryLogSubscriber {
    inner: DetachedDrop<nemo_relay_observability::otel_logs::OpenTelemetryLogSubscriber>,
}

#[pymethods]
impl PyOpenTelemetryLogSubscriber {
    #[new]
    fn new(config: PyRef<'_, PyOpenTelemetryLogConfig>) -> PyResult<Self> {
        let rust_config = config.to_rust_config(config.py())?;
        let inner = nemo_relay_plugin_host::exporter::opentelemetry_logs(rust_config)
            .map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))?;
        Ok(Self {
            inner: DetachedDrop::new(inner),
        })
    }

    fn register(&self, name: String) -> PyResult<()> {
        self.inner
            .register(&name)
            .map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))
    }

    fn deregister(&self, name: String) -> PyResult<bool> {
        self.inner
            .deregister(&name)
            .map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))
    }

    /// Flush queued Relay events and the OTLP log processor.
    ///
    /// A successful flush updates ``runtime_diagnostics()`` with queue drops observed so far.
    fn force_flush(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.inner.force_flush())
            .map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))
    }

    fn shutdown(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.inner.shutdown())
            .map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))
    }

    /// Return a bounded snapshot of exporter and event-processing diagnostics.
    fn runtime_diagnostics(&self) -> PyExporterRuntimeDiagnostics {
        PyExporterRuntimeDiagnostics {
            inner: self.inner.runtime_diagnostics(),
        }
    }

    fn __repr__(&self) -> &'static str {
        "<OpenTelemetryLogSubscriber>"
    }
}

/// Preferred aggregation temporality for OTLP metrics.
#[pyclass(
    name = "MetricTemporality",
    module = "nemo_relay._native",
    frozen,
    eq,
    eq_int,
    from_py_object
)]
#[derive(Clone, Copy, PartialEq)]
pub enum PyMetricTemporality {
    Cumulative = 0,
    Delta = 1,
    LowMemory = 2,
}

impl From<PyMetricTemporality> for nemo_relay_observability::otel_metrics::MetricTemporality {
    fn from(value: PyMetricTemporality) -> Self {
        match value {
            PyMetricTemporality::Cumulative => Self::Cumulative,
            PyMetricTemporality::Delta => Self::Delta,
            PyMetricTemporality::LowMemory => Self::LowMemory,
        }
    }
}

/// Mutable configuration for an OTLP metric subscriber.
#[pyclass(
    name = "OpenTelemetryMetricConfig",
    module = "nemo_relay._native",
    frozen
)]
pub struct PyOpenTelemetryMetricConfig {
    #[pyo3(get)]
    pub(crate) transport: Settable<String>,
    #[pyo3(get)]
    pub(crate) endpoint: Settable<String>,
    #[pyo3(get)]
    pub(crate) tls: Settable<Option<Py<PyOpenTelemetryTlsConfig>>>,
    #[pyo3(get)]
    pub(crate) service_name: Settable<String>,
    #[pyo3(get)]
    pub(crate) service_namespace: Settable<Option<String>>,
    #[pyo3(get)]
    pub(crate) service_version: Settable<Option<String>>,
    #[pyo3(get)]
    pub(crate) instrumentation_scope: Settable<String>,
    #[pyo3(get)]
    pub(crate) timeout_millis: Settable<u64>,
    #[pyo3(get)]
    pub(crate) export_interval_millis: Settable<u64>,
    #[pyo3(get)]
    pub(crate) temporality: Settable<PyMetricTemporality>,
    #[pyo3(get)]
    pub(crate) max_instruments: Settable<usize>,
    #[pyo3(get)]
    pub(crate) cardinality_limit: Settable<usize>,
    #[pyo3(get)]
    pub(crate) headers: Settable<Py<PyDict>>,
    #[pyo3(get)]
    pub(crate) header_env: Settable<Py<PyDict>>,
    #[pyo3(get)]
    pub(crate) allow_insecure: Settable<bool>,
    #[pyo3(get)]
    pub(crate) resource_attributes: Settable<Py<PyDict>>,
}

impl PyOpenTelemetryMetricConfig {
    fn to_rust_config(
        &self,
        py: Python<'_>,
    ) -> PyResult<nemo_relay_observability::otel_metrics::OpenTelemetryMetricConfig> {
        let endpoint = self.endpoint.get(py);
        validate_otel_signal_endpoint(&endpoint)?;
        let mut config =
            nemo_relay_observability::otel_metrics::OpenTelemetryMetricConfig::new(endpoint)
                .with_transport(parse_otel_signal_transport(&self.transport.get(py))?)
                .with_service_name(self.service_name.get(py))
                .with_instrumentation_scope(self.instrumentation_scope.get(py))
                .with_timeout(Duration::from_millis(self.timeout_millis.get(py)))
                .with_export_interval(Duration::from_millis(self.export_interval_millis.get(py)))
                .with_temporality(self.temporality.get(py).into())
                .with_max_instruments(self.max_instruments.get(py))
                .with_cardinality_limit(self.cardinality_limit.get(py));
        if let Some(namespace) = self.service_namespace.get(py) {
            config = config.with_service_namespace(namespace);
        }
        if let Some(version) = self.service_version.get(py) {
            config = config.with_service_version(version);
        }
        for (key, value) in string_map(self.headers.get(py).bind(py), "headers")? {
            config = config.with_header(key, value);
        }
        for (key, variable) in string_map(self.header_env.get(py).bind(py), "header_env")? {
            config = config.with_header_env(key, variable);
        }
        if let Some(tls) = self.tls.get(py) {
            config = config.with_tls(tls.get().to_rust(py));
        }
        config = config.with_allow_insecure(self.allow_insecure.get(py));
        for (key, value) in string_map(
            self.resource_attributes.get(py).bind(py),
            "resource_attributes",
        )? {
            config = config.with_resource_attribute(key, value);
        }
        Ok(config)
    }
}

#[pymethods]
impl PyOpenTelemetryMetricConfig {
    #[new]
    fn new(py: Python<'_>, endpoint: String) -> Self {
        Self {
            transport: Settable::new("http_binary".into()),
            endpoint: Settable::new(endpoint),
            tls: Settable::new(None),
            service_name: Settable::new("unknown_service".into()),
            service_namespace: Settable::new(None),
            service_version: Settable::new(None),
            instrumentation_scope: Settable::new("opentelemetry".into()),
            timeout_millis: Settable::new(3_000),
            export_interval_millis: Settable::new(60_000),
            temporality: Settable::new(PyMetricTemporality::Cumulative),
            max_instruments: Settable::new(256),
            cardinality_limit: Settable::new(2_000),
            headers: Settable::new(PyDict::new(py).unbind()),
            header_env: Settable::new(PyDict::new(py).unbind()),
            allow_insecure: Settable::new(false),
            resource_attributes: Settable::new(PyDict::new(py).unbind()),
        }
    }

    #[setter]
    fn set_transport(&self, transport: String) {
        self.transport.set(transport);
    }

    #[setter]
    fn set_endpoint(&self, endpoint: String) {
        self.endpoint.set(endpoint);
    }

    #[setter]
    fn set_tls(&self, tls: Option<Py<PyOpenTelemetryTlsConfig>>) {
        self.tls.set(tls);
    }

    #[setter]
    fn set_service_name(&self, service_name: String) {
        self.service_name.set(service_name);
    }

    #[setter]
    fn set_service_namespace(&self, service_namespace: Option<String>) {
        self.service_namespace.set(service_namespace);
    }

    #[setter]
    fn set_service_version(&self, service_version: Option<String>) {
        self.service_version.set(service_version);
    }

    #[setter]
    fn set_instrumentation_scope(&self, instrumentation_scope: String) {
        self.instrumentation_scope.set(instrumentation_scope);
    }

    #[setter]
    fn set_timeout_millis(&self, timeout_millis: u64) {
        self.timeout_millis.set(timeout_millis);
    }

    #[setter]
    fn set_export_interval_millis(&self, export_interval_millis: u64) {
        self.export_interval_millis.set(export_interval_millis);
    }

    #[setter]
    fn set_temporality(&self, temporality: PyMetricTemporality) {
        self.temporality.set(temporality);
    }

    #[setter]
    fn set_max_instruments(&self, max_instruments: usize) {
        self.max_instruments.set(max_instruments);
    }

    #[setter]
    fn set_cardinality_limit(&self, cardinality_limit: usize) {
        self.cardinality_limit.set(cardinality_limit);
    }

    #[setter]
    fn set_allow_insecure(&self, allow_insecure: bool) {
        self.allow_insecure.set(allow_insecure);
    }

    #[setter]
    fn set_headers(&self, headers: &Bound<'_, PyAny>) -> PyResult<()> {
        self.headers.set(string_dict(headers, "headers")?);
        Ok(())
    }

    #[setter]
    fn set_header_env(&self, header_env: &Bound<'_, PyAny>) -> PyResult<()> {
        self.header_env.set(string_dict(header_env, "header_env")?);
        Ok(())
    }

    #[setter]
    fn set_resource_attributes(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.resource_attributes
            .set(string_dict(value, "resource_attributes")?);
        Ok(())
    }

    fn set_header(&self, py: Python<'_>, key: String, value: String) -> PyResult<()> {
        self.headers.get(py).bind(py).set_item(key, value)
    }

    fn set_header_from_env(&self, py: Python<'_>, key: String, variable: String) -> PyResult<()> {
        self.header_env.get(py).bind(py).set_item(key, variable)
    }

    fn set_resource_attribute(&self, py: Python<'_>, key: String, value: String) -> PyResult<()> {
        self.resource_attributes
            .get(py)
            .bind(py)
            .set_item(key, value)
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        self.tls.traverse(&visit)?;
        self.headers.traverse(&visit)?;
        self.header_env.traverse(&visit)?;
        self.resource_attributes.traverse(&visit)
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        format!(
            "<OpenTelemetryMetricConfig transport={:?} endpoint={:?}>",
            self.transport.get(py),
            self.endpoint.get(py)
        )
    }
}

/// OTLP metric-backed Relay event subscriber.
#[pyclass(
    name = "OpenTelemetryMetricSubscriber",
    module = "nemo_relay._native",
    frozen
)]
pub struct PyOpenTelemetryMetricSubscriber {
    inner: DetachedDrop<nemo_relay_observability::otel_metrics::OpenTelemetryMetricSubscriber>,
}

#[pymethods]
impl PyOpenTelemetryMetricSubscriber {
    #[new]
    fn new(config: PyRef<'_, PyOpenTelemetryMetricConfig>) -> PyResult<Self> {
        let rust_config = config.to_rust_config(config.py())?;
        let inner = nemo_relay_plugin_host::exporter::opentelemetry_metrics(rust_config)
            .map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))?;
        Ok(Self {
            inner: DetachedDrop::new(inner),
        })
    }

    fn register(&self, name: String) -> PyResult<()> {
        self.inner
            .register(&name)
            .map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))
    }

    fn deregister(&self, name: String) -> PyResult<bool> {
        self.inner
            .deregister(&name)
            .map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))
    }

    fn force_flush(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.inner.force_flush())
            .map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))
    }

    fn shutdown(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.inner.shutdown())
            .map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))
    }

    /// Return a bounded snapshot of exporter and event-processing diagnostics.
    fn runtime_diagnostics(&self) -> PyExporterRuntimeDiagnostics {
        PyExporterRuntimeDiagnostics {
            inner: self.inner.runtime_diagnostics(),
        }
    }

    fn __repr__(&self) -> &'static str {
        "<OpenTelemetryMetricSubscriber>"
    }
}
