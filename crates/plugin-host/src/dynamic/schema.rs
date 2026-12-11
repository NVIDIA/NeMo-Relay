// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Non-interactive dynamic-plugin JSON Schema validation.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use jsonschema::{Draft, ReferencingError, Registry, Retrieve, Uri, uri};
use serde_json::Value as Json;

use super::{DynamicPluginManifest, read_regular_file_with_limit};
use crate::{PluginError, Result};

const MAX_CONFIG_SCHEMA_BYTES: usize = 1024 * 1024;
const DEFAULT_SCHEMA_BASE_URI: &str = "json-schema:///";
const DRAFT_7_URIS: [&str; 4] = [
    "http://json-schema.org/draft-07/schema",
    "http://json-schema.org/draft-07/schema#",
    "https://json-schema.org/draft-07/schema",
    "https://json-schema.org/draft-07/schema#",
];
const DRAFT_2020_12_URIS: [&str; 4] = [
    "https://json-schema.org/draft/2020-12/schema",
    "https://json-schema.org/draft/2020-12/schema#",
    "http://json-schema.org/draft/2020-12/schema",
    "http://json-schema.org/draft/2020-12/schema#",
];

struct InlineSchemaRetriever;

impl Retrieve for InlineSchemaRetriever {
    fn retrieve(
        &self,
        uri: &Uri<String>,
    ) -> std::result::Result<Json, Box<dyn std::error::Error + Send + Sync>> {
        Err(format!("external schema retrieval is disabled for '{uri}'").into())
    }
}

/// Validates dynamic component configuration against its manifest-declared local schema.
pub fn validate_dynamic_plugin_config_schema(
    manifest: &DynamicPluginManifest,
    manifest_ref: &str,
    config: &Json,
) -> Result<()> {
    let Some((path, schema)) = compile_manifest_schema(manifest, manifest_ref)? else {
        return Ok(());
    };
    schema.validate(config).map_err(|error| {
        PluginError::InvalidConfig(format!(
            "dynamic plugin '{}' configuration at JSON pointer '{}' does not satisfy {}: {}",
            manifest.plugin.id,
            error.instance_path(),
            path.display(),
            error.masked_with("<redacted>")
        ))
    })
}

/// Checks a manifest-declared schema before host configuration is available.
pub fn validate_dynamic_plugin_config_schema_definition(
    manifest: &DynamicPluginManifest,
    manifest_ref: &str,
) -> Result<()> {
    compile_manifest_schema(manifest, manifest_ref).map(|_| ())
}

fn compile_manifest_schema(
    manifest: &DynamicPluginManifest,
    manifest_ref: &str,
) -> Result<Option<(PathBuf, jsonschema::Validator)>> {
    manifest
        .resolve_config_schema_path(manifest_ref)?
        .map(|path| load_schema(manifest.plugin.id.trim(), &path).map(|schema| (path, schema)))
        .transpose()
}

fn load_schema(plugin_id: &str, path: &Path) -> Result<jsonschema::Validator> {
    let bytes = read_regular_file_with_limit(
        path,
        "dynamic plugin config schema",
        MAX_CONFIG_SCHEMA_BYTES as u64,
    )
    .map_err(|error| {
        PluginError::InvalidConfig(format!(
            "dynamic plugin '{plugin_id}' failed to read schema {}: {error}",
            path.display()
        ))
    })?;
    let schema: Json = serde_json::from_slice(&bytes).map_err(|error| {
        PluginError::InvalidConfig(format!(
            "dynamic plugin '{plugin_id}' config schema {} is not valid JSON: {error}",
            path.display()
        ))
    })?;
    reject_nonlocal_references(plugin_id, path, &schema)?;
    let draft = match schema.get("$schema") {
        None => Draft::Draft202012,
        Some(Json::String(uri)) if DRAFT_7_URIS.contains(&uri.as_str()) => Draft::Draft7,
        Some(Json::String(uri)) if DRAFT_2020_12_URIS.contains(&uri.as_str()) => Draft::Draft202012,
        Some(Json::String(uri)) => {
            return Err(PluginError::InvalidConfig(format!(
                "dynamic plugin '{plugin_id}' config schema {} uses unsupported $schema '{uri}'",
                path.display()
            )));
        }
        Some(_) => {
            return Err(PluginError::InvalidConfig(format!(
                "dynamic plugin '{plugin_id}' config schema {} requires $schema to be a string",
                path.display()
            )));
        }
    };
    let has_object_root = schema_has_object_root(&schema, draft).map_err(|error| {
        PluginError::InvalidConfig(format!(
            "dynamic plugin '{plugin_id}' config schema {} cannot resolve the root reference: {error}",
            path.display()
        ))
    })?;
    if !has_object_root {
        return Err(PluginError::InvalidConfig(format!(
            "dynamic plugin '{plugin_id}' config schema {} must have object root type",
            path.display()
        )));
    }
    jsonschema::options()
        .with_draft(draft)
        .with_retriever(InlineSchemaRetriever)
        .build(&schema)
        .map_err(|error| {
            PluginError::InvalidConfig(format!(
                "dynamic plugin '{plugin_id}' config schema {} cannot be compiled: {error}",
                path.display()
            ))
        })
}

fn schema_has_object_root(
    schema: &Json,
    draft: Draft,
) -> std::result::Result<bool, ReferencingError> {
    // Keep accepting existing Draft 7 schemas that declare the object type
    // beside a root `$ref`. The validator still applies the referenced schema.
    if schema.get("type").and_then(Json::as_str) == Some("object") {
        return Ok(true);
    }
    if schema.get("$ref").and_then(Json::as_str).is_none() {
        return Ok(false);
    }

    let resource = draft.create_resource_ref(schema);
    let base_uri = uri::from_str(resource.id().unwrap_or(DEFAULT_SCHEMA_BASE_URI))?;
    let registry = Registry::new()
        .draft(draft)
        .add(base_uri.as_str(), resource)?
        .prepare()?;
    let mut resolver = registry.resolver(base_uri);
    let mut current = schema;
    let mut seen = HashSet::new();
    while let Some(reference) = current.get("$ref").and_then(Json::as_str) {
        let resolved_draft;
        (current, resolver, resolved_draft) = resolver.lookup(reference)?.into_inner();
        if !seen.insert(std::ptr::from_ref(current)) {
            return Ok(false);
        }
        if schema_declares_object_type(current, resolved_draft) {
            return Ok(true);
        }
    }
    Ok(false)
}

fn schema_declares_object_type(schema: &Json, draft: Draft) -> bool {
    // Draft 7 ignores other keywords in a schema that contains `$ref`.
    schema.get("type").and_then(Json::as_str) == Some("object")
        && (draft == Draft::Draft202012 || schema.get("$ref").is_none())
}

fn reject_nonlocal_references(plugin_id: &str, path: &Path, value: &Json) -> Result<()> {
    match value {
        Json::Object(object) => {
            if let Some(reference) = object.get("$ref").and_then(Json::as_str)
                && !reference.starts_with('#')
            {
                return Err(PluginError::InvalidConfig(format!(
                    "dynamic plugin '{plugin_id}' config schema {} has forbidden non-local $ref '{reference}'",
                    path.display()
                )));
            }
            for child in object.values() {
                reject_nonlocal_references(plugin_id, path, child)?;
            }
        }
        Json::Array(values) => {
            for child in values {
                reject_nonlocal_references(plugin_id, path, child)?;
            }
        }
        _ => {}
    }
    Ok(())
}

#[cfg(test)]
#[path = "../../tests/unit/plugin_dynamic_schema_tests.rs"]
mod tests;
