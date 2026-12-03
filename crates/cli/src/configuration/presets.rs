// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Configuration-defined defaults, resolved before explicit file layers are applied.

use super::{
    CliError,
    inspection::{Origin, Origins, merge_with_origins},
};
use std::collections::BTreeMap;

#[derive(Default)]
struct Scope {
    selected: Option<String>,
    definitions: toml::Table,
    definition_origins: BTreeMap<String, Origin>,
    selection_origin: Option<Origin>,
}

/// Source tables that can supply the runtime's root `[upstream]`, including inactive presets.
/// Keep source paths intact for editor redaction and diagnostics. Ordinary child tables retain
/// their hierarchy; only `presets.<name>` expands at its containing table's path.
pub(crate) fn upstream_table_paths(document: &dyn toml_edit::TableLike) -> Vec<Vec<String>> {
    fn collect(
        table: &dyn toml_edit::TableLike,
        upstream: bool,
        path: &mut Vec<String>,
        paths: &mut Vec<Vec<String>>,
    ) {
        if upstream {
            paths.push(path.clone());
        } else if let Some(child) = table
            .get("upstream")
            .and_then(toml_edit::Item::as_table_like)
        {
            path.push("upstream".into());
            collect(child, true, path, paths);
            path.pop();
        }
        if let Some(presets) = table
            .get("presets")
            .and_then(toml_edit::Item::as_table_like)
        {
            path.push("presets".into());
            for (name, definition) in presets.iter() {
                if let Some(definition) = definition.as_table_like() {
                    path.push(name.into());
                    collect(definition, upstream, path, paths);
                    path.pop();
                }
            }
            path.pop();
        }
    }
    let mut paths = Vec::new();
    collect(document, false, &mut Vec::new(), &mut paths);
    paths
}

/// Collect metadata across file layers, expand selected defaults, then replay explicit layers.
/// Named definitions replace whole definitions; explicit settings retain the normal merge rules.
#[cfg(test)]
pub(super) fn resolve(layers: Vec<toml::Value>) -> Result<toml::Value, CliError> {
    resolve_layers(
        layers
            .into_iter()
            .map(|value| (value, Origin::Default))
            .collect(),
        true,
    )
    .map(|(value, _)| value)
}

pub(super) fn resolve_with_origins(
    layers: Vec<(toml::Value, Origin)>,
) -> Result<(toml::Value, Origins), CliError> {
    resolve_layers(layers, true)
}

/// Remove preset metadata without applying defaults from any selected preset.
pub(super) fn explicit_layer(mut value: toml::Value) -> Result<toml::Value, CliError> {
    collect(
        &mut value,
        &mut Vec::new(),
        &mut BTreeMap::new(),
        &Origin::Default,
    )?;
    Ok(value)
}

/// A doctor/editor layer may select definitions supplied by another file. Validate available
/// definitions here; the shared loader checks missing names against all files at startup.
pub(super) fn validate_layer(value: toml::Value) -> Result<toml::Value, CliError> {
    resolve_layers(vec![(value, Origin::Default)], false).map(|(value, _)| value)
}

fn resolve_layers(
    mut layers: Vec<(toml::Value, Origin)>,
    require_selected: bool,
) -> Result<(toml::Value, Origins), CliError> {
    let mut scopes = BTreeMap::new();
    for (layer, origin) in layers.iter_mut() {
        collect(layer, &mut Vec::new(), &mut scopes, origin)?;
    }
    let mut merged = toml::Value::Table(toml::Table::new());
    let mut origins = Origins::new();
    for (path, scope) in &scopes {
        let Some(name) = &scope.selected else {
            continue;
        };
        // A selector can use a containing scope's definition without moving that definition.
        // The nearest definition wins; take only the subtree matching the selector's path.
        let definition = (0..=path.len()).rev().find_map(|depth| {
            scopes
                .get(&path[..depth])
                .and_then(|scope| scope.definitions.get(name))
                .map(|definition| (depth, definition))
        });
        let Some((depth, definition)) = definition else {
            if !require_selected {
                continue;
            }
            let definitions = if path.is_empty() {
                "[presets.<name>]".to_string()
            } else {
                format!(
                    "[{}presets.<name>] or a containing table such as [presets.<name>.{}]",
                    prefix(path),
                    path.join("."),
                )
            };
            return Err(CliError::Config(format!(
                "unknown preset {name:?} at {}; available presets: {}; define it in {definitions}",
                location(path),
                format_available_presets(&scopes, path),
            )));
        };
        let mut defaults = path[depth..]
            .iter()
            .try_fold(definition, |value, key| value.get(key))
            .filter(|value| value.is_table())
            .cloned()
            .ok_or_else(|| {
                CliError::Config(format!(
                    "preset {name:?} has no matching configuration table at {}",
                    location(path),
                ))
            })?;
        // Inheritance is deliberately unsupported, including indirect self references.
        if contains_metadata(&defaults) {
            return Err(CliError::Config(format!(
                "preset {name:?} at {} cannot contain preset selectors or definitions",
                location(path),
            )));
        }
        for key in path.iter().rev() {
            defaults = toml::Value::Table([(key.clone(), defaults)].into_iter().collect());
        }
        let origin = Origin::Preset {
            name: name.clone(),
            definition: Box::new(scopes[&path[..depth]].definition_origins[name].clone()),
            selection: Box::new(scope.selection_origin.clone().unwrap_or_default()),
        };
        merge_with_origins(&mut merged, &mut origins, defaults, &origin);
    }
    for (layer, origin) in layers {
        merge_with_origins(&mut merged, &mut origins, layer, &origin);
    }
    Ok((merged, origins))
}

fn format_available_presets(scopes: &BTreeMap<Vec<String>, Scope>, path: &[String]) -> String {
    let mut names = BTreeMap::new();
    for depth in 0..=path.len() {
        if let Some(scope) = scopes.get(&path[..depth]) {
            for (name, definition) in &scope.definitions {
                // A nearer definition hides the outer one even when it has no matching table.
                let matches = path[depth..]
                    .iter()
                    .try_fold(definition, |value, key| value.get(key))
                    .is_some_and(toml::Value::is_table);
                names.insert(name, matches);
            }
        }
    }
    let names = names
        .into_iter()
        .filter(|(_, matches)| *matches)
        .map(|(name, _)| format!("{name:?}"))
        .collect::<Vec<_>>();
    if names.is_empty() {
        "none".into()
    } else {
        names.join(", ")
    }
}

fn contains_metadata(value: &toml::Value) -> bool {
    value.as_table().is_some_and(|table| {
        table.contains_key("preset")
            || table.contains_key("presets")
            || table.values().any(contains_metadata)
    })
}

fn prefix(path: &[String]) -> String {
    if path.is_empty() {
        String::new()
    } else {
        format!("{}.", path.join("."))
    }
}

fn location(path: &[String]) -> String {
    if path.is_empty() {
        "the root".into()
    } else {
        format!("[{}]", path.join("."))
    }
}

/// Remove reserved metadata while preserving the original explicit layer boundaries.
/// Return true for containers emptied by metadata removal, so they cannot replace credentials.
fn collect(
    value: &mut toml::Value,
    path: &mut Vec<String>,
    scopes: &mut BTreeMap<Vec<String>, Scope>,
    origin: &Origin,
) -> Result<bool, CliError> {
    let Some(table) = value.as_table_mut() else {
        return Ok(false);
    };
    let had_contents = !table.is_empty();
    if let Some(definitions) = table.remove("presets") {
        let definitions = definitions
            .as_table()
            .ok_or_else(|| CliError::Config(format!("{}presets must be a table", prefix(path))))?;
        for (name, definition) in definitions {
            if !definition.is_table() {
                return Err(CliError::Config(format!(
                    "{}presets.{name} must be a table",
                    prefix(path),
                )));
            }
            scopes
                .entry(path.clone())
                .or_default()
                .definition_origins
                .insert(name.clone(), origin.clone());
            scopes
                .entry(path.clone())
                .or_default()
                .definitions
                .insert(name.clone(), definition.clone());
        }
    }
    if let Some(selected) = table.remove("preset") {
        let name = selected
            .as_str()
            .filter(|name| !name.is_empty())
            .ok_or_else(|| {
                CliError::Config(format!("{}preset must be a non-empty string", prefix(path)))
            })?;
        let scope = scopes.entry(path.clone()).or_default();
        scope.selected = Some(name.into());
        scope.selection_origin = Some(origin.clone());
    }
    let mut empty = Vec::new();
    for (key, child) in table.iter_mut() {
        path.push(key.clone());
        if collect(child, path, scopes, origin)? {
            empty.push(key.clone());
        }
        path.pop();
    }
    for key in empty {
        table.remove(&key);
    }
    Ok(had_contents && table.is_empty())
}

#[cfg(test)]
#[path = "../../tests/coverage/shared/preset_tests.rs"]
mod tests;
