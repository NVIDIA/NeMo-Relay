// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Provider request, response, and streaming codec implementations.
//! Shared traits and normalized models live in `nemo-relay-types`.

pub mod anthropic;
pub mod gemini_generate_content;
pub mod oci_genai;
pub mod openai_chat;
pub mod openai_responses;
mod reasoning;
mod redaction;
pub use reasoning::provider_reasoning_texts;
pub use redaction::edit_normalized_request;
pub mod resolve;
mod response;
mod stream_output;
pub use stream_output::chunk_has_output;
pub mod streaming;
mod telemetry;
use nemo_relay_types::Json;
use nemo_relay_types::api::llm::LlmRequest;
use nemo_relay_types::codec::{request, traits};

use nemo_relay_types::error::{FlowError, Result};

fn request_object(request: &LlmRequest) -> Result<&serde_json::Map<String, Json>> {
    request
        .content
        .as_object()
        .ok_or_else(|| FlowError::InvalidArgument("request content is not an object".into()))
}

fn original_object(original: &mut LlmRequest) -> Result<&mut serde_json::Map<String, Json>> {
    original
        .content
        .as_object_mut()
        .ok_or_else(|| FlowError::InvalidArgument("original content is not an object".into()))
}

fn optional_bool(
    obj: &serde_json::Map<String, Json>,
    key: &str,
    surface: &str,
) -> Result<Option<bool>> {
    match obj.get(key) {
        Some(Json::Null) | None => Ok(None),
        Some(Json::Bool(value)) => Ok(Some(*value)),
        Some(_) => Err(FlowError::InvalidArgument(format!(
            "{surface} {key} must be a boolean or null"
        ))),
    }
}

fn optional_u64(
    obj: &serde_json::Map<String, Json>,
    key: &str,
    surface: &str,
) -> Result<Option<u64>> {
    match obj.get(key) {
        Some(Json::Null) | None => Ok(None),
        Some(value) if value.as_u64().is_some() => Ok(value.as_u64()),
        Some(_) => Err(FlowError::InvalidArgument(format!(
            "{surface} {key} must be a non-negative integer or null"
        ))),
    }
}

fn optional_i64(
    obj: &serde_json::Map<String, Json>,
    key: &str,
    surface: &str,
) -> Result<Option<i64>> {
    match obj.get(key) {
        Some(Json::Null) | None => Ok(None),
        Some(value) if value.as_i64().is_some() => Ok(value.as_i64()),
        Some(_) => Err(FlowError::InvalidArgument(format!(
            "{surface} {key} must be an integer or null"
        ))),
    }
}

fn optional_f64(
    obj: &serde_json::Map<String, Json>,
    key: &str,
    surface: &str,
) -> Result<Option<f64>> {
    match obj.get(key) {
        Some(Json::Null) | None => Ok(None),
        Some(value) if value.as_f64().is_some() => Ok(value.as_f64()),
        Some(_) => Err(FlowError::InvalidArgument(format!(
            "{surface} {key} must be a number or null"
        ))),
    }
}

fn optional_string(
    obj: &serde_json::Map<String, Json>,
    key: &str,
    surface: &str,
) -> Result<Option<String>> {
    match obj.get(key) {
        Some(Json::Null) | None => Ok(None),
        Some(Json::String(value)) => Ok(Some(value.clone())),
        Some(_) => Err(FlowError::InvalidArgument(format!(
            "{surface} {key} must be a string or null"
        ))),
    }
}

fn optional_object(
    obj: &serde_json::Map<String, Json>,
    key: &str,
    surface: &str,
) -> Result<Option<Json>> {
    match obj.get(key) {
        Some(Json::Null) | None => Ok(None),
        Some(value @ Json::Object(_)) => Ok(Some(value.clone())),
        Some(_) => Err(FlowError::InvalidArgument(format!(
            "{surface} {key} must be an object or null"
        ))),
    }
}

fn optional_array(
    obj: &serde_json::Map<String, Json>,
    key: &str,
    surface: &str,
) -> Result<Option<Json>> {
    match obj.get(key) {
        Some(Json::Null) | None => Ok(None),
        Some(value @ Json::Array(_)) => Ok(Some(value.clone())),
        Some(_) => Err(FlowError::InvalidArgument(format!(
            "{surface} {key} must be an array or null"
        ))),
    }
}

fn encode_changed_items<T, F>(
    edited: &[T],
    baseline: &[T],
    original: Option<&[Json]>,
    encode: F,
) -> Result<Vec<Json>>
where
    T: PartialEq + serde::Serialize,
    F: FnMut(&T) -> Result<Json>,
{
    encode_changed_items_with_patch(
        edited,
        baseline,
        original,
        encode,
        |original, _, _, baseline_value, edited_value| {
            patch_changed_json(original, baseline_value, edited_value)
        },
    )
}

fn encode_changed_items_with_patch<T, F, P>(
    edited: &[T],
    baseline: &[T],
    original: Option<&[Json]>,
    mut encode: F,
    mut patch: P,
) -> Result<Vec<Json>>
where
    T: PartialEq + serde::Serialize,
    F: FnMut(&T) -> Result<Json>,
    P: FnMut(&Json, &T, &T, &Json, &Json) -> Result<Json>,
{
    let alignment = if original.is_some() {
        align_changed_items(edited, baseline)?
    } else {
        vec![None; edited.len()]
    };
    edited
        .iter()
        .enumerate()
        .map(|(index, item)| {
            if let Some(baseline_index) = alignment[index] {
                let baseline_item = &baseline[baseline_index];
                if let Some(original_item) = original.and_then(|items| items.get(baseline_index)) {
                    if baseline_item == item {
                        return Ok(original_item.clone());
                    }
                    let baseline_value = encode(baseline_item)?;
                    let edited_value = encode(item)?;
                    return patch(
                        original_item,
                        baseline_item,
                        item,
                        &baseline_value,
                        &edited_value,
                    );
                }
            }
            encode(item)
        })
        .collect()
}

fn align_changed_items<T: PartialEq + serde::Serialize>(
    edited: &[T],
    baseline: &[T],
) -> Result<Vec<Option<usize>>> {
    let mut alignment = vec![None; edited.len()];
    let mut used = vec![false; baseline.len()];

    for index in 0..edited.len().min(baseline.len()) {
        if edited[index] == baseline[index] {
            alignment[index] = Some(index);
            used[index] = true;
        }
    }

    let mut structurally_changed = edited.len() != baseline.len();
    for (edited_index, item) in edited.iter().enumerate() {
        if alignment[edited_index].is_some() {
            continue;
        }
        if let Some(baseline_index) = baseline
            .iter()
            .enumerate()
            .position(|(baseline_index, candidate)| !used[baseline_index] && candidate == item)
        {
            alignment[edited_index] = Some(baseline_index);
            used[baseline_index] = true;
            structurally_changed |= baseline_index != edited_index;
        }
    }

    // Only provider-defined call identities establish correspondence. Arbitrary
    // JSON objects are matched by equality, never by a guessed `id` field.
    let identities = |items: &[T]| -> Result<Vec<Option<(String, String)>>> {
        items
            .iter()
            .map(|item| {
                let value = serde_json::to_value(item)
                    .map_err(|error| FlowError::Internal(error.to_string()))?;
                Ok(tool_item_identity(&value))
            })
            .collect()
    };
    let edited_ids = identities(edited)?;
    let baseline_ids = identities(baseline)?;
    for (index, identity) in edited_ids.iter().enumerate() {
        let Some(identity) = identity else { continue };
        if alignment[index].is_some()
            || edited_ids
                .iter()
                .filter(|id| id.as_ref() == Some(identity))
                .count()
                != 1
            || baseline_ids
                .iter()
                .filter(|id| id.as_ref() == Some(identity))
                .count()
                != 1
        {
            continue;
        }
        if let Some(base_index) = baseline_ids
            .iter()
            .position(|id| id.as_ref() == Some(identity))
            && !used[base_index]
        {
            alignment[index] = Some(base_index);
            used[base_index] = true;
            structurally_changed |= index != base_index;
        }
    }

    // Preserve the existing single in-place edit behavior. Multiple unmatched
    // entries are replacements and must not inherit unrelated provider fields.
    let unmatched = alignment
        .iter()
        .enumerate()
        .filter_map(|(index, item)| item.is_none().then_some(index))
        .collect::<Vec<_>>();
    if !structurally_changed && unmatched.len() == 1 {
        let index = unmatched[0];
        if !used[index] && edited_ids[index].is_none() && baseline_ids[index].is_none() {
            alignment[index] = Some(index);
        }
    }

    Ok(alignment)
}

// These discriminators belong to normalized messages/content parts and their
// provider encodings. Call and result namespaces remain separate.
fn tool_item_identity(value: &Json) -> Option<(String, String)> {
    if value
        .get("role")
        .or_else(|| value.get("type"))
        .and_then(Json::as_str)
        == Some("provider_native")
    {
        return value.get("value").and_then(tool_item_identity);
    }
    let kind = value.get("role").or_else(|| value.get("type"))?.as_str()?;
    let (namespace, key) = match kind {
        "tool" => ("result", "tool_call_id"),
        "tool_result" => (
            "result",
            if value.get("tool_use_id").is_some() {
                "tool_use_id"
            } else {
                "call_id"
            },
        ),
        "function_call_output" => ("result", "call_id"),
        "tool_call" | "function_call" => ("call", "call_id"),
        "tool_use" | "function" | "FUNCTION" => ("call", "id"),
        _ => return None,
    };
    let id = value.get(key)?.as_str()?;
    (!id.is_empty()).then(|| (namespace.to_string(), id.to_string()))
}

fn patch_changed_array(original: &[Json], baseline: &[Json], edited: &[Json]) -> Result<Vec<Json>> {
    let alignment = align_changed_items(edited, baseline)?;
    edited
        .iter()
        .enumerate()
        .map(|(edited_index, edited_value)| {
            if let Some(baseline_index) = alignment[edited_index]
                && let (Some(original_value), Some(baseline_value)) =
                    (original.get(baseline_index), baseline.get(baseline_index))
            {
                return patch_changed_json(original_value, baseline_value, edited_value);
            }
            Ok(edited_value.clone())
        })
        .collect()
}

fn patch_changed_json(original: &Json, baseline: &Json, edited: &Json) -> Result<Json> {
    if baseline == edited {
        return Ok(original.clone());
    }

    match (original, baseline, edited) {
        (Json::Object(original), Json::Object(baseline), Json::Object(edited)) => {
            if ["type", "role"]
                .into_iter()
                .any(|key| baseline.get(key) != edited.get(key))
            {
                return Ok(Json::Object(edited.clone()));
            }
            let mut patched = original.clone();
            for key in baseline.keys().filter(|key| !edited.contains_key(*key)) {
                patched.remove(key);
            }
            for (key, edited_value) in edited {
                if baseline.get(key) == Some(edited_value) {
                    continue;
                }
                let value = match (original.get(key), baseline.get(key)) {
                    (Some(original_value), Some(baseline_value)) => {
                        patch_changed_json(original_value, baseline_value, edited_value)?
                    }
                    _ => edited_value.clone(),
                };
                patched.insert(key.clone(), value);
            }
            Ok(Json::Object(patched))
        }
        (Json::Array(original), Json::Array(baseline), Json::Array(edited)) => Ok(Json::Array(
            patch_changed_array(original, baseline, edited)?,
        )),
        _ => Ok(edited.clone()),
    }
}

#[cfg(test)]
#[path = "../tests/unit/parity_tests.rs"]
mod parity_tests;
