// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Locate disclosed reasoning in the same provider coordinates used to edit it.

use crate::resolve::ProviderSurface;
use nemo_relay_types::Json;
use nemo_relay_types::codec::response::{AnnotatedLlmResponse, ApiSpecificResponse, ReasoningPart};

pub(crate) struct Source<'a> {
    pointer: String,
    text: &'a str,
    summary: bool,
}

fn append_field<'a>(
    found: &mut Vec<Source<'a>>,
    object: &'a Json,
    prefix: &str,
    key: &str,
    summary: bool,
) -> Option<()> {
    if let Some(value) = object.get(key).filter(|v| !v.is_null()) {
        found.push(Source {
            pointer: format!("{prefix}/{key}"),
            text: value.as_str()?,
            summary,
        });
    }
    Some(())
}

fn items<'a>(object: &'a Json, key: &str) -> Option<&'a [Json]> {
    match object.get(key) {
        None | Some(Json::Null) => Some(&[]),
        Some(value) => Some(value.as_array()?.as_slice()),
    }
}

/// Source order also defines display precedence within a reasoning item.
fn responses_fields(item: &Json) -> Option<[(&'static str, &[Json]); 3]> {
    Some([
        ("text", std::slice::from_ref(item)),
        ("content", items(item, "content")?),
        ("summary", items(item, "summary")?),
    ])
}

fn append_responses_sources<'a>(found: &mut Vec<Source<'a>>, response: &'a Json) -> Option<()> {
    for (i, item) in items(response, "output")?.iter().enumerate() {
        if item["type"] != "reasoning" {
            continue;
        }
        for (field, entries) in responses_fields(item)? {
            for (j, entry) in entries.iter().enumerate() {
                let prefix = if field == "text" {
                    format!("/output/{i}")
                } else {
                    format!("/output/{i}/{field}/{j}")
                };
                append_field(found, entry, &prefix, "text", field == "summary")?;
            }
        }
    }
    Some(())
}

fn append_oci_sources<'a>(found: &mut Vec<Source<'a>>, response: &'a Json) -> Option<()> {
    let (body, prefix) = match response.get("chatResponse") {
        Some(body) => (body, "/chatResponse"),
        None => (response, ""),
    };
    let format = body
        .get("apiFormat")
        .and_then(Json::as_str)
        .unwrap_or("GENERIC");
    let (message, path) = match format.to_ascii_uppercase().as_str() {
        "GENERIC" => {
            let Some(choice) = items(body, "choices")?.first() else {
                return Some(());
            };
            (&choice["message"], format!("{prefix}/choices/0/message"))
        }
        "COHEREV2" => (&body["message"], format!("{prefix}/message")),
        "COHERE" => return Some(()),
        _ => return None,
    };
    append_field(found, message, &path, "reasoningContent", false)?;
    if !message.get("content").is_some_and(Json::is_string) {
        for (i, part) in items(message, "content")?.iter().enumerate() {
            if part["type"] == "THINKING" {
                append_field(
                    found,
                    part,
                    &format!("{path}/content/{i}"),
                    "thinking",
                    false,
                )?;
            }
        }
    }
    Some(())
}

/// An unsupported shape cannot establish coverage for a normalized reasoning target.
pub(crate) fn sources(surface: ProviderSurface, response: &Json) -> Option<Vec<Source<'_>>> {
    response.as_object()?;
    let mut found = Vec::new();
    match surface {
        ProviderSurface::OpenAIChat => {
            if let Some(message) = response.pointer("/choices/0/message") {
                for key in ["reasoning_content", "reasoning"] {
                    append_field(&mut found, message, "/choices/0/message", key, false)?;
                }
            }
        }
        ProviderSurface::AnthropicMessages => {
            for (i, block) in items(response, "content")?.iter().enumerate() {
                if block["type"] == "thinking" {
                    append_field(
                        &mut found,
                        block,
                        &format!("/content/{i}"),
                        "thinking",
                        false,
                    )?;
                }
            }
        }
        ProviderSurface::OpenAIResponses => append_responses_sources(&mut found, response)?,
        ProviderSurface::GeminiGenerateContent => {
            if let Some(candidate) = items(response, "candidates")?.first() {
                for (j, part) in items(&candidate["content"], "parts")?.iter().enumerate() {
                    if part["thought"] == true {
                        append_field(
                            &mut found,
                            part,
                            &format!("/candidates/0/content/parts/{j}"),
                            "text",
                            false,
                        )?;
                    }
                }
            }
        }
        ProviderSurface::OCIGenAI => append_oci_sources(&mut found, response)?,
    }
    // ATIF also recognizes a legacy top-level string. A Responses reasoning
    // configuration object at the same key contains settings, not output text.
    if response.get("reasoning").is_some_and(Json::is_string) {
        append_field(&mut found, response, "", "reasoning", false)?;
    }
    Some(found)
}

/// A provider extension with this name remains available in the original body.
/// Do not let a flattened extension overwrite the typed annotation on serialization.
pub(crate) fn response_extras(
    mut extra: serde_json::Map<String, Json>,
) -> serde_json::Map<String, Json> {
    extra.remove("reasoning_parts");
    extra
}

pub(crate) fn parts(surface: ProviderSurface, response: &Json) -> Vec<ReasoningPart> {
    sources(surface, response)
        .unwrap_or_default()
        .into_iter()
        .map(|source| {
            if source.summary {
                ReasoningPart::Summary(source.text.to_owned())
            } else {
                ReasoningPart::Text(source.text.to_owned())
            }
        })
        .collect()
}

/// Select nonempty reasoning for display in provider order. The legacy
/// top-level field is only used when no provider parts supply text.
pub fn provider_reasoning_texts<'a>(
    response: &'a AnnotatedLlmResponse,
    raw: &'a Json,
) -> Vec<&'a str> {
    let (parts, fallback) = split_legacy_reasoning(response, raw);
    let mut texts = match &response.api_specific {
        Some(ApiSpecificResponse::OpenAIResponses {
            output_items: Some(output),
            ..
        }) => responses_reasoning_texts(output, parts),
        _ => None,
    }
    // Without reliable item boundaries, preserve every normalized part.
    .unwrap_or_else(|| parts.iter().filter_map(nonempty_reasoning).collect());
    if texts.is_empty()
        && let Some(text) = fallback.filter(|text| !text.is_empty())
    {
        texts.push(text);
    }
    texts
}

fn nonempty_reasoning(part: &ReasoningPart) -> Option<&str> {
    let (ReasoningPart::Text(text) | ReasoningPart::Summary(text)) = part;
    (!text.is_empty()).then_some(text)
}

/// Provider fields supply only the grouping. The normalized text may have been edited.
fn responses_reasoning_texts<'a>(
    output: &[Json],
    parts: &'a [ReasoningPart],
) -> Option<Vec<&'a str>> {
    let mut parts = parts.iter();
    let mut texts = Vec::new();
    for item in output.iter().filter(|item| item["type"] == "reasoning") {
        let start = texts.len();
        for (field, entries) in responses_fields(item)? {
            // Consume every source to keep later items aligned, but emit only
            // the first nonempty representation of this item.
            let selected = texts.len() == start;
            for entry in entries {
                if entry["text"].is_null() {
                    continue;
                }
                let part = parts.next()?;
                if matches!(part, ReasoningPart::Summary(_)) != (field == "summary") {
                    return None;
                }
                if selected && let Some(text) = nonempty_reasoning(part) {
                    texts.push(text);
                }
            }
        }
    }
    parts.next().is_none().then_some(texts)
}

/// Identify the codec-appended fallback by position and kind. Its normalized
/// value may have been edited or cleared since decoding.
fn split_legacy_reasoning<'a>(
    response: &'a AnnotatedLlmResponse,
    raw: &'a Json,
) -> (&'a [ReasoningPart], Option<&'a str>) {
    let parts = response.reasoning_parts.as_slice();
    let fallback = raw["reasoning"].as_str();
    let [provider @ .., ReasoningPart::Text(last)] = parts else {
        return (parts, fallback);
    };
    if fallback.is_none() {
        return (parts, None);
    }
    let surface = match &response.api_specific {
        Some(ApiSpecificResponse::OpenAIChat { .. }) => ProviderSurface::OpenAIChat,
        Some(ApiSpecificResponse::OpenAIResponses { .. }) => ProviderSurface::OpenAIResponses,
        Some(ApiSpecificResponse::AnthropicMessages { .. }) => ProviderSurface::AnthropicMessages,
        Some(ApiSpecificResponse::OCIGenAI { .. }) => ProviderSurface::OCIGenAI,
        Some(ApiSpecificResponse::GeminiGenerateContent { .. }) => {
            ProviderSurface::GeminiGenerateContent
        }
        // A blocked Gemini prompt can have only promptFeedback and no candidate metadata.
        None if ProviderSurface::GeminiGenerateContent.matches_response(raw) => {
            ProviderSurface::GeminiGenerateContent
        }
        _ => return (parts, fallback),
    };
    if let Some(fields) = sources(surface, raw)
        && fields.len() == parts.len()
        && fields
            .last()
            .is_some_and(|field| field.pointer == "/reasoning")
        && fields
            .iter()
            .zip(parts)
            .all(|(field, part)| field.summary == matches!(part, ReasoningPart::Summary(_)))
    {
        (provider, Some(last))
    } else {
        (parts, fallback)
    }
}

/// Map selected normalized parts to the original provider fields. A removal
/// deletes the text field, leaving neighboring blocks and signatures in place.
pub(crate) fn edit(
    surface: ProviderSurface,
    original: &Json,
    mut payload: Json,
    selected: Option<&Json>,
) -> Option<Json> {
    let before = sources(surface, original)?;
    let after = sources(surface, &payload)?;
    if before.len() != after.len()
        || before
            .iter()
            .zip(after)
            .any(|(a, b)| a.pointer != b.pointer)
    {
        return None;
    }
    let parts = selected.filter(|v| !v.is_null()).map(Json::as_array);
    let parts = match parts {
        Some(Some(parts)) if parts.len() == before.len() => Some(parts),
        None => None,
        _ => return None,
    };
    for (i, source) in before.into_iter().enumerate() {
        let (parent, field) = source.pointer.rsplit_once('/')?;
        let object = payload.pointer_mut(parent)?.as_object_mut()?;
        let part = parts
            .and_then(|parts| parts.get(i))
            .filter(|part| !part.is_null());
        if let Some(part) = part {
            if part.get("type")?.as_str()? != if source.summary { "summary" } else { "text" } {
                return None;
            }
            if let Some(text) = part.get("text") {
                let replacement = text.as_str()?;
                if replacement != source.text {
                    let current = object.get(field)?.as_str()?;
                    if current != source.text && current != replacement {
                        return None;
                    }
                    object.insert(field.into(), text.clone());
                }
                continue;
            }
        }
        object.remove(field);
    }
    Some(payload)
}
