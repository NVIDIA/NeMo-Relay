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

fn append_responses_sources<'a>(found: &mut Vec<Source<'a>>, response: &'a Json) -> Option<()> {
    for (i, item) in items(response, "output")?.iter().enumerate() {
        if item["type"] == "reasoning" {
            append_field(found, item, &format!("/output/{i}"), "text", false)?;
            for (key, summary) in [("content", false), ("summary", true)] {
                for (j, part) in items(item, key)?.iter().enumerate() {
                    append_field(
                        found,
                        part,
                        &format!("/output/{i}/{key}/{j}"),
                        "text",
                        summary,
                    )?;
                }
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

/// Return disclosed provider parts without the legacy top-level fallback.
/// Only exclude the final part if the entire annotation matches the codec's
/// ordered sources. Custom codecs may legitimately repeat the fallback text.
pub fn provider_reasoning_parts<'a>(
    response: &'a AnnotatedLlmResponse,
    raw: &Json,
) -> &'a [ReasoningPart] {
    let parts = response.reasoning_parts.as_slice();
    if !raw["reasoning"].is_string() || parts.is_empty() {
        return parts;
    }
    let surface = match &response.api_specific {
        Some(ApiSpecificResponse::OpenAIChat { .. }) => ProviderSurface::OpenAIChat,
        Some(ApiSpecificResponse::OpenAIResponses { .. }) => ProviderSurface::OpenAIResponses,
        Some(ApiSpecificResponse::AnthropicMessages { .. }) => ProviderSurface::AnthropicMessages,
        Some(ApiSpecificResponse::OCIGenAI { .. }) => ProviderSurface::OCIGenAI,
        // Gemini omits the API-specific annotation when there is no candidate metadata.
        Some(ApiSpecificResponse::GeminiGenerateContent { .. }) => {
            ProviderSurface::GeminiGenerateContent
        }
        None if raw["candidates"].is_array() => ProviderSurface::GeminiGenerateContent,
        _ => return parts,
    };
    if let Some(fields) = sources(surface, raw)
        && fields.len() == parts.len()
        && fields
            .last()
            .is_some_and(|field| field.pointer == "/reasoning")
        && fields.iter().zip(parts).all(|(field, part)| match part {
            ReasoningPart::Text(text) => !field.summary && field.text == text,
            ReasoningPart::Summary(text) => field.summary && field.text == text,
        })
    {
        return &parts[..parts.len() - 1];
    }
    parts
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
