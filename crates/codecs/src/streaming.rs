// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Server-sent event framing for provider streams.

use nemo_relay_types::{
    Json,
    error::{FlowError, Result},
};
use std::borrow::Cow;

/// Incremental decoder for `text/event-stream` byte streams that yields one JSON object per
/// complete `data:` payload.
///
/// SSE frames are separated by blank lines (`\n\n`); each frame may contain `event:` and `data:`
/// lines. Anthropic Messages, OpenAI Responses, and OpenAI Chat Completions all emit one JSON
/// object per `data:` line, so the decoder buffers received bytes, splits on frame boundaries,
/// parses the JSON payload, and tags it with the frame's event name when present.
///
/// The decoder is byte-stream-friendly: it accumulates partial frames across chunks and emits
/// completed frames only when their terminating blank line arrives. Bytes after the last
/// terminator are retained for the next call.
#[derive(Default)]
pub struct SseEventDecoder {
    buffer: Vec<u8>,
    // Start the next delimiter search near the only position where a newly
    // appended chunk can complete an unfinished `\n\n` terminator. Completed
    // frames are compacted once after each push instead of shifting the buffer
    // for every frame.
    scan_from: usize,
}

/// One decoded SSE frame, paired with the parsed `data:` payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseEvent {
    /// Value of the `event:` line if present.
    pub event: Option<String>,
    /// Parsed JSON payload from the `data:` line(s).
    pub data: Json,
}

impl SseEventDecoder {
    /// Creates a new decoder with an empty buffer.
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends `bytes` to the internal buffer and returns every now-complete SSE event.
    ///
    /// Bytes are interpreted as UTF-8 with replacement characters for invalid sequences; provider
    /// SSE streams are well-formed UTF-8 in practice. Decoding happens only after a complete
    /// frame is buffered, preserving valid characters split across incoming chunks.
    ///
    /// Returns `Ok(events)` containing zero or more events whose `data:` payloads parsed
    /// successfully. Frames whose `data:` line is non-empty but does not parse as JSON are
    /// surfaced as [`FlowError::Internal`] so the caller can decide whether to abort the stream
    /// or skip the frame; frames with no `data:` line at all (e.g. SSE heartbeats) are silently
    /// dropped.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> Result<Vec<SseEvent>> {
        self.push_bytes_results(bytes).into_iter().collect()
    }

    /// Appends `bytes` and returns each completed frame's result in wire order.
    ///
    /// Unlike [`Self::push_bytes`], this preserves successful events that precede a malformed
    /// frame in the same byte batch. Decoding stops after the first error so callers can emit the
    /// preceding events, surface the error, and terminate the stream.
    pub fn push_bytes_results(&mut self, bytes: &[u8]) -> Vec<Result<SseEvent>> {
        // Normalize CRLF to LF on append so the framing search only needs to find `\n\n`. Some
        // providers emit mixed line endings on the wire; normalizing once here keeps the inner
        // loop cheap. If CRLF is split across chunks, retain the trailing CR until the next append
        // and remove it only when the next byte completes the sequence.
        let append_from = self.buffer.len();
        if bytes.contains(&b'\r') || self.buffer.last() == Some(&b'\r') {
            for &byte in bytes {
                if byte == b'\n' && self.buffer.last() == Some(&b'\r') {
                    self.buffer.pop();
                }
                self.buffer.push(byte);
            }
            // Normalization can complete a terminator immediately before the append.
            self.scan_from = self.scan_from.min(append_from.saturating_sub(2));
        } else {
            self.buffer.extend_from_slice(bytes);
        }
        let mut results = Vec::new();
        let mut consumed = 0;
        let mut search_from = self.scan_from.min(self.buffer.len());
        while let Some(relative_cut) = self.buffer[search_from..]
            .windows(2)
            .position(|pair| pair == b"\n\n")
        {
            let cut = search_from + relative_cut;
            // `consumed` marks the start of the unparsed frame. Borrowing the
            // frame avoids allocating a string for every SSE event.
            let frame = String::from_utf8_lossy(&self.buffer[consumed..cut]);
            consumed = cut + 2;
            match parse_sse_frame(&frame) {
                Ok(Some(event)) => results.push(Ok(event)),
                Ok(None) => {}
                Err(error) => {
                    results.push(Err(error));
                    break;
                }
            }
            search_from = consumed;
        }
        if consumed > 0 {
            self.buffer.drain(..consumed);
            self.scan_from = 0;
        }
        if results.last().is_none_or(Result::is_ok) {
            // The next terminator can only start at the prior final byte; do
            // not rescan an incomplete frame from its beginning on every chunk.
            self.scan_from = self.buffer.len() - usize::from(self.buffer.ends_with(b"\n"));
        }
        results
    }

    /// Drains any remaining buffered frame at end of stream.
    ///
    /// Most well-formed SSE streams end with a terminating blank line, in which case this returns
    /// `Ok(None)`. Stops with no terminator are surfaced as a final partial frame so observability
    /// captures the last bytes the upstream sent before disconnect.
    pub fn finish(mut self) -> Result<Option<SseEvent>> {
        let bytes = std::mem::take(&mut self.buffer);
        let trailing = String::from_utf8_lossy(&bytes);
        if trailing.trim().is_empty() {
            Ok(None)
        } else {
            parse_sse_frame(&trailing)
        }
    }
}

// Parses a single SSE frame. Returns `None` for frames without a `data:` line, `Some(event)` for
// frames whose `data:` JSON parsed successfully.
fn parse_sse_frame(frame: &str) -> Result<Option<SseEvent>> {
    let mut event_name: Option<String> = None;
    // Provider frames usually have one data line; borrow it until a second line needs joining.
    let mut payload: Option<Cow<'_, str>> = None;
    for line in frame.split('\n') {
        if let Some(rest) = line.strip_prefix("event:") {
            event_name = Some(rest.trim().to_string());
        } else if let Some(rest) = line.strip_prefix("data:") {
            // SSE allows a single space after the colon by convention; strip it lazily.
            let data = rest.strip_prefix(' ').unwrap_or(rest);
            match &mut payload {
                None => payload = Some(Cow::Borrowed(data)),
                Some(Cow::Borrowed(first)) => {
                    // The complete frame bounds the joined payload, including later data lines.
                    let mut joined = String::with_capacity(frame.len());
                    joined.push_str(first);
                    joined.push('\n');
                    joined.push_str(data);
                    payload = Some(Cow::Owned(joined));
                }
                Some(Cow::Owned(joined)) => {
                    joined.push('\n');
                    joined.push_str(data);
                }
            }
        }
        // Other lines (`id:`, `retry:`, comments starting with `:`) are ignored.
    }
    let Some(payload) = payload else {
        return Ok(None);
    };
    let trimmed = payload.trim();
    // OpenAI Chat Completions emits a `data: [DONE]` terminator as a wire-level end-of-stream
    // sentinel. It's not a JSON payload — drop it like a heartbeat. Other providers (Anthropic,
    // OpenAI Responses) have proper terminal events instead, so this only fires for OpenAI Chat.
    if trimmed == "[DONE]" {
        return Ok(None);
    }
    let data: Json = serde_json::from_str(trimmed).map_err(|error| {
        FlowError::Internal(format!(
            "streaming codec failed to parse SSE data payload: {error}: {payload}"
        ))
    })?;
    Ok(Some(SseEvent {
        event: event_name,
        data,
    }))
}

/// Incremental decoder for a streamed JSON array of objects, such as Gemini's default
/// `streamGenerateContent` response (`[{...}, {...}]`), yielding one JSON object per element.
///
/// Like [`SseEventDecoder`], it accumulates partial input across chunks, examines each byte once,
/// and emits an element only when its closing brace arrives. It tracks the nesting depth and the
/// string state of the element being read, so brackets, braces, and commas inside strings do not
/// end it. Outside elements, only whitespace, the opening `[`, the separating `,`, and the closing
/// `]` are accepted. The buffer holds only the element being read, up to a maximum size, so an
/// upstream that never closes an element cannot make it grow without bound.
pub struct JsonArrayEventDecoder {
    element: Vec<u8>,
    max_element_bytes: usize,
    state: JsonArrayState,
    depth: usize,
    in_string: bool,
    escaped: bool,
    failed: bool,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum JsonArrayState {
    #[default]
    BeforeArray,
    AfterOpen,
    AfterComma,
    InElement,
    AfterElement,
    Closed,
}

/// The largest JSON array element a [`JsonArrayEventDecoder`] buffers by default: 64 MiB. Gemini
/// stream chunks are usually small, but one can carry inline media as base64.
pub const DEFAULT_MAX_JSON_ARRAY_ELEMENT_BYTES: usize = 64 * 1024 * 1024;

impl Default for JsonArrayEventDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl JsonArrayEventDecoder {
    /// Creates a new decoder that expects the opening `[` of the array and limits each element
    /// to [`DEFAULT_MAX_JSON_ARRAY_ELEMENT_BYTES`].
    pub fn new() -> Self {
        Self::with_max_element_bytes(DEFAULT_MAX_JSON_ARRAY_ELEMENT_BYTES)
    }

    /// Creates a new decoder that rejects any element larger than `max_element_bytes`.
    pub fn with_max_element_bytes(max_element_bytes: usize) -> Self {
        Self {
            element: Vec::new(),
            max_element_bytes,
            state: JsonArrayState::default(),
            depth: 0,
            in_string: false,
            escaped: false,
            failed: false,
        }
    }

    /// Appends `bytes` and returns each completed element's result in wire order.
    ///
    /// Successful elements that precede a malformed one in the same batch are preserved.
    /// Decoding stops after the first error, and later input is ignored, so callers can emit the
    /// preceding elements, surface the error, and terminate the stream.
    pub fn push_bytes_results(&mut self, bytes: &[u8]) -> Vec<Result<Json>> {
        let mut results = Vec::new();
        if self.failed {
            return results;
        }
        for &byte in bytes {
            if let Err(error) = self.push_byte(byte, &mut results) {
                self.failed = true;
                results.push(Err(error));
                break;
            }
        }
        results
    }

    /// Checks that the array was closed at end of stream.
    ///
    /// A stream that ends before its closing `]`, including one that ends inside an element, is
    /// reported as an error so a truncated response is not mistaken for a complete one.
    pub fn finish(self) -> Result<()> {
        if self.failed || self.state == JsonArrayState::Closed {
            Ok(())
        } else {
            Err(json_array_error(
                "the stream ended before the JSON array was closed",
            ))
        }
    }

    fn push_byte(&mut self, byte: u8, results: &mut Vec<Result<Json>>) -> Result<()> {
        if self.state == JsonArrayState::InElement {
            if self.element.len() >= self.max_element_bytes {
                return Err(json_array_error("an element exceeds the maximum size"));
            }
            self.element.push(byte);
            if self.in_string {
                if self.escaped {
                    self.escaped = false;
                } else if byte == b'\\' {
                    self.escaped = true;
                } else if byte == b'"' {
                    self.in_string = false;
                }
                return Ok(());
            }
            match byte {
                b'"' => self.in_string = true,
                b'{' | b'[' => self.depth += 1,
                b'}' | b']' => {
                    self.depth -= 1;
                    if self.depth == 0 {
                        let element = std::mem::take(&mut self.element);
                        let value = serde_json::from_slice::<Json>(&element)
                            .map_err(|_| json_array_error("an element is not valid JSON"))?;
                        results.push(Ok(value));
                        self.state = JsonArrayState::AfterElement;
                    }
                }
                _ => {}
            }
            return Ok(());
        }
        if matches!(byte, b' ' | b'\t' | b'\r' | b'\n') {
            return Ok(());
        }
        self.state = match (self.state, byte) {
            (JsonArrayState::BeforeArray, b'[') => JsonArrayState::AfterOpen,
            (JsonArrayState::AfterOpen, b']') | (JsonArrayState::AfterElement, b']') => {
                JsonArrayState::Closed
            }
            (JsonArrayState::AfterElement, b',') => JsonArrayState::AfterComma,
            (JsonArrayState::AfterOpen, b'{') | (JsonArrayState::AfterComma, b'{') => {
                if self.max_element_bytes == 0 {
                    return Err(json_array_error("an element exceeds the maximum size"));
                }
                self.element.push(byte);
                self.depth = 1;
                JsonArrayState::InElement
            }
            _ => return Err(json_array_error("unexpected byte outside an array element")),
        };
        Ok(())
    }
}

fn json_array_error(reason: &str) -> FlowError {
    FlowError::Internal(format!(
        "streaming codec failed to parse JSON array stream: {reason}"
    ))
}

#[cfg(test)]
#[path = "../tests/unit/streaming_tests.rs"]
mod tests;
