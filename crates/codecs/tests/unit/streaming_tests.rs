// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unit tests for streaming in the NeMo Relay core crate.

use super::*;
use serde_json::json;

#[test]
fn decodes_complete_frames_in_one_push() {
    let mut decoder = SseEventDecoder::new();
    let events = decoder
        .push_bytes(
            b"event: ping\ndata: {\"type\":\"ping\"}\n\nevent: msg\ndata: {\"text\":\"hi\"}\n\n",
        )
        .unwrap();
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].event.as_deref(), Some("ping"));
    assert_eq!(events[0].data, json!({"type": "ping"}));
    assert_eq!(events[1].event.as_deref(), Some("msg"));
    assert_eq!(events[1].data, json!({"text": "hi"}));
}

#[test]
fn joins_multiline_data_while_preserving_sse_field_rules() {
    let mut decoder = SseEventDecoder::new();
    let events = decoder
        .push_bytes(
            b"event: old\nevent: message\ndata:\ndata: {\ndata:  \"text\":\"hello\",\n: keepalive\nid: ignored\ndata:\"count\":2\ndata: }\ndata:\n\n",
        )
        .unwrap();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].event.as_deref(), Some("message"));
    assert_eq!(events[0].data, json!({"text": "hello", "count": 2}));
}

#[test]
fn empty_data_line_is_a_parse_error_rather_than_a_heartbeat() {
    let mut decoder = SseEventDecoder::new();
    assert!(decoder.push_bytes(b"data:\n\n").is_err());
}

#[test]
fn buffers_partial_frames_across_pushes() {
    let mut decoder = SseEventDecoder::new();
    assert!(decoder.push_bytes(b"event: m\ndata: ").unwrap().is_empty());
    assert!(decoder.push_bytes(b"{\"a\":1").unwrap().is_empty());
    let events = decoder.push_bytes(b"}\n\n").unwrap();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].data, json!({"a": 1}));
}

#[test]
fn normalizes_crlf_terminator_split_across_pushes() {
    let mut decoder = SseEventDecoder::new();
    assert!(
        decoder
            .push_bytes_results(b"data: {\"a\":1}\r\n\r")
            .is_empty()
    );

    let results = decoder.push_bytes_results(b"\n");
    assert_eq!(results.len(), 1);
    assert_eq!(
        results.into_iter().next().unwrap().unwrap().data,
        json!({"a": 1})
    );
}

#[test]
fn drops_frames_without_data_lines() {
    let mut decoder = SseEventDecoder::new();
    // A heartbeat-style comment frame plus a real one.
    let events = decoder
        .push_bytes(b": keepalive\n\nevent: real\ndata: {\"v\":2}\n\n")
        .unwrap();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].data, json!({"v": 2}));
}

#[test]
fn surfaces_final_partial_frame_on_finish() {
    let mut decoder = SseEventDecoder::new();
    decoder
        .push_bytes(b"event: tail\ndata: {\"end\":true}")
        .unwrap();
    let trailing = decoder.finish().unwrap().expect("trailing frame present");
    assert_eq!(trailing.data, json!({"end": true}));
}

#[test]
fn drops_openai_chat_done_sentinel() {
    let mut decoder = SseEventDecoder::new();
    let events = decoder
        .push_bytes(
            b"data: {\"id\":\"chatcmpl-1\"}\n\ndata: [DONE]\n\ndata: {\"id\":\"chatcmpl-2\"}\n\n",
        )
        .unwrap();
    // [DONE] is dropped; surrounding JSON events still come through.
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].data, json!({"id": "chatcmpl-1"}));
    assert_eq!(events[1].data, json!({"id": "chatcmpl-2"}));
}

#[test]
fn surfaces_parse_errors_with_payload_context() {
    let mut decoder = SseEventDecoder::new();
    let error = decoder
        .push_bytes(b"event: bad\ndata: {not valid json}\n\n")
        .unwrap_err();
    let message = error.to_string();
    assert!(message.contains("SSE data payload"), "{message}");
    assert!(message.contains("not valid json"), "{message}");
}

#[test]
fn preserves_successes_before_a_later_parse_error() {
    let mut decoder = SseEventDecoder::new();
    let mut results = decoder
        .push_bytes_results(
            b"event: good\ndata: {\"chunk\":\"first\"}\n\nevent: bad\ndata: {not valid json}\n\n",
        )
        .into_iter();

    let first = results.next().unwrap().unwrap();
    assert_eq!(first.event.as_deref(), Some("good"));
    assert_eq!(first.data, json!({"chunk": "first"}));

    let error = results.next().unwrap().unwrap_err().to_string();
    assert!(error.contains("SSE data payload"), "{error}");
    assert!(error.contains("not valid json"), "{error}");
    assert!(results.next().is_none());
}

#[test]
fn resumes_with_frames_after_a_malformed_frame() {
    let mut decoder = SseEventDecoder::new();
    let results = decoder.push_bytes_results(
        b"data: {\"chunk\":\"first\"}\n\ndata: {not valid json}\n\ndata: {\"chunk\":\"later\"}\n\n",
    );
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].as_ref().unwrap().data, json!({"chunk": "first"}));
    assert!(results[1].is_err());

    let resumed = decoder.push_bytes_results(b"");
    assert_eq!(resumed.len(), 1);
    assert_eq!(resumed[0].as_ref().unwrap().data, json!({"chunk": "later"}));
}

#[test]
fn resumes_after_a_multibyte_character_in_an_incomplete_frame() {
    let mut decoder = SseEventDecoder::new();
    assert!(
        decoder
            .push_bytes_results("data: {\"chunk\":\"café".as_bytes())
            .is_empty()
    );

    let completed = decoder.push_bytes_results(b"\"}\n\n");
    assert_eq!(completed.len(), 1);
    assert_eq!(
        completed[0].as_ref().unwrap().data,
        json!({"chunk": "café"})
    );
}

#[test]
fn preserves_utf8_at_every_chunk_boundary() {
    for newline in ["\n", "\r\n"] {
        let input = format!(
            "event: café🙂{newline}data: {{\"text\":\"é€🙂\"}}{newline}{newline}data: {{\"next\":true}}{newline}{newline}"
        );
        for split in 0..=input.len() {
            let mut decoder = SseEventDecoder::new();
            let mut events = decoder.push_bytes(&input.as_bytes()[..split]).unwrap();
            events.extend(decoder.push_bytes(&input.as_bytes()[split..]).unwrap());
            assert_eq!(events.len(), 2, "split {split}");
            assert_eq!(events[0].event.as_deref(), Some("café🙂"));
            assert_eq!(events[0].data, json!({"text": "é€🙂"}), "split {split}");
            assert_eq!(events[1].data, json!({"next": true}));
            assert!(decoder.finish().unwrap().is_none());
        }
    }
}

#[test]
fn preserves_utf8_in_bytewise_frames_and_unterminated_tail() {
    let input = "data: {\"text\":\"é€🙂\"}\r\n\r\ndata: {\"tail\":\"🙂é\"}";
    let mut decoder = SseEventDecoder::new();
    let mut events = Vec::new();
    for byte in input.as_bytes() {
        events.extend(decoder.push_bytes(std::slice::from_ref(byte)).unwrap());
    }
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].data, json!({"text": "é€🙂"}));
    assert_eq!(
        decoder.finish().unwrap().unwrap().data,
        json!({"tail": "🙂é"})
    );
}

#[test]
fn preserves_lossy_decoding_for_invalid_utf8() {
    let mut decoder = SseEventDecoder::new();
    let events = decoder
        .push_bytes(b"data: {\"text\":\"\xff\"}\n\n")
        .unwrap();
    assert_eq!(events[0].data, json!({"text": "�"}));
    decoder.push_bytes(b"data: {\"tail\":\"\xc3\"}").unwrap();
    assert_eq!(
        decoder.finish().unwrap().unwrap().data,
        json!({"tail": "�"})
    );
}

fn decode_json_array(chunks: &[&[u8]]) -> (Vec<Result<Json>>, Result<()>) {
    let mut decoder = super::JsonArrayEventDecoder::new();
    let mut results = Vec::new();
    for chunk in chunks {
        results.extend(decoder.push_bytes_results(chunk));
    }
    (results, decoder.finish())
}

fn ok_values(results: Vec<Result<Json>>) -> Vec<Json> {
    results.into_iter().map(|result| result.unwrap()).collect()
}

#[test]
fn json_array_decoder_yields_each_element_at_every_split_point() {
    let input = "[\r\n{\"text\": \"a],[{\\\"b\\\"}\\\\\", \"n\": [1, {\"x\": 2}]}\r\n,\r\n{\"t\": \"\u{e9}\"}\r\n]".as_bytes();
    let expected = vec![
        serde_json::json!({"text": "a],[{\"b\"}\\", "n": [1, {"x": 2}]}),
        serde_json::json!({"t": "\u{e9}"}),
    ];
    for split in 0..=input.len() {
        let (results, finished) = decode_json_array(&[&input[..split], &input[split..]]);
        assert_eq!(ok_values(results), expected, "split at {split}");
        assert!(finished.is_ok(), "split at {split}");
    }
    let bytes: Vec<&[u8]> = input.chunks(1).collect();
    let (results, finished) = decode_json_array(&bytes);
    assert_eq!(ok_values(results), expected);
    assert!(finished.is_ok());
}

#[test]
fn json_array_decoder_accepts_empty_arrays() {
    for input in ["[]", " [ ] ", "[\r\n]"] {
        let (results, finished) = decode_json_array(&[input.as_bytes()]);
        assert!(results.is_empty(), "{input}");
        assert!(finished.is_ok(), "{input}");
    }
}

#[test]
fn json_array_decoder_reports_truncated_streams() {
    for input in ["", "[", "[{\"a\": 1}", "[{\"a\": 1},", "[{\"a\": \"b"] {
        let (_, finished) = decode_json_array(&[input.as_bytes()]);
        assert!(finished.is_err(), "{input:?}");
    }
}

#[test]
fn json_array_decoder_rejects_malformed_streams_and_keeps_earlier_elements() {
    for input in [
        "{\"a\": 1}",
        "[1]",
        "[{\"a\": 1},]",
        "[{\"a\": 1}{\"b\": 2}]",
        "[{\"a\": 1}] x",
        "[{\"a\": }]",
        "[{}\x0c]",
    ] {
        let (results, _) = decode_json_array(&[input.as_bytes()]);
        assert!(results.last().is_some_and(Result::is_err), "{input}");
    }
    let (results, _) = decode_json_array(&[b"[{\"a\": 1}, x, {\"b\": 2}]"]);
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].as_ref().unwrap(), &serde_json::json!({"a": 1}));
    assert!(results[1].is_err());
}

#[test]
fn json_array_decoder_ignores_input_after_an_error() {
    let mut decoder = super::JsonArrayEventDecoder::new();
    assert!(
        decoder
            .push_bytes_results(b"[x")
            .last()
            .is_some_and(Result::is_err)
    );
    assert!(decoder.push_bytes_results(b"{\"a\": 1}]").is_empty());
}

#[test]
fn json_array_decoder_keeps_escaped_quotes_inside_strings() {
    let input = "[{\"q\": \"x\\\"}]\"}, {\"r\": \"y\\\\\"}]".as_bytes();
    let expected = vec![
        serde_json::json!({"q": "x\"}]"}),
        serde_json::json!({"r": "y\\"}),
    ];
    for split in 0..=input.len() {
        let (results, finished) = decode_json_array(&[&input[..split], &input[split..]]);
        assert_eq!(ok_values(results), expected, "split at {split}");
        assert!(finished.is_ok(), "split at {split}");
    }
}

#[test]
fn json_array_decoder_limits_the_size_of_each_element() {
    let mut decoder = super::JsonArrayEventDecoder::with_max_element_bytes(7);
    let results = decoder.push_bytes_results(b"[{\"a\":1}, {\"b\":22}, {\"c\":3}]");
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].as_ref().unwrap(), &serde_json::json!({"a": 1}));
    assert!(results[1].is_err());
    assert!(decoder.push_bytes_results(b"{\"d\":4}]").is_empty());
    assert_eq!(
        super::DEFAULT_MAX_JSON_ARRAY_ELEMENT_BYTES,
        64 * 1024 * 1024
    );
}
