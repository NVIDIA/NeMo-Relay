// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

#[test]
fn default_config_uses_cwd_append_and_timestamped_filename() {
    let config = AtofExporterConfig::default();
    let AtofSinkConfig::File(file) = config.sink else {
        panic!("default ATOF config must use a file sink");
    };

    assert_eq!(file.output_directory, std::env::current_dir().unwrap());
    assert_eq!(file.mode, AtofExporterMode::Append);
    assert_eq!(AtofExporterMode::Append.as_str(), "append");
    assert_eq!(AtofExporterMode::Overwrite.as_str(), "overwrite");
    assert!(file.filename.starts_with("nemo-relay-events-"));
    assert!(file.filename.ends_with(".jsonl"));
    assert_eq!(
        file.filename.len(),
        "nemo-relay-events-YYYY-MM-DD-HH.MM.SS.jsonl".len()
    );
}

#[test]
fn endpoint_and_exporter_config_builders_preserve_values() {
    let dir = temp_dir("atof-config-builders");
    let endpoint =
        AtofEndpointConfig::new("http://127.0.0.1:9/events", AtofEndpointTransport::HttpPost)
            .with_header("x-test", "enabled")
            .with_timeout_millis(42)
            .with_field_name_policy(AtofEndpointFieldNamePolicy::ReplaceDots);
    let config = AtofExporterConfig::new()
        .with_output_directory(&dir)
        .with_mode(AtofExporterMode::Overwrite)
        .with_filename("custom.jsonl")
        .with_stream_sink(endpoint.clone());

    assert_eq!(
        endpoint.headers.get("x-test").map(String::as_str),
        Some("enabled")
    );
    assert_eq!(endpoint.timeout_millis, 42);
    assert_eq!(
        endpoint.field_name_policy,
        AtofEndpointFieldNamePolicy::ReplaceDots
    );
    assert_eq!(AtofEndpointFieldNamePolicy::Preserve.as_str(), "preserve");
    assert_eq!(
        AtofEndpointFieldNamePolicy::parse("replace_dots"),
        Some(AtofEndpointFieldNamePolicy::ReplaceDots)
    );
    assert_eq!(config.path(), None);
    assert_eq!(config.sink, AtofSinkConfig::Stream(endpoint));
}

#[test]
fn atof_config_helpers_cover_file_path_and_replace_dots_policy() {
    let config = AtofExporterConfig::new()
        .with_output_directory("output")
        .with_filename("events.jsonl");
    assert_eq!(config.path(), Some(PathBuf::from("output/events.jsonl")));
    assert_eq!(
        AtofEndpointFieldNamePolicy::ReplaceDots.as_str(),
        "replace_dots"
    );
}

fn temp_dir(prefix: &str) -> PathBuf {
    let id = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!("nemo-relay-{prefix}-{id}"));
    fs::create_dir_all(&path).unwrap();
    path.canonicalize().unwrap()
}

#[test]
fn concurrent_append_writers_keep_each_record_on_one_line() {
    let dir = temp_dir("atof-concurrent-append");
    create_private_dir_all(&dir).unwrap();
    let path = dir.join("events.jsonl");
    let writers = ["a", "b"].map(|fill| {
        let mut file = open_file(&dir, &path, AtofExporterMode::Append).unwrap();
        std::thread::spawn(move || {
            let value = serde_json::json!({ "payload": fill.repeat(64 * 1024) });
            for _ in 0..200 {
                write_json_value(&mut file, &value).unwrap();
            }
        })
    });
    for writer in writers {
        writer.join().unwrap();
    }

    let contents = fs::read_to_string(&path).unwrap();
    let lines: Vec<&str> = contents.lines().collect();
    assert_eq!(lines.len(), 400);
    for line in lines {
        let record: Json = serde_json::from_str(line).unwrap();
        let payload = record["payload"].as_str().unwrap();
        assert_eq!(payload.len(), 64 * 1024);
        assert!(payload.bytes().all(|byte| byte == payload.as_bytes()[0]));
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn simultaneous_first_opens_of_one_append_file_both_succeed() {
    let dir = temp_dir("atof-simultaneous-open");
    create_private_dir_all(&dir).unwrap();
    for round in 0..200 {
        let path = dir.join(format!("events-{round}.jsonl"));
        let start = std::sync::Arc::new(std::sync::Barrier::new(2));
        let openers = [(); 2].map(|()| {
            let (dir, path, start) = (dir.clone(), path.clone(), std::sync::Arc::clone(&start));
            std::thread::spawn(move || {
                start.wait();
                open_file(&dir, &path, AtofExporterMode::Append).map(drop)
            })
        });
        for opener in openers {
            opener.join().unwrap().unwrap();
        }
    }
    fs::remove_dir_all(dir).unwrap();
}
