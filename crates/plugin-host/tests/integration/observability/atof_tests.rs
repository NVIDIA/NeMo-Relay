// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unit tests for the ATOF JSONL exporter.

use super::*;
use nemo_relay_runtime::api::runtime::{NemoRelayContextState, global_context};
use nemo_relay_runtime::api::scope::{
    EmitMarkEventParams, PopScopeParams, PushScopeParams, ScopeType,
};
use serde_json::json;
use std::{
    fs,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};
use uuid::Uuid;

fn temp_dir(prefix: &str) -> PathBuf {
    let id = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!("nemo-relay-{prefix}-{id}"));
    fs::create_dir_all(&path).unwrap();
    path.canonicalize().unwrap()
}

fn reset_global() {
    let context = global_context();
    *context.write().unwrap() = NemoRelayContextState::new();
}

fn read_jsonl(path: &Path) -> Vec<serde_json::Value> {
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

#[test]
fn register_deregister_flush_and_shutdown_work_with_runtime_events() {
    let _guard = crate::observability_test_support::test_mutex()
        .lock()
        .unwrap();
    reset_global();

    let dir = temp_dir("atof-runtime");
    let exporter = crate::exporter::atof(
        AtofExporterConfig::new()
            .with_output_directory(&dir)
            .with_filename("events.jsonl"),
    )
    .unwrap();
    let name = format!("atof_exporter_{}", Uuid::now_v7());

    exporter.register(&name).unwrap();
    let handle = nemo_relay_runtime::api::scope::push_scope(
        PushScopeParams::builder()
            .name("atof_scope")
            .scope_type(ScopeType::Agent)
            .input(json!({"scope": true}))
            .build(),
    )
    .unwrap();
    nemo_relay_runtime::api::scope::event(
        EmitMarkEventParams::builder()
            .name("atof_mark")
            .parent(&handle)
            .data(json!({"mark": true}))
            .build(),
    )
    .unwrap();
    nemo_relay_runtime::api::scope::pop_scope(
        PopScopeParams::builder()
            .handle_uuid(&handle.uuid)
            .output(json!({"done": true}))
            .build(),
    )
    .unwrap();

    assert!(exporter.deregister(&name).unwrap());
    assert!(!exporter.deregister(&name).unwrap());
    exporter.force_flush().unwrap();
    exporter.shutdown().unwrap();
    exporter.shutdown().unwrap();

    let lines = read_jsonl(exporter.path().expect("file sink path"));
    assert_eq!(lines.len(), 3);
    assert_eq!(lines[0]["name"], "atof_scope");
    assert_eq!(lines[1]["name"], "atof_mark");
    assert_eq!(lines[2]["scope_category"], "end");
}

#[test]
fn slow_subscriber_allows_jsonl_progress_and_preserves_events_under_load() {
    use nemo_relay_runtime::api::subscriber::{deregister_subscriber, register_subscriber};
    use std::sync::{Arc, Mutex, mpsc};
    use std::time::{Duration, Instant};

    let _guard = crate::observability_test_support::test_mutex()
        .lock()
        .unwrap();
    reset_global();

    let dir = tempfile::tempdir().unwrap();
    let exporter = crate::exporter::atof(
        AtofExporterConfig::new()
            .with_output_directory(dir.path().canonicalize().unwrap())
            .with_filename("events.jsonl"),
    )
    .unwrap();
    exporter.register("load-atof").unwrap();
    let path = exporter.path().unwrap();

    let (slow_started_tx, slow_started_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let release_rx = Mutex::new(release_rx);
    let slow_events = Arc::new(Mutex::new(Vec::new()));
    let slow = slow_events.clone();
    register_subscriber(
        "load-slow",
        Arc::new(move |event| {
            if event.name() == "load-0" {
                let _ = slow_started_tx.send(());
                // A closed sender also releases the callback if the test fails.
                let _ = release_rx
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(10));
            }
            slow.lock().unwrap().push(event.name().to_owned());
        }),
    )
    .unwrap();
    let (fast_tx, fast_rx) = mpsc::channel();
    register_subscriber(
        "load-fast",
        Arc::new(move |event| {
            let _ = fast_tx.send(event.name().to_owned());
        }),
    )
    .unwrap();

    let expected: Vec<_> = (0..1024).map(|index| format!("load-{index}")).collect();
    for name in &expected {
        nemo_relay_runtime::api::scope::event(EmitMarkEventParams::builder().name(name).build())
            .unwrap();
    }

    // The first callback is running and another 256 events fit in its queue.
    // The dispatcher offers one more event to the fast subscriber and exporter
    // before waiting for room in the slow subscriber's queue.
    let before_release = 258;
    slow_started_rx
        .recv_timeout(Duration::from_secs(2))
        .unwrap();
    let first_fast: Vec<_> = (0..before_release)
        .map(|_| fast_rx.recv_timeout(Duration::from_secs(2)).unwrap())
        .collect();
    let deadline = Instant::now() + Duration::from_secs(2);
    let prefix = loop {
        let contents = fs::read_to_string(path).unwrap();
        let prefix: Vec<String> = contents
            .split_inclusive('\n')
            .filter(|line| line.ends_with('\n'))
            .map(|line| {
                serde_json::from_str::<serde_json::Value>(line).unwrap()["name"]
                    .as_str()
                    .unwrap()
                    .to_owned()
            })
            .collect();
        if prefix.len() >= before_release || Instant::now() >= deadline {
            break prefix;
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    assert!(matches!(
        fast_rx.recv_timeout(Duration::from_millis(100)),
        Err(mpsc::RecvTimeoutError::Timeout)
    ));
    assert_eq!(read_jsonl(path).len(), before_release);
    assert!(slow_events.lock().unwrap().is_empty());
    release_tx.send(()).unwrap();

    assert!(deregister_subscriber("load-slow").unwrap());
    assert!(deregister_subscriber("load-fast").unwrap());
    assert!(exporter.deregister("load-atof").unwrap());
    exporter.force_flush().unwrap();
    exporter.shutdown().unwrap();

    assert_eq!(first_fast, expected[..before_release]);
    assert_eq!(prefix, expected[..before_release]);
    assert_eq!(*slow_events.lock().unwrap(), expected);
    assert!(
        fast_rx
            .try_iter()
            .eq(expected[before_release..].iter().cloned())
    );
    let lines = read_jsonl(path);
    assert!(
        lines
            .iter()
            .map(|line| line["name"].as_str().unwrap())
            .eq(expected.iter().map(String::as_str))
    );
}
