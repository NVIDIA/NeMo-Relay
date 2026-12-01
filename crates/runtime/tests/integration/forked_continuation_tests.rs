// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration tests for continued publications after a process fork.

use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use nemo_relay_runtime::api::runtime::MiddlewareContinuationContext;
use nemo_relay_runtime::api::runtime::subscriber_dispatcher::{
    prepare_for_fork, reset_after_fork_child,
};
use nemo_relay_runtime::api::scope::{EmitMarkEventParams, event};
use nemo_relay_runtime::api::subscriber::{flush_subscribers, register_subscriber};

#[test]
fn forked_child_flush_does_not_wait_for_a_publication_of_its_parent() {
    let (context_tx, context_rx) = mpsc::channel();
    let (delivered_tx, delivered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let release_rx = Mutex::new(release_rx);
    register_subscriber(
        "forked-continuation",
        Arc::new(move |event| {
            if event.name() == "parent" {
                context_tx
                    .send(MiddlewareContinuationContext::capture())
                    .expect("continuation receiver was dropped");
                let _ = release_rx
                    .lock()
                    .unwrap_or_else(|error| error.into_inner())
                    .recv();
            } else {
                delivered_tx
                    .send(event.name().to_owned())
                    .expect("delivery receiver was dropped");
            }
        }),
    )
    .unwrap();
    event(EmitMarkEventParams::builder().name("parent").build()).unwrap();
    let context = context_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("parent subscriber did not capture its continuation within 2 seconds");

    prepare_for_fork();
    reset_after_fork_child();
    context
        .run_sync(|| event(EmitMarkEventParams::builder().name("child").build()))
        .unwrap();
    let (flushed_tx, flushed_rx) = mpsc::channel();
    std::thread::spawn(move || {
        flush_subscribers().unwrap();
        let _ = flushed_tx.send(());
    });

    let flushed = flushed_rx.recv_timeout(Duration::from_secs(2));
    let delivered = delivered_rx.try_recv();
    release_tx
        .send(())
        .expect("parent subscriber release receiver was dropped");
    assert!(
        flushed.is_ok(),
        "a forked child must not wait for a publication of its parent"
    );
    assert_eq!(
        delivered,
        Ok("child".to_owned()),
        "a forked child must deliver its own publications"
    );
}
