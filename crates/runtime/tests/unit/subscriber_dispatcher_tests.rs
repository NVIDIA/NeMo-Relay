// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use super::native::{
    DispatcherLoopState, DispatcherMessage, PendingFlush, PublicationLineage, PublicationPermit,
    dispatch_sanitized_event_with_delivery, dispatcher_sender, enqueue_dispatch_message,
    flush_queued_subscribers, flush_subscribers, flush_subscribers_with_started_signal,
    prepare_for_fork, register_async_publication, register_pending_publication,
    resume_after_fork_parent, sanitize_event_snapshot, sanitize_event_snapshot_with_diagnostics,
    set_sanitizer_runtime_failure_for_test, spawn_background_publication,
    with_async_publication_context, with_pending_publication,
};
use super::{
    EventSubscriberFn, SubscriberDelivery, capture_nested_publication_buffer, publication_context,
    retain_current_publication, with_publication_context, with_task_nested_publication_buffer,
    with_task_publication_context,
};
use crate::api::event::{BaseEvent, Event, EventCategory, MarkEvent, ScopeCategory, ScopeEvent};
use crate::api::registry::RegistryRecord;
use crate::api::runtime::MiddlewareContinuationContext;
use crate::api::runtime::event_dispatch_diagnostics::DispatchDiagnostics;
use crate::api::runtime::scope_stack::{create_scope_stack, current_scope_stack};
use crate::api::runtime::{EventMetadataInjectorFn, EventSanitizeFn};
use crate::api::scope::ScopeType;
use crate::error::FlowError;
use nemo_relay_diagnostics::{Diagnostics, DiagnosticsSettings};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::task::{Context, Waker};
use uuid::Uuid;

fn dispatch_test_context() -> Diagnostics {
    Diagnostics::from_settings(
        Diagnostics::default().source().clone(),
        DiagnosticsSettings {
            enabled: true,
            ..Default::default()
        },
    )
    .unwrap()
}

#[test]
fn failed_delivery_receipt_reports_the_closed_completion_channel() {
    let (sender, completion) = tokio::sync::oneshot::channel();
    drop(sender);
    let error = futures::executor::block_on(
        SubscriberDelivery {
            completions: vec![completion],
        }
        .wait(),
    )
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("subscriber delivery completion channel closed")
    );
}

#[test]
fn subscriber_snapshot_cleanup_allows_reentrant_flush_and_tracks_publications() {
    use std::time::Duration;

    struct FlushOnDrop(EventSubscriberFn);

    impl Drop for FlushOnDrop {
        fn drop(&mut self) {
            flush_subscribers().unwrap();
            assert!(enqueue_dispatch_message(mark_delivery(
                "cleanup-mark",
                Arc::clone(&self.0),
            )));
        }
    }

    let _lock = crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let stack = create_scope_stack();
    let root = stack.read().unwrap().root_uuid();
    let (initial_callback, initial_started, release_initial) = gated_subscriber();
    let (cleanup_callback, cleanup_started, release_cleanup) = gated_subscriber();
    let cleanup = FlushOnDrop(cleanup_callback);
    stack
        .write()
        .unwrap()
        .local_registries_mut(&root)
        .unwrap()
        .event_subscribers
        .insert(
            "cleanup".into(),
            Arc::new(move |_| {
                let _ = &cleanup;
            }),
        );
    let mut message = mark_delivery("drop-snapshot", initial_callback);
    if let DispatcherMessage::Deliver { scope_stack, .. } = &mut message {
        *scope_stack = stack;
    }
    assert!(enqueue_dispatch_message(message));
    initial_started
        .recv_timeout(Duration::from_secs(2))
        .unwrap();
    let (flush_started, flush_queued) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    let waiter = std::thread::spawn(move || {
        let _ = done_tx.send(flush_subscribers_with_started_signal(flush_started));
    });
    flush_queued.recv_timeout(Duration::from_secs(2)).unwrap();
    release_initial.send(()).unwrap();
    cleanup_started
        .recv_timeout(Duration::from_secs(2))
        .unwrap();
    let pending = done_rx.recv_timeout(Duration::from_millis(50));
    release_cleanup.send(()).unwrap();
    assert!(matches!(pending, Err(mpsc::RecvTimeoutError::Timeout)));
    done_rx
        .recv_timeout(Duration::from_secs(2))
        .unwrap()
        .unwrap();
    waiter.join().unwrap();
}

#[test]
fn restoring_scope_binding_releases_old_stack_after_restoring_context() {
    use crate::api::runtime::scope_stack::{
        capture_thread_scope_stack, restore_thread_scope_stack, set_thread_scope_stack,
    };

    struct ObserveScopeOnDrop(mpsc::Sender<Uuid>);
    impl Drop for ObserveScopeOnDrop {
        fn drop(&mut self) {
            let current = current_scope_stack().read().unwrap().root_uuid();
            self.0.send(current).unwrap();
        }
    }

    let original = capture_thread_scope_stack();
    let original_root = original.stack().read().unwrap().root_uuid();
    let displaced = create_scope_stack();
    let displaced_root = displaced.read().unwrap().root_uuid();
    let (seen_tx, seen_rx) = mpsc::channel();
    let cleanup = ObserveScopeOnDrop(seen_tx);
    displaced
        .write()
        .unwrap()
        .local_registries_mut(&displaced_root)
        .unwrap()
        .event_subscribers
        .insert(
            "observe-scope-on-drop".into(),
            Arc::new(move |_| {
                let _ = &cleanup;
            }),
        );
    set_thread_scope_stack(displaced);
    restore_thread_scope_stack(original);
    assert_eq!(seen_rx.try_recv().unwrap(), original_root);
}

#[test]
fn panicking_scope_snapshot_cleanup_keeps_queued_deliveries() {
    use std::time::Duration;

    struct PanicOnDrop(mpsc::Sender<()>);
    impl Drop for PanicOnDrop {
        fn drop(&mut self) {
            let _ = self.0.send(());
            panic!("subscriber snapshot cleanup");
        }
    }

    let _lock = crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let stack = create_scope_stack();
    let root = stack.read().unwrap().root_uuid();
    let (cleaned_tx, cleaned_rx) = mpsc::channel();
    let cleanup = PanicOnDrop(cleaned_tx);
    stack
        .write()
        .unwrap()
        .local_registries_mut(&root)
        .unwrap()
        .event_subscribers
        .insert(
            "panic-on-drop".into(),
            Arc::new(move |_| {
                let _ = &cleanup;
            }),
        );

    let (gate, started, release) = gated_subscriber();
    let (later_tx, later_rx) = mpsc::channel();
    let callback: EventSubscriberFn = Arc::new(move |event| {
        if event.name() == "drop-snapshot" {
            gate(event);
        } else {
            later_tx.send(()).unwrap();
        }
    });
    let mut first = mark_delivery("drop-snapshot", Arc::clone(&callback));
    if let DispatcherMessage::Deliver { scope_stack, .. } = &mut first {
        *scope_stack = stack;
    }
    assert!(enqueue_dispatch_message(first));
    started.recv_timeout(Duration::from_secs(2)).unwrap();
    assert!(enqueue_dispatch_message(mark_delivery("later", callback)));
    let (marker_tx, marker_rx) = mpsc::channel();
    assert!(enqueue_dispatch_message(mark_delivery(
        "dispatcher-marker",
        Arc::new(move |_| marker_tx.send(()).unwrap()),
    )));
    marker_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    release.send(()).unwrap();
    cleaned_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    later_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    flush_subscribers().unwrap();
}

#[test]
fn idle_worker_exits_while_callback_is_retained() {
    use std::cell::RefCell;
    use std::time::Duration;

    thread_local! {
        static WORKER_LIFETIME: RefCell<Option<mpsc::Sender<()>>> = const { RefCell::new(None) };
    }

    let _lock = crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let (lifetime, retired) = mpsc::channel();
    let lifetime = Mutex::new(Some(lifetime));
    let (thread, delivered) = mpsc::channel();
    let callback: EventSubscriberFn = Arc::new(move |_| {
        if let Some(lifetime) = lifetime.lock().unwrap().take() {
            WORKER_LIFETIME.set(Some(lifetime));
        }
        thread.send(std::thread::current().id()).unwrap();
    });

    assert!(enqueue_dispatch_message(mark_delivery(
        "first",
        Arc::clone(&callback)
    )));
    let first = delivered.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(
        retired.recv_timeout(Duration::from_secs(5)),
        Err(mpsc::RecvTimeoutError::Disconnected)
    );
    assert!(enqueue_dispatch_message(mark_delivery(
        "after-idle",
        callback
    )));
    let restarted = delivered.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_ne!(first, restarted);
    flush_subscribers().unwrap();
}

#[test]
fn panicking_callback_payload_cleanup_keeps_queued_deliveries() {
    use std::time::Duration;

    struct PanicOnDrop;

    impl Drop for PanicOnDrop {
        fn drop(&mut self) {
            panic!("panic payload cleanup");
        }
    }

    let _lock = crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let (first_started, started) = mpsc::channel();
    let (release, release_rx) = mpsc::channel::<()>();
    let release_rx = Mutex::new(release_rx);
    let (second_seen, seen) = mpsc::channel();
    let callback: EventSubscriberFn = Arc::new(move |event| {
        if event.name() == "panic" {
            first_started.send(()).unwrap();
            release_rx
                .lock()
                .unwrap()
                .recv_timeout(Duration::from_secs(2))
                .unwrap();
            std::panic::panic_any(PanicOnDrop);
        }
        second_seen.send(()).unwrap();
    });
    let publish = |name| {
        let event = Event::Mark(MarkEvent::new(
            BaseEvent::builder().name(name).build(),
            None,
            None,
        ));
        dispatch_sanitized_event_with_delivery(
            event,
            None,
            Vec::new(),
            std::slice::from_ref(&callback),
            current_scope_stack(),
        )
        .unwrap()
    };

    let first = publish("panic");
    started.recv_timeout(Duration::from_secs(2)).unwrap();
    let second = publish("later");
    let (marker_tx, marker_rx) = mpsc::channel();
    let marker: EventSubscriberFn = Arc::new(move |_| marker_tx.send(()).unwrap());
    assert!(enqueue_dispatch_message(mark_delivery(
        "dispatcher-marker",
        marker
    )));
    marker_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    release.send(()).unwrap();
    seen.recv_timeout(Duration::from_secs(2)).unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    runtime.block_on(async {
        let delivery = SubscriberDelivery::combine([Some(first), Some(second)]).unwrap();
        tokio::time::timeout(Duration::from_secs(2), delivery.wait())
            .await
            .unwrap()
            .unwrap();
    });
}

#[test]
fn unavailable_transform_runtime_drops_the_event_without_invoking_the_transform() {
    let _lock = crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let event = Event::Mark(MarkEvent::new(
        BaseEvent::builder().name("unavailable-transform").build(),
        None,
        None,
    ));
    let calls = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&calls);
    let transform: super::EventTransformFn = Box::new(move |event| {
        observed.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move { event })
    });
    let context = dispatch_test_context();
    let diagnostics = DispatchDiagnostics::new(&context);
    set_sanitizer_runtime_failure_for_test(Some("private runtime setup issue"));
    let (published, nested) = sanitize_event_snapshot_with_diagnostics(
        event,
        Some(transform),
        Vec::new(),
        Vec::new(),
        None,
        Some(&diagnostics),
    );
    set_sanitizer_runtime_failure_for_test(None);
    assert!(published.is_none());
    assert!(nested.is_empty());
    assert_eq!(calls.load(Ordering::SeqCst), 0);

    let snapshot = context
        .snapshot(&Default::default())
        .unwrap()
        .to_snapshot()
        .unwrap();
    assert_eq!(snapshot.events.len(), 1);
    let event = &snapshot.events[0];
    assert_eq!(event.code(), "event_dispatch.transform_failed");
    assert_eq!(event.classification.failure_class(), Some("unavailable"));
    assert!(
        !event
            .message()
            .unwrap()
            .contains("private runtime setup issue")
    );
}

#[test]
fn unavailable_metadata_injector_runtime_preserves_the_original_event() {
    let _lock = crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let event = Event::Mark(MarkEvent::new(
        BaseEvent::builder()
            .name("unavailable-injector")
            .data(serde_json::json!({"original": true}))
            .metadata(serde_json::json!({"original": "metadata"}))
            .build(),
        None,
        None,
    ));
    let calls = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&calls);
    let injector: EventMetadataInjectorFn = Arc::new(move |_| {
        observed.fetch_add(1, Ordering::SeqCst);
        Box::pin(async { Ok(BTreeMap::new()) })
    });
    set_sanitizer_runtime_failure_for_test(Some("injector runtime unavailable"));
    let (published, nested) = sanitize_event_snapshot(
        event.clone(),
        None,
        vec![RegistryRecord::new("unavailable", 0, injector)],
        Vec::new(),
        None,
    );
    set_sanitizer_runtime_failure_for_test(None);
    assert_eq!(published, Some(event));
    assert!(nested.is_empty());
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

#[test]
fn publication_context_and_completed_delivery_restore_the_calling_thread() {
    assert!(publication_context::<String>().is_none());
    let observed = with_publication_context(Some(Arc::new("binding".to_string())), || {
        publication_context::<String>().map(|value| value.as_str().to_string())
    });
    assert_eq!(observed.as_deref(), Some("binding"));
    assert!(publication_context::<String>().is_none());
    futures::executor::block_on(SubscriberDelivery::completed().wait()).unwrap();
}

#[test]
fn subscriber_dispatcher_parent_fork_hooks_validate_balanced_calls() {
    let _lock = crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    prepare_for_fork();
    assert!(std::panic::catch_unwind(prepare_for_fork).is_err());
    resume_after_fork_parent();
    assert!(std::panic::catch_unwind(resume_after_fork_parent).is_err());
}

#[test]
fn flush_waits_for_active_but_not_later_publication_barriers() {
    let _lock = crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    flush_subscribers().unwrap();
    let first = register_async_publication().expect("first publication barrier");
    let sender = dispatcher_sender().expect("dispatcher sender");
    let delivered = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let subscriber: EventSubscriberFn = {
        let delivered = delivered.clone();
        std::sync::Arc::new(move |event| {
            delivered
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .push(event.name().to_string());
        })
    };
    let queued_event = serde_json::from_value(serde_json::json!({
        "kind": "mark",
        "atof_version": "0.1",
        "uuid": "019c1df6-4a57-7000-8000-000000000001",
        "timestamp": "2026-07-28T00:00:00Z",
        "name": "queued-before-flush"
    }))
    .expect("valid event");
    sender
        .send(DispatcherMessage::Deliver {
            event: Box::new(queued_event),
            transform: None,
            injectors: Vec::new(),
            sanitizers: Vec::new(),
            subscribers: vec![subscriber.clone()],
            scope_stack: current_scope_stack(),
            publication_context: None,
            diagnostics: None,
            lineage: None,
            completion: None,
        })
        .unwrap();
    let (flush_tx, flush_rx) = mpsc::channel();
    sender
        .send(DispatcherMessage::Flush {
            done: flush_tx,
            include_pending: true,
        })
        .unwrap();
    let later = register_async_publication().expect("later publication barrier");

    assert!(
        flush_rx
            .recv_timeout(std::time::Duration::from_millis(50))
            .is_err(),
        "flush must wait for an active publication barrier"
    );
    let deferred_event = serde_json::from_value(serde_json::json!({
        "kind": "mark",
        "atof_version": "0.1",
        "uuid": "019c1df6-4a57-7000-8000-000000000002",
        "timestamp": "2026-07-28T00:00:00Z",
        "name": "deferred-at-barrier"
    }))
    .expect("valid event");
    first
        .sender
        .send(vec![DispatcherMessage::Deliver {
            event: Box::new(deferred_event),
            transform: None,
            injectors: Vec::new(),
            sanitizers: Vec::new(),
            subscribers: vec![subscriber],
            scope_stack: current_scope_stack(),
            publication_context: None,
            diagnostics: None,
            lineage: None,
            completion: None,
        }])
        .unwrap();
    flush_rx
        .recv_timeout(std::time::Duration::from_secs(1))
        .expect("flush queued before the later barrier must complete");
    assert_eq!(
        *delivered.lock().unwrap_or_else(|error| error.into_inner()),
        ["deferred-at-barrier", "queued-before-flush"],
        "the barrier must publish deferred work at its reserved FIFO position"
    );
    later.sender.send(Vec::new()).unwrap();
    flush_subscribers().unwrap();
}

#[test]
fn pending_publication_defers_flush_without_blocking_unrelated_delivery() {
    let _lock = crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    flush_subscribers().unwrap();
    let pending = register_pending_publication().expect("pending publication");
    let (delivered_tx, delivered_rx) = mpsc::channel();
    let subscriber: EventSubscriberFn = Arc::new(move |_event| {
        delivered_tx.send(()).unwrap();
    });
    let event = serde_json::from_value(serde_json::json!({
        "kind": "mark",
        "atof_version": "0.1",
        "uuid": "019c1df6-4a57-7000-8000-000000000004",
        "timestamp": "2026-07-28T00:00:00Z",
        "name": "unrelated-while-pending"
    }))
    .expect("valid event");
    enqueue_dispatch_message(DispatcherMessage::Deliver {
        event: Box::new(event),
        transform: None,
        injectors: Vec::new(),
        sanitizers: Vec::new(),
        subscribers: vec![subscriber],
        scope_stack: current_scope_stack(),
        publication_context: None,
        diagnostics: None,
        lineage: None,
        completion: None,
    });
    delivered_rx
        .recv_timeout(std::time::Duration::from_secs(1))
        .expect("pending publication must not block unrelated delivery");
    flush_queued_subscribers().expect("queued-only flush must ignore managed work");

    let (flush_tx, flush_rx) = mpsc::channel();
    dispatcher_sender()
        .expect("dispatcher sender")
        .send(DispatcherMessage::Flush {
            done: flush_tx,
            include_pending: true,
        })
        .unwrap();
    assert!(
        matches!(
            flush_rx.recv_timeout(std::time::Duration::from_millis(50)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ),
        "flush must wait for work registered before it"
    );

    drop(pending);
    flush_rx
        .recv_timeout(std::time::Duration::from_secs(1))
        .expect("flush must complete after pending work");
}

#[test]
fn pending_publication_flush_excludes_its_own_lineage() {
    let _lock = crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    flush_subscribers().unwrap();
    let pending = register_pending_publication().expect("pending publication");
    let (flushed_tx, flushed_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let worker = std::thread::spawn(move || {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("current-thread runtime")
            .block_on(with_pending_publication(Some(pending), async move {
                flush_subscribers().expect("flush inside the pending publication");
                flushed_tx.send(()).unwrap();
                let _ = release_rx.recv();
            }));
    });
    flushed_rx
        .recv_timeout(std::time::Duration::from_secs(1))
        .expect("a flush inside the pending publication must not wait on it");

    let (flush_tx, flush_rx) = mpsc::channel();
    dispatcher_sender()
        .expect("dispatcher sender")
        .send(DispatcherMessage::Flush {
            done: flush_tx,
            include_pending: true,
        })
        .unwrap();
    assert!(
        matches!(
            flush_rx.recv_timeout(std::time::Duration::from_millis(50)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ),
        "an unrelated flush must wait for the pending publication"
    );

    release_tx.send(()).unwrap();
    worker.join().unwrap();
    flush_rx
        .recv_timeout(std::time::Duration::from_secs(1))
        .expect("flush must complete after the pending publication drops");
}

#[test]
fn full_flush_waits_for_pending_work_started_by_a_subscriber() {
    use std::time::Duration;

    let _lock = crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    flush_subscribers().unwrap();
    let (start, started, release) = gated_subscriber();
    let (end, end_started, end_release) = gated_subscriber();
    let (pending_tx, pending_rx) = mpsc::channel();
    let subscriber: EventSubscriberFn = Arc::new(move |event| {
        start(event);
        pending_tx
            .send(register_pending_publication().unwrap())
            .unwrap();
    });
    assert!(enqueue_dispatch_message(mark_delivery("start", subscriber)));
    started.recv_timeout(Duration::from_secs(2)).unwrap();

    let sender = dispatcher_sender().unwrap();
    let (full_tx, full_rx) = mpsc::channel();
    let (queued_tx, queued_rx) = mpsc::channel();
    for (done, include_pending) in [(full_tx, true), (queued_tx, false)] {
        sender
            .send(DispatcherMessage::Flush {
                done,
                include_pending,
            })
            .unwrap();
    }
    // The dispatcher receives both flushes before the callback registers the work.
    release.send(()).unwrap();
    let pending = pending_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    queued_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    assert!(matches!(full_rx.try_recv(), Err(mpsc::TryRecvError::Empty)));

    futures::executor::block_on(with_pending_publication(Some(pending), async move {
        assert!(enqueue_dispatch_message(mark_delivery("end", end)));
    }));
    end_started.recv_timeout(Duration::from_secs(2)).unwrap();
    assert!(matches!(
        full_rx.recv_timeout(Duration::from_millis(50)),
        Err(mpsc::RecvTimeoutError::Timeout)
    ));
    end_release.send(()).unwrap();
    full_rx.recv_timeout(Duration::from_secs(2)).unwrap();
}

#[test]
fn queued_flush_waits_for_callbacks_from_pending_publications() {
    use std::time::Duration;

    let _lock = crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    flush_subscribers().unwrap();
    let pending = register_pending_publication().unwrap();
    let (parent, started, release) = gated_subscriber();
    let (child, child_started, child_release) = gated_subscriber();
    let subscriber: EventSubscriberFn = Arc::new(move |event| {
        parent(event);
        assert!(enqueue_dispatch_message(mark_delivery(
            "derived-event",
            Arc::clone(&child)
        )));
    });
    let (finish_tx, finish_rx) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        futures::executor::block_on(with_pending_publication(Some(pending), async move {
            assert!(enqueue_dispatch_message(mark_delivery(
                "terminal-event",
                subscriber
            )));
            let _ = finish_rx.recv();
        }));
    });

    started.recv_timeout(Duration::from_secs(2)).unwrap();
    let sender = dispatcher_sender().unwrap();
    let (full_tx, full_rx) = mpsc::channel();
    let (queued_tx, queued_rx) = mpsc::channel();
    for (done, include_pending) in [(full_tx, true), (queued_tx, false)] {
        sender
            .send(DispatcherMessage::Flush {
                done,
                include_pending,
            })
            .unwrap();
    }

    assert!(matches!(
        queued_rx.recv_timeout(Duration::from_millis(50)),
        Err(mpsc::RecvTimeoutError::Timeout)
    ));
    release.send(()).unwrap();
    child_started.recv_timeout(Duration::from_secs(2)).unwrap();
    finish_tx.send(()).unwrap();
    worker.join().unwrap();

    for flush in [&queued_rx, &full_rx] {
        assert!(matches!(
            flush.recv_timeout(Duration::from_millis(50)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ));
    }
    child_release.send(()).unwrap();
    queued_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    full_rx.recv_timeout(Duration::from_secs(2)).unwrap();
}

#[test]
fn flush_does_not_wait_for_later_delivery() {
    let _lock = crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    flush_subscribers().unwrap();
    let barrier = register_async_publication().expect("publication barrier");
    let sender = dispatcher_sender().expect("dispatcher sender");
    let (flush_tx, flush_rx) = mpsc::channel();
    sender
        .send(DispatcherMessage::Flush {
            done: flush_tx,
            include_pending: true,
        })
        .unwrap();

    let (release_tx, release_rx) = tokio::sync::oneshot::channel();
    let event: crate::api::event::Event = serde_json::from_value(serde_json::json!({
        "kind": "mark",
        "atof_version": "0.1",
        "uuid": "019c1df6-4a57-7000-8000-000000000003",
        "timestamp": "2026-07-28T00:00:00Z",
        "name": "queued-after-flush"
    }))
    .expect("valid event");
    sender
        .send(DispatcherMessage::Deliver {
            event: Box::new(event),
            transform: Some(Box::new(move |event| {
                Box::pin(async move {
                    let _ = release_rx.await;
                    event
                })
            })),
            injectors: Vec::new(),
            sanitizers: Vec::new(),
            subscribers: Vec::new(),
            scope_stack: current_scope_stack(),
            publication_context: None,
            diagnostics: None,
            lineage: None,
            completion: None,
        })
        .unwrap();
    barrier.sender.send(Vec::new()).unwrap();

    let flush_result = flush_rx.recv_timeout(std::time::Duration::from_millis(100));
    let _ = release_tx.send(());
    flush_subscribers().unwrap();
    assert!(
        flush_result.is_ok(),
        "a delivery queued after a flush must not delay that flush"
    );
}

#[test]
fn subscriber_delivery_receipt_waits_for_its_event() {
    let _lock = crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    flush_subscribers().unwrap();
    let (started_tx, started_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let release_rx = Arc::new(Mutex::new(release_rx));
    let subscriber: EventSubscriberFn = Arc::new(move |_event| {
        started_tx.send(()).unwrap();
        release_rx
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .recv()
            .unwrap();
    });
    let event = serde_json::from_value(serde_json::json!({
        "kind": "mark",
        "atof_version": "0.1",
        "uuid": "019c1df6-4a57-7000-8000-000000000017",
        "timestamp": "2026-07-28T00:00:00Z",
        "name": "tracked-delivery"
    }))
    .expect("valid event");
    let delivery = dispatch_sanitized_event_with_delivery(
        event,
        None,
        Vec::new(),
        &[subscriber],
        current_scope_stack(),
    )
    .unwrap();
    started_rx
        .recv_timeout(std::time::Duration::from_secs(1))
        .expect("tracked subscriber should start");

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    let mut wait = Box::pin(delivery.wait());
    assert!(
        runtime
            .block_on(async {
                tokio::time::timeout(std::time::Duration::from_millis(50), wait.as_mut()).await
            })
            .is_err(),
        "delivery receipt must remain pending while its subscriber is active"
    );
    release_tx.send(()).unwrap();
    runtime
        .block_on(async {
            tokio::time::timeout(std::time::Duration::from_secs(1), wait.as_mut()).await
        })
        .expect("delivery receipt should complete after subscriber delivery")
        .unwrap();
    flush_subscribers().unwrap();
}

#[test]
fn subscriber_delivery_receipt_does_not_capture_later_events() {
    let _lock = crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    flush_subscribers().unwrap();
    let event = |uuid: &str, name: &str| {
        serde_json::from_value(serde_json::json!({
            "kind": "mark",
            "atof_version": "0.1",
            "uuid": uuid,
            "timestamp": "2026-07-28T00:00:00Z",
            "name": name
        }))
        .expect("valid event")
    };
    let delivery = dispatch_sanitized_event_with_delivery(
        event("019c1df6-4a57-7000-8000-000000000018", "tracked"),
        None,
        Vec::new(),
        &[Arc::new(|_event| {})],
        current_scope_stack(),
    )
    .unwrap();

    let (later_started_tx, later_started_rx) = mpsc::channel();
    let (release_later_tx, release_later_rx) = mpsc::channel();
    enqueue_dispatch_message(DispatcherMessage::Deliver {
        event: Box::new(event(
            "019c1df6-4a57-7000-8000-000000000019",
            "later-blocked",
        )),
        transform: Some(Box::new(move |event| {
            Box::pin(async move {
                later_started_tx.send(()).unwrap();
                release_later_rx.recv().unwrap();
                event
            })
        })),
        injectors: Vec::new(),
        sanitizers: Vec::new(),
        subscribers: Vec::new(),
        scope_stack: current_scope_stack(),
        publication_context: None,
        diagnostics: None,
        lineage: None,
        completion: None,
    });
    later_started_rx
        .recv_timeout(std::time::Duration::from_secs(1))
        .expect("later delivery should block the dispatcher");

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    let result = runtime.block_on(async {
        tokio::time::timeout(std::time::Duration::from_millis(100), delivery.wait()).await
    });
    release_later_tx.send(()).unwrap();
    flush_subscribers().unwrap();
    result
        .expect("tracked delivery must not wait for a later queued event")
        .unwrap();
}

#[test]
fn pending_flushes_do_not_acknowledge_out_of_order() {
    let first_lineage = Arc::new(PublicationLineage::default());
    let second_lineage = Arc::new(PublicationLineage::default());
    let first_permit = PublicationPermit::new(Arc::clone(&first_lineage));
    let second_permit = PublicationPermit::new(Arc::clone(&second_lineage));
    let (first_tx, first_rx) = mpsc::channel();
    let (second_tx, second_rx) = mpsc::channel();
    let mut state = DispatcherLoopState::default();
    state.pending_flushes.lock().unwrap().full = vec![
        PendingFlush {
            done: first_tx,
            lineages: vec![first_lineage],
        },
        PendingFlush {
            done: second_tx,
            lineages: vec![second_lineage],
        },
    ];

    drop(second_permit);
    state.complete_ready_flushes();
    assert!(matches!(
        first_rx.try_recv(),
        Err(mpsc::TryRecvError::Empty)
    ));
    assert!(
        matches!(second_rx.try_recv(), Err(mpsc::TryRecvError::Empty)),
        "a ready later flush must not overtake an earlier pending flush"
    );

    drop(first_permit);
    state.complete_ready_flushes();
    first_rx.recv().expect("first flush should complete first");
    second_rx
        .recv()
        .expect("second flush should complete afterward");
}

#[test]
fn flush_without_active_work_acknowledges_earlier_flush_first() {
    let lineage = Arc::new(PublicationLineage::default());
    let permit = PublicationPermit::new(Arc::clone(&lineage));
    let (first_tx, first_rx) = mpsc::channel();
    let (second_tx, second_rx) = mpsc::channel();
    let mut state = DispatcherLoopState::default();
    state
        .pending_flushes
        .lock()
        .unwrap()
        .full
        .push(PendingFlush {
            done: first_tx,
            lineages: vec![lineage],
        });

    // The worker released its permit but has not checked the flush queue yet.
    drop(permit);
    state.defer_or_complete_flush(second_tx, true);
    first_rx
        .try_recv()
        .expect("earlier flush must be acknowledged");
    second_rx
        .try_recv()
        .expect("new flush must also be acknowledged");
}

#[test]
fn nested_publication_barrier_precedes_already_queued_delivery() {
    let _lock = crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    flush_subscribers().unwrap();
    let sender = dispatcher_sender().expect("dispatcher sender");
    let delivered = Arc::new(Mutex::new(Vec::new()));
    let subscriber: EventSubscriberFn = {
        let delivered = Arc::clone(&delivered);
        Arc::new(move |event| {
            delivered
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .push(event.name().to_string());
        })
    };
    let event = |uuid: &str, name: &str| {
        serde_json::from_value(serde_json::json!({
            "kind": "mark",
            "atof_version": "0.1",
            "uuid": uuid,
            "timestamp": "2026-07-28T00:00:00Z",
            "name": name
        }))
        .expect("valid event")
    };
    let (started_tx, started_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let nested_subscriber = subscriber.clone();
    let nested_scope_stack = current_scope_stack();
    sender
        .send(DispatcherMessage::Deliver {
            event: Box::new(event("019c1df6-4a57-7000-8000-000000000004", "outer")),
            transform: Some(Box::new(move |event| {
                Box::pin(async move {
                    started_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                    assert!(enqueue_dispatch_message(DispatcherMessage::Deliver {
                        event: Box::new(
                            serde_json::from_value(serde_json::json!({
                                "kind": "mark",
                                "atof_version": "0.1",
                                "uuid": "019c1df6-4a57-7000-8000-000000000005",
                                "timestamp": "2026-07-28T00:00:00Z",
                                "name": "nested-start"
                            }))
                            .expect("valid event"),
                        ),
                        transform: None,
                        injectors: Vec::new(),
                        sanitizers: Vec::new(),
                        subscribers: vec![nested_subscriber.clone()],
                        scope_stack: nested_scope_stack.clone(),
                        publication_context: None,
                        diagnostics: None,
                        lineage: None,
                        completion: None,
                    }));
                    let publication =
                        register_async_publication().expect("nested publication barrier");
                    publication
                        .sender
                        .send(vec![DispatcherMessage::Deliver {
                            event: Box::new(
                                serde_json::from_value(serde_json::json!({
                                    "kind": "mark",
                                    "atof_version": "0.1",
                                    "uuid": "019c1df6-4a57-7000-8000-000000000006",
                                    "timestamp": "2026-07-28T00:00:00Z",
                                    "name": "nested-end"
                                }))
                                .expect("valid event"),
                            ),
                            transform: None,
                            injectors: Vec::new(),
                            sanitizers: Vec::new(),
                            subscribers: vec![nested_subscriber],
                            scope_stack: nested_scope_stack,
                            publication_context: None,
                            diagnostics: None,
                            lineage: None,
                            completion: None,
                        }])
                        .unwrap();
                    event
                })
            })),
            injectors: Vec::new(),
            sanitizers: Vec::new(),
            subscribers: vec![subscriber.clone()],
            scope_stack: current_scope_stack(),
            publication_context: None,
            diagnostics: None,
            lineage: None,
            completion: None,
        })
        .unwrap();
    started_rx
        .recv_timeout(std::time::Duration::from_secs(1))
        .expect("outer transform should start");
    sender
        .send(DispatcherMessage::Deliver {
            event: Box::new(event("019c1df6-4a57-7000-8000-000000000007", "later")),
            transform: None,
            injectors: Vec::new(),
            sanitizers: Vec::new(),
            subscribers: vec![subscriber],
            scope_stack: current_scope_stack(),
            publication_context: None,
            diagnostics: None,
            lineage: None,
            completion: None,
        })
        .unwrap();
    release_tx.send(()).unwrap();
    flush_subscribers().unwrap();
    assert_eq!(
        *delivered.lock().unwrap_or_else(|error| error.into_inner()),
        ["outer", "nested-start", "nested-end", "later"]
    );
}

#[test]
fn flush_waits_for_transitive_subscriber_publications_without_reordering() {
    let _lock = crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    flush_subscribers().unwrap();
    let sender = dispatcher_sender().expect("dispatcher sender");
    let delivered = Arc::new(Mutex::new(Vec::new()));
    let (outer_started_tx, outer_started_rx) = mpsc::channel();
    let (release_outer_tx, release_outer_rx) = mpsc::channel();
    let release_outer_rx = Arc::new(Mutex::new(release_outer_rx));
    let event = |uuid: &str, name: &str| {
        serde_json::from_value(serde_json::json!({
            "kind": "mark",
            "atof_version": "0.1",
            "uuid": uuid,
            "timestamp": "2026-07-28T00:00:00Z",
            "name": name
        }))
        .expect("valid event")
    };

    let (grandchild_started, grandchild_seen) = mpsc::channel();
    let (release_grandchild, grandchild_released) = mpsc::channel::<()>();
    let grandchild_released = Mutex::new(grandchild_released);
    let grandchild_subscriber: EventSubscriberFn = {
        let delivered = Arc::clone(&delivered);
        Arc::new(move |event| {
            delivered
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .push(event.name().to_string());
            grandchild_started.send(()).unwrap();
            grandchild_released
                .lock()
                .unwrap()
                .recv_timeout(std::time::Duration::from_secs(2))
                .unwrap();
        })
    };
    let (child_started_tx, child_started_rx) = mpsc::channel();
    let (release_child_tx, release_child_rx) = mpsc::channel::<()>();
    let release_child_rx = Mutex::new(release_child_rx);
    let child_subscriber: EventSubscriberFn = {
        let delivered = Arc::clone(&delivered);
        let grandchild_subscriber = grandchild_subscriber.clone();
        Arc::new(move |event| {
            delivered
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .push(event.name().to_string());
            child_started_tx.send(()).unwrap();
            release_child_rx
                .lock()
                .unwrap()
                .recv_timeout(std::time::Duration::from_secs(2))
                .unwrap();
            assert!(enqueue_dispatch_message(DispatcherMessage::Deliver {
                event: Box::new(
                    serde_json::from_value(serde_json::json!({
                        "kind": "mark",
                        "atof_version": "0.1",
                        "uuid": "019c1df6-4a57-7000-8000-000000000010",
                        "timestamp": "2026-07-28T00:00:00Z",
                        "name": "grandchild"
                    }))
                    .expect("valid event"),
                ),
                transform: None,
                injectors: Vec::new(),
                sanitizers: Vec::new(),
                subscribers: vec![grandchild_subscriber.clone()],
                scope_stack: current_scope_stack(),
                publication_context: None,
                diagnostics: None,
                lineage: None,
                completion: None,
            }));
        })
    };
    let outer_subscriber: EventSubscriberFn = {
        let delivered = Arc::clone(&delivered);
        let child_subscriber = child_subscriber.clone();
        let release_outer_rx = Arc::clone(&release_outer_rx);
        Arc::new(move |event| {
            delivered
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .push(event.name().to_string());
            outer_started_tx
                .send(())
                .expect("outer subscriber start receiver was dropped");
            release_outer_rx
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .recv_timeout(std::time::Duration::from_secs(2))
                .expect("outer subscriber was not released within 2 seconds");
            assert!(enqueue_dispatch_message(DispatcherMessage::Deliver {
                event: Box::new(
                    serde_json::from_value(serde_json::json!({
                        "kind": "mark",
                        "atof_version": "0.1",
                        "uuid": "019c1df6-4a57-7000-8000-000000000009",
                        "timestamp": "2026-07-28T00:00:00Z",
                        "name": "child"
                    }))
                    .expect("valid event"),
                ),
                transform: None,
                injectors: Vec::new(),
                sanitizers: Vec::new(),
                subscribers: vec![child_subscriber.clone()],
                scope_stack: current_scope_stack(),
                publication_context: None,
                diagnostics: None,
                lineage: None,
                completion: None,
            }));
        })
    };
    let (later_done_tx, later_done_rx) = mpsc::channel();
    let later_subscriber: EventSubscriberFn = {
        let delivered = Arc::clone(&delivered);
        Arc::new(move |event| {
            delivered
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .push(event.name().to_string());
            later_done_tx.send(()).unwrap();
        })
    };

    sender
        .send(DispatcherMessage::Deliver {
            event: Box::new(event("019c1df6-4a57-7000-8000-000000000008", "outer")),
            transform: None,
            injectors: Vec::new(),
            sanitizers: Vec::new(),
            subscribers: vec![outer_subscriber],
            scope_stack: current_scope_stack(),
            publication_context: None,
            diagnostics: None,
            lineage: None,
            completion: None,
        })
        .unwrap();
    outer_started_rx
        .recv_timeout(std::time::Duration::from_secs(2))
        .expect("outer subscriber did not start within 2 seconds");
    sender
        .send(DispatcherMessage::Deliver {
            event: Box::new(event("019c1df6-4a57-7000-8000-000000000011", "later")),
            transform: None,
            injectors: Vec::new(),
            sanitizers: Vec::new(),
            subscribers: vec![later_subscriber],
            scope_stack: current_scope_stack(),
            publication_context: None,
            diagnostics: None,
            lineage: None,
            completion: None,
        })
        .unwrap();
    later_done_rx
        .recv_timeout(std::time::Duration::from_secs(1))
        .expect("unrelated delivery should finish while the outer subscriber is blocked");
    let (flush_tx, flush_rx) = mpsc::channel();
    sender
        .send(DispatcherMessage::Flush {
            done: flush_tx,
            include_pending: true,
        })
        .unwrap();
    let assert_flush_pending = || {
        assert!(matches!(
            flush_rx.recv_timeout(std::time::Duration::from_millis(50)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ));
    };
    assert_flush_pending();
    release_outer_tx
        .send(())
        .expect("outer subscriber release receiver was dropped");

    child_started_rx
        .recv_timeout(std::time::Duration::from_secs(2))
        .unwrap();
    assert_flush_pending();
    release_child_tx.send(()).unwrap();
    grandchild_seen
        .recv_timeout(std::time::Duration::from_secs(2))
        .unwrap();
    assert_flush_pending();
    release_grandchild.send(()).unwrap();
    flush_rx
        .recv_timeout(std::time::Duration::from_secs(2))
        .unwrap();
    assert_eq!(
        *delivered.lock().unwrap_or_else(|error| error.into_inner()),
        ["outer", "later", "child", "grandchild"],
        "subscriber publications retain FIFO position and one flush waits for all descendants"
    );
}

fn mark_delivery(name: &str, subscriber: EventSubscriberFn) -> DispatcherMessage {
    DispatcherMessage::Deliver {
        event: Box::new(
            serde_json::from_value(serde_json::json!({
                "kind": "mark",
                "atof_version": "0.1",
                "uuid": Uuid::now_v7(),
                "timestamp": "2026-07-28T00:00:00Z",
                "name": name
            }))
            .expect("valid event"),
        ),
        transform: None,
        injectors: Vec::new(),
        sanitizers: Vec::new(),
        subscribers: vec![subscriber],
        scope_stack: current_scope_stack(),
        publication_context: None,
        diagnostics: None,
        lineage: None,
        completion: None,
    }
}

fn gated_subscriber() -> (EventSubscriberFn, mpsc::Receiver<()>, mpsc::Sender<()>) {
    let (started_tx, started_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let release_rx = Mutex::new(release_rx);
    let subscriber: EventSubscriberFn = Arc::new(move |_event| {
        started_tx
            .send(())
            .expect("subscriber start receiver was dropped");
        release_rx
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("subscriber was not released within 2 seconds");
    });
    (subscriber, started_rx, release_tx)
}

fn capturing_subscriber() -> (
    EventSubscriberFn,
    mpsc::Receiver<MiddlewareContinuationContext>,
    mpsc::Sender<()>,
) {
    let (context_tx, context_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let release_rx = Mutex::new(release_rx);
    let subscriber: EventSubscriberFn = Arc::new(move |_event| {
        context_tx
            .send(MiddlewareContinuationContext::capture())
            .expect("continuation receiver was dropped");
        release_rx
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("subscriber was not released within 2 seconds");
    });
    (subscriber, context_rx, release_tx)
}

#[test]
fn flush_waits_for_publications_continued_on_another_thread() {
    type Continue = fn(&MiddlewareContinuationContext, &dyn Fn());
    let continuations: [Continue; 4] = [
        |context, publish| context.run_sync(publish),
        |context, publish| {
            context.sync_thread_binding(false);
            publish();
        },
        |context, publish| {
            tokio::runtime::Builder::new_current_thread()
                .build()
                .expect("current-thread runtime")
                .block_on(context.run(async { publish() }));
        },
        |context, publish| {
            tokio::runtime::Builder::new_current_thread()
                .build()
                .expect("current-thread runtime")
                .block_on(context.run(with_task_publication_context(None, async { publish() })));
        },
    ];
    let _lock = crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    for continue_on_thread in continuations {
        flush_subscribers().unwrap();
        let sender = dispatcher_sender().expect("dispatcher sender");
        let (outer_started_tx, outer_started_rx) = mpsc::channel();
        let (flush_queued_tx, flush_queued_rx) = mpsc::channel::<()>();
        let flush_queued_rx = Mutex::new(flush_queued_rx);
        let (child_started_tx, child_started_rx) = mpsc::channel();
        let (release_child_tx, release_child_rx) = mpsc::channel::<()>();
        let release_child_rx = Mutex::new(release_child_rx);
        let child_subscriber: EventSubscriberFn = Arc::new(move |_event| {
            child_started_tx
                .send(())
                .expect("child subscriber start receiver was dropped");
            release_child_rx
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .recv_timeout(std::time::Duration::from_secs(2))
                .expect("child subscriber was not released within 2 seconds");
        });
        let outer_subscriber: EventSubscriberFn = Arc::new(move |_event| {
            let context = MiddlewareContinuationContext::capture();
            outer_started_tx
                .send(())
                .expect("outer subscriber start receiver was dropped");
            flush_queued_rx
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .recv_timeout(std::time::Duration::from_secs(2))
                .expect("flush was not queued within 2 seconds");
            let child_subscriber = child_subscriber.clone();
            std::thread::spawn(move || {
                continue_on_thread(&context, &|| {
                    assert!(enqueue_dispatch_message(mark_delivery(
                        "child",
                        child_subscriber.clone()
                    )));
                });
            })
            .join()
            .expect("continuation thread panicked");
        });

        sender
            .send(mark_delivery("outer", outer_subscriber))
            .unwrap();
        outer_started_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("outer subscriber did not start within 2 seconds");
        let (flush_tx, flush_rx) = mpsc::channel();
        sender
            .send(DispatcherMessage::Flush {
                done: flush_tx,
                include_pending: true,
            })
            .unwrap();
        flush_queued_tx
            .send(())
            .expect("outer subscriber stopped waiting for the flush");
        child_started_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("continued publication was not delivered within 2 seconds");
        assert!(
            matches!(
                flush_rx.recv_timeout(std::time::Duration::from_millis(50)),
                Err(mpsc::RecvTimeoutError::Timeout)
            ),
            "flush must wait for a publication continued on another thread"
        );
        release_child_tx
            .send(())
            .expect("child subscriber release receiver was dropped");
        flush_rx
            .recv_timeout(std::time::Duration::from_secs(1))
            .expect("flush must complete after the continued publication");
    }
}

#[test]
fn flush_does_not_wait_for_later_publications_of_a_finished_continuation() {
    type Step = Box<dyn FnOnce() + Send>;
    type Continue = fn(MiddlewareContinuationContext, mpsc::Sender<()>, mpsc::Receiver<Step>);
    let continuations: [Continue; 2] = [
        |context, entered, steps| {
            context.run_sync(|| {
                entered
                    .send(())
                    .expect("continuation entry receiver was dropped");
                steps.into_iter().for_each(|step| step());
            });
        },
        |context, entered, steps| {
            tokio::runtime::Builder::new_current_thread()
                .build()
                .expect("current-thread runtime")
                .block_on(
                    context.run(with_async_publication_context(None, async move {
                        entered
                            .send(())
                            .expect("continuation entry receiver was dropped");
                        steps.into_iter().for_each(|step| step());
                    })),
                );
        },
    ];
    let _lock = crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    for continue_on_thread in continuations {
        flush_subscribers().unwrap();
        let sender = dispatcher_sender().expect("dispatcher sender");
        let (outer_subscriber, context_rx, release_outer_tx) = capturing_subscriber();
        sender
            .send(mark_delivery("outer", outer_subscriber))
            .unwrap();
        let context = context_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("outer subscriber did not capture its continuation within 2 seconds");
        let (entered_tx, entered_rx) = mpsc::channel();
        let (step_tx, step_rx) = mpsc::channel::<Step>();
        let continuation =
            std::thread::spawn(move || continue_on_thread(context, entered_tx, step_rx));
        let publish_in_continuation = |name: &'static str, subscriber: EventSubscriberFn| {
            let (published_tx, published_rx) = mpsc::channel();
            step_tx
                .send(Box::new(move || {
                    assert!(enqueue_dispatch_message(mark_delivery(name, subscriber)));
                    published_tx
                        .send(())
                        .expect("publication receiver was dropped");
                }))
                .expect("continuation thread stopped");
            published_rx
                .recv_timeout(std::time::Duration::from_secs(2))
                .expect("continuation did not publish within 2 seconds");
        };
        entered_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("continuation was not entered within 2 seconds");
        release_outer_tx
            .send(())
            .expect("outer subscriber release receiver was dropped");
        flush_subscribers().unwrap();
        let (first_subscriber, first_started_rx, release_first_tx) = gated_subscriber();
        let (second_subscriber, _second_started_rx, release_second_tx) = gated_subscriber();

        publish_in_continuation("first", first_subscriber);
        first_started_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("first continued publication did not start within 2 seconds");
        let (flush_tx, flush_rx) = mpsc::channel();
        sender
            .send(DispatcherMessage::Flush {
                done: flush_tx,
                include_pending: true,
            })
            .unwrap();
        publish_in_continuation("second", second_subscriber);
        release_first_tx
            .send(())
            .expect("first subscriber release receiver was dropped");

        let flush_result = flush_rx.recv_timeout(std::time::Duration::from_secs(1));
        release_second_tx
            .send(())
            .expect("second subscriber release receiver was dropped");
        drop(step_tx);
        continuation.join().expect("continuation thread panicked");
        flush_subscribers().unwrap();
        assert!(
            flush_result.is_ok(),
            "a continuation must not revive a publication that has finished"
        );
    }
}

#[test]
fn publication_context_scope_does_not_carry_a_thread_binding_to_another_thread() {
    let _lock = crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    flush_subscribers().unwrap();
    let sender = dispatcher_sender().expect("dispatcher sender");
    let (outer_subscriber, context_rx, release_outer_tx) = capturing_subscriber();
    sender
        .send(mark_delivery("outer", outer_subscriber))
        .unwrap();
    let context = context_rx
        .recv_timeout(std::time::Duration::from_secs(2))
        .expect("outer subscriber did not capture its continuation within 2 seconds");
    let (child_subscriber, _child_started_rx, release_child_tx) = gated_subscriber();
    let (resume_tx, resume_rx) = tokio::sync::oneshot::channel::<()>();
    let mut publication = Box::pin(with_task_publication_context(None, async move {
        resume_rx.await.expect("resume sender was dropped");
        assert!(enqueue_dispatch_message(mark_delivery(
            "child",
            child_subscriber
        )));
    }));
    let publication = std::thread::spawn(move || {
        context.run_sync(|| {
            assert!(
                publication
                    .as_mut()
                    .poll(&mut Context::from_waker(Waker::noop()))
                    .is_pending()
            );
        });
        publication
    })
    .join()
    .expect("continuation thread panicked");
    let (flush_tx, flush_rx) = mpsc::channel();
    sender
        .send(DispatcherMessage::Flush {
            done: flush_tx,
            include_pending: true,
        })
        .unwrap();
    resume_tx
        .send(())
        .expect("publication stopped waiting to resume");
    tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("current-thread runtime")
        .block_on(publication);
    release_outer_tx
        .send(())
        .expect("outer subscriber release receiver was dropped");

    let flush_result = flush_rx.recv_timeout(std::time::Duration::from_secs(1));
    release_child_tx
        .send(())
        .expect("child subscriber release receiver was dropped");
    flush_subscribers().unwrap();
    assert!(
        flush_result.is_ok(),
        "a publication context scope must not carry a thread binding to another thread"
    );
}

#[test]
fn cancelled_async_publication_discards_what_it_buffered() {
    let _lock = crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    flush_subscribers().unwrap();
    let sender = dispatcher_sender().expect("dispatcher sender");
    let (outer_subscriber, context_rx, release_outer_tx) = capturing_subscriber();
    sender
        .send(mark_delivery("outer", outer_subscriber))
        .unwrap();
    let context = context_rx
        .recv_timeout(std::time::Duration::from_secs(2))
        .expect("outer subscriber did not capture its continuation within 2 seconds");
    let (flush_tx, flush_rx) = mpsc::channel();
    sender
        .send(DispatcherMessage::Flush {
            done: flush_tx,
            include_pending: true,
        })
        .unwrap();
    let (delivered_tx, delivered_rx) = mpsc::channel();
    let child_subscriber: EventSubscriberFn = Arc::new(move |event| {
        delivered_tx
            .send(event.name().to_owned())
            .expect("delivery receiver was dropped");
    });
    let (retained_tx, retained_rx) = mpsc::channel();
    let (cancel_tx, cancel_rx) = mpsc::channel::<()>();

    let publication = std::thread::spawn(move || {
        let mut publication = Box::pin(context.run(with_async_publication_context(
            register_async_publication(),
            async move {
                assert!(enqueue_dispatch_message(mark_delivery(
                    "child",
                    child_subscriber
                )));
                retained_tx
                    .send(MiddlewareContinuationContext::capture())
                    .expect("retained continuation receiver was dropped");
                std::future::pending::<()>().await;
            },
        )));
        assert!(
            publication
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        );
        cancel_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("publication was not cancelled within 2 seconds");
        drop(publication);
    });
    let retained = retained_rx
        .recv_timeout(std::time::Duration::from_secs(2))
        .expect("publication did not capture its continuation within 2 seconds");
    release_outer_tx
        .send(())
        .expect("outer subscriber release receiver was dropped");
    let flush_before_cancel = flush_rx.recv_timeout(std::time::Duration::from_millis(50));
    cancel_tx
        .send(())
        .expect("publication thread stopped before it was cancelled");
    publication.join().expect("publication thread panicked");

    let flush_result = flush_rx.recv_timeout(std::time::Duration::from_secs(1));
    let delivered = delivered_rx.recv_timeout(std::time::Duration::from_secs(1));
    drop(retained);
    flush_subscribers().unwrap();
    assert!(
        matches!(flush_before_cancel, Err(mpsc::RecvTimeoutError::Timeout)),
        "flush must wait for the buffered publication"
    );
    assert!(
        flush_result.is_ok(),
        "a continuation retained from a cancelled publication must not keep a flush waiting"
    );
    assert_eq!(
        delivered,
        Err(mpsc::RecvTimeoutError::Disconnected),
        "a cancelled publication must discard what it buffered"
    );
}

#[test]
fn task_with_captured_publication_buffer_precedes_already_queued_delivery() {
    let _lock = crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    flush_subscribers().unwrap();
    let sender = dispatcher_sender().expect("dispatcher sender");
    let (delivered_tx, delivered_rx) = mpsc::channel();
    let subscriber: EventSubscriberFn = Arc::new(move |event| {
        delivered_tx
            .send(event.name().to_owned())
            .expect("delivery receiver was dropped");
    });
    let publication = register_async_publication().expect("publication barrier");
    assert!(enqueue_dispatch_message(mark_delivery(
        "later",
        subscriber.clone()
    )));

    futures::executor::block_on(with_async_publication_context(
        Some(publication),
        async move {
            let buffer = capture_nested_publication_buffer();
            std::thread::spawn(move || {
                futures::executor::block_on(with_task_nested_publication_buffer(
                    buffer,
                    async move {
                        assert!(enqueue_dispatch_message(mark_delivery(
                            "foreign", subscriber
                        )));
                    },
                ));
            })
            .join()
            .expect("foreign task thread panicked");
        },
    ));
    let (flush_tx, flush_rx) = mpsc::channel();
    sender
        .send(DispatcherMessage::Flush {
            done: flush_tx,
            include_pending: true,
        })
        .unwrap();
    let flush_result = flush_rx.recv_timeout(std::time::Duration::from_secs(1));
    let delivered = delivered_rx.try_iter().collect::<Vec<_>>();

    assert!(
        flush_result.is_ok(),
        "the capturing publication must release its barrier when it completes"
    );
    assert_eq!(
        delivered,
        ["foreign", "later"],
        "a task with a captured buffer must publish at the capturing publication's position"
    );
}

#[test]
fn nested_async_publication_publishes_through_the_enclosing_buffer() {
    let _lock = crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    flush_subscribers().unwrap();
    let sender = dispatcher_sender().expect("dispatcher sender");
    let (delivered_tx, delivered_rx) = mpsc::channel();
    let subscriber: EventSubscriberFn = Arc::new(move |event| {
        delivered_tx
            .send(event.name().to_owned())
            .expect("delivery receiver was dropped");
    });
    let outer = register_async_publication().expect("outer publication barrier");
    assert!(enqueue_dispatch_message(mark_delivery(
        "later",
        subscriber.clone()
    )));
    let inner = register_async_publication().expect("inner publication barrier");

    futures::executor::block_on(with_async_publication_context(Some(outer), async move {
        with_async_publication_context(Some(inner), async {
            assert!(enqueue_dispatch_message(mark_delivery(
                "inner",
                subscriber.clone()
            )));
        })
        .await;
        assert!(enqueue_dispatch_message(mark_delivery("outer", subscriber)));
    }));
    let (flush_tx, flush_rx) = mpsc::channel();
    sender
        .send(DispatcherMessage::Flush {
            done: flush_tx,
            include_pending: true,
        })
        .unwrap();
    let flush_result = flush_rx.recv_timeout(std::time::Duration::from_secs(1));
    let delivered = delivered_rx.try_iter().collect::<Vec<_>>();

    assert!(
        flush_result.is_ok(),
        "a nested async publication must release its own barrier when it completes"
    );
    assert_eq!(
        delivered,
        ["inner", "outer", "later"],
        "a nested async publication must publish at the enclosing publication's position"
    );
}

#[test]
fn continuation_does_not_retain_the_publication_it_continues() {
    let _lock = crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    flush_subscribers().unwrap();
    let (callback_tx, callback_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let release_rx = Mutex::new(release_rx);
    let subscriber: EventSubscriberFn = Arc::new(move |_event| {
        callback_tx
            .send((
                MiddlewareContinuationContext::capture(),
                retain_current_publication().is_some(),
            ))
            .expect("callback receiver was dropped");
        release_rx
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("subscriber was not released within 2 seconds");
    });
    dispatcher_sender()
        .expect("dispatcher sender")
        .send(mark_delivery("outer", subscriber))
        .unwrap();
    let (context, retained_by_callback) = callback_rx
        .recv_timeout(std::time::Duration::from_secs(2))
        .expect("subscriber did not run within 2 seconds");

    let retained_by_continuation =
        std::thread::spawn(move || context.run_sync(|| retain_current_publication().is_some()))
            .join()
            .expect("continuation thread panicked");

    release_tx
        .send(())
        .expect("subscriber release receiver was dropped");
    flush_subscribers().unwrap();
    assert!(
        retained_by_callback,
        "a dispatcher callback must be able to retain its publication"
    );
    assert!(
        !retained_by_continuation,
        "a continuation on another thread must not retain the publication"
    );
}

#[test]
fn continued_flush_skips_pending_publications_only_while_its_own_is_in_flight() {
    type QueueFlush = fn(&MiddlewareContinuationContext, mpsc::Sender<()>);
    fn spawn_flush(
        context: MiddlewareContinuationContext,
        queue_flush: QueueFlush,
    ) -> (std::thread::JoinHandle<()>, mpsc::Receiver<()>) {
        let (started_tx, started_rx) = mpsc::channel();
        let (flushed_tx, flushed_rx) = mpsc::channel();
        let thread = std::thread::spawn(move || {
            queue_flush(&context, started_tx);
            flushed_tx.send(()).unwrap();
        });
        started_rx
            .recv_timeout(std::time::Duration::from_secs(1))
            .expect("flush was not queued within 1 second");
        (thread, flushed_rx)
    }
    let continued: QueueFlush = |context, started| {
        context.run_sync(|| {
            flush_subscribers_with_started_signal(started).expect("continued flush");
        });
    };
    let unbound: [QueueFlush; 2] = [
        |context, started| {
            context.run_sync(|| {
                MiddlewareContinuationContext::from_scope_stack(create_scope_stack()).run_sync(
                    || {
                        flush_subscribers_with_started_signal(started)
                            .expect("flush without a publication");
                    },
                );
            });
        },
        |context, started| {
            context.run_sync(|| {
                tokio::runtime::Builder::new_current_thread()
                    .build()
                    .expect("current-thread runtime")
                    .block_on(
                        MiddlewareContinuationContext::from_scope_stack(create_scope_stack()).run(
                            async {
                                flush_subscribers_with_started_signal(started)
                                    .expect("flush without a publication");
                            },
                        ),
                    );
            });
        },
    ];
    let _lock = crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    flush_subscribers().unwrap();
    let pending = register_pending_publication().expect("pending publication");
    let independent = register_pending_publication().expect("independent pending publication");
    let (context_tx, context_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let owner = std::thread::spawn(move || {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("current-thread runtime")
            .block_on(with_pending_publication(Some(pending), async move {
                context_tx
                    .send(MiddlewareContinuationContext::capture())
                    .unwrap();
                let _ = release_rx.recv();
            }));
    });
    let context = context_rx
        .recv_timeout(std::time::Duration::from_secs(1))
        .expect("pending publication did not capture its continuation");

    let (thread, flushed_rx) = spawn_flush(context.clone(), continued);
    flushed_rx
        .recv_timeout(std::time::Duration::from_secs(1))
        .expect("a continued flush must not wait on pending publications");
    thread.join().unwrap();

    let unbound = unbound.map(|queue_flush| spawn_flush(context.clone(), queue_flush));
    for (_, flushed_rx) in &unbound {
        assert!(
            matches!(
                flushed_rx.recv_timeout(std::time::Duration::from_millis(50)),
                Err(mpsc::RecvTimeoutError::Timeout)
            ),
            "a continuation without a publication must not inherit the outer one"
        );
    }

    release_tx.send(()).unwrap();
    owner.join().unwrap();
    drop(independent);
    for (thread, flushed_rx) in unbound {
        flushed_rx
            .recv_timeout(std::time::Duration::from_secs(1))
            .expect("the flush must complete after the pending publications");
        thread.join().unwrap();
    }
    flush_subscribers().unwrap();
    let later = register_pending_publication().expect("later pending publication");
    let (thread, flushed_rx) = spawn_flush(context, continued);
    assert!(
        matches!(
            flushed_rx.recv_timeout(std::time::Duration::from_millis(50)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ),
        "a finished pending publication must not exempt a continued flush"
    );
    drop(later);
    flushed_rx
        .recv_timeout(std::time::Duration::from_secs(1))
        .expect("the continued flush must complete after the later pending publication");
    thread.join().unwrap();
}

#[test]
fn detached_publications_share_one_background_executor_thread() {
    let _lock = crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let (started_tx, started_rx) = mpsc::channel();
    let (release_tx, release_rx) = tokio::sync::watch::channel(false);
    for _ in 0..32 {
        let started_tx = started_tx.clone();
        let mut release_rx = release_rx.clone();
        assert!(spawn_background_publication(async move {
            started_tx.send(std::thread::current().id()).unwrap();
            while !*release_rx.borrow() {
                release_rx.changed().await.unwrap();
            }
        }));
    }
    drop(started_tx);
    let threads = (0..32)
        .map(|_| {
            started_rx
                .recv_timeout(std::time::Duration::from_secs(2))
                .expect("background publication should start")
        })
        .collect::<std::collections::HashSet<_>>();
    assert_eq!(
        threads.len(),
        1,
        "detached publications must not allocate one OS thread per future"
    );
    release_tx.send(true).unwrap();
}

#[test]
fn event_metadata_injection_applies_to_every_canonical_event_record() {
    let _lock = crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let invocations = Arc::new(AtomicUsize::new(0));
    let injector: EventMetadataInjectorFn = {
        let invocations = Arc::clone(&invocations);
        Arc::new(move |event| {
            invocations.fetch_add(1, Ordering::SeqCst);
            let marker = match event.as_ref() {
                Event::Scope(scope) => {
                    assert_eq!(event.category(), Some(&scope.category));
                    match scope.scope_category {
                        ScopeCategory::Start => "scope_start",
                        ScopeCategory::End => "scope_end",
                    }
                }
                Event::Mark(_) => {
                    assert_eq!(event.category(), None);
                    "mark"
                }
            };
            assert!(!event.name().is_empty());
            assert_eq!(event.data(), Some(&serde_json::json!({"readable": true})));
            assert_eq!(
                event
                    .metadata()
                    .and_then(|metadata| metadata.get("nv.test.existing")),
                Some(&serde_json::json!("original"))
            );
            Box::pin(async move {
                Ok(BTreeMap::from([(
                    "nv.test.injector.global".to_string(),
                    serde_json::json!(marker),
                )]))
            })
        })
    };
    let injectors = vec![RegistryRecord::new("all-events", 0, injector)];
    let scope_types = [
        ScopeType::Agent,
        ScopeType::Function,
        ScopeType::Tool,
        ScopeType::Llm,
        ScopeType::Retriever,
        ScopeType::Embedder,
        ScopeType::Reranker,
        ScopeType::Guardrail,
        ScopeType::Evaluator,
        ScopeType::Custom,
        ScopeType::Unknown,
    ];

    for scope_type in scope_types {
        for (phase, expected_marker) in [
            (ScopeCategory::Start, "scope_start"),
            (ScopeCategory::End, "scope_end"),
        ] {
            let event = Event::Scope(ScopeEvent::new(
                BaseEvent::builder()
                    .name(format!("{}-{expected_marker}", scope_type.as_str()))
                    .data(serde_json::json!({"readable": true}))
                    .metadata(serde_json::json!({"nv.test.existing": "original"}))
                    .build(),
                phase,
                Vec::new(),
                EventCategory::from(scope_type),
                None,
            ));
            let (published, nested) =
                sanitize_event_snapshot(event, None, injectors.clone(), Vec::new(), None);
            let published = published.expect("metadata injection must preserve the Scope Event");

            assert_eq!(published.kind(), "scope");
            assert_eq!(published.scope_category(), Some(phase));
            assert_eq!(
                published.category().map(EventCategory::as_str),
                Some(scope_type.as_str())
            );
            assert_eq!(
                published
                    .metadata()
                    .and_then(|metadata| metadata.get("nv.test.injector.global")),
                Some(&serde_json::json!(expected_marker))
            );
            assert_eq!(
                published
                    .metadata()
                    .and_then(|metadata| metadata.get("nv.test.existing")),
                Some(&serde_json::json!("original"))
            );
            assert!(nested.is_empty());
        }
    }

    let mark = Event::Mark(MarkEvent::new(
        BaseEvent::builder()
            .name("mark")
            .data(serde_json::json!({"readable": true}))
            .metadata(serde_json::json!({"nv.test.existing": "original"}))
            .build(),
        None,
        None,
    ));
    let (published, nested) = sanitize_event_snapshot(mark, None, injectors, Vec::new(), None);
    let published = published.expect("metadata injection must preserve the Mark Event");

    assert_eq!(published.kind(), "mark");
    assert_eq!(
        published
            .metadata()
            .and_then(|metadata| metadata.get("nv.test.injector.global")),
        Some(&serde_json::json!("mark"))
    );
    assert_eq!(
        published
            .metadata()
            .and_then(|metadata| metadata.get("nv.test.existing")),
        Some(&serde_json::json!("original"))
    );
    assert!(nested.is_empty());
    assert_eq!(invocations.load(Ordering::SeqCst), 23);
}

#[test]
fn failing_event_metadata_injector_preserves_scope_and_mark_events() {
    let injector: EventMetadataInjectorFn = Arc::new(|_| {
        Box::pin(async { Err(FlowError::Internal("expected injector failure".into())) })
    });
    let injectors = vec![RegistryRecord::new("failure", 0, injector)];
    let events = [
        Event::Scope(ScopeEvent::new(
            BaseEvent::builder().name("scope").build(),
            ScopeCategory::Start,
            Vec::new(),
            EventCategory::agent(),
            None,
        )),
        Event::Mark(MarkEvent::new(
            BaseEvent::builder().name("mark").build(),
            None,
            None,
        )),
    ];

    for event in events {
        let (published, nested) =
            sanitize_event_snapshot(event.clone(), None, injectors.clone(), Vec::new(), None);

        assert_eq!(published, Some(event));
        assert!(nested.is_empty());
    }
}
#[test]
fn sanitizer_runtime_failure_clears_untransformed_event_fields() {
    let _lock = crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let event: crate::api::event::Event = serde_json::from_value(serde_json::json!({
        "kind": "mark",
        "atof_version": "0.1",
        "uuid": "019c1df6-4a57-7000-8000-000000000008",
        "timestamp": "2026-07-28T00:00:00Z",
        "name": "fail-closed-runtime",
        "data": {"secret": true},
        "metadata": {"secret": true}
    }))
    .expect("valid event");
    let sanitizer: EventSanitizeFn = Arc::new(|_, _| {
        Box::pin(async {
            panic!("the unavailable sanitizer runtime must not invoke middleware");
        })
    });

    set_sanitizer_runtime_failure_for_test(Some("injected runtime failure"));
    let (published, nested) = sanitize_event_snapshot(
        event.clone(),
        None,
        Vec::new(),
        vec![RegistryRecord::new("unreachable", 0, sanitizer)],
        None,
    );
    set_sanitizer_runtime_failure_for_test(None);

    let published = published.expect("sanitizer runtime failure still publishes the event shell");
    assert_eq!(published.name(), event.name());
    assert_eq!(published.data(), None);
    assert_eq!(published.metadata(), None);
    assert!(nested.is_empty());
}

#[test]
fn synchronous_transform_panics_drop_only_the_current_event() {
    let _lock = crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let event: crate::api::event::Event = serde_json::from_value(serde_json::json!({
        "kind": "mark",
        "atof_version": "0.1",
        "uuid": "019c1df6-4a57-7000-8000-000000000015",
        "timestamp": "2026-07-28T00:00:00Z",
        "name": "synchronous-transform-panic"
    }))
    .expect("valid event");
    let context = dispatch_test_context();
    let diagnostics = DispatchDiagnostics::new(&context);
    let transform: super::EventTransformFn =
        Box::new(|_| panic!("transform panicked before returning its future"));

    let (published, nested) = sanitize_event_snapshot_with_diagnostics(
        event.clone(),
        Some(transform),
        Vec::new(),
        Vec::new(),
        None,
        Some(&diagnostics),
    );

    assert!(published.is_none());
    assert!(nested.is_empty());
    let (healthy, _) = sanitize_event_snapshot_with_diagnostics(
        event.clone(),
        None,
        Vec::new(),
        Vec::new(),
        None,
        Some(&diagnostics),
    );
    assert_eq!(healthy, Some(event));
    let snapshot = context
        .snapshot(&Default::default())
        .unwrap()
        .to_snapshot()
        .unwrap();
    assert_eq!(snapshot.events.len(), 1);
    let event = &snapshot.events[0];
    assert_eq!(event.code(), "event_dispatch.transform_failed");
    assert_eq!(
        event.classification.failure_class(),
        Some("execution_failed")
    );
    assert_eq!(
        event.message(),
        Some("Required event transform panicked and the event was dropped")
    );
}

#[test]
fn transforms_preserve_the_captured_propagation_root() {
    let root_uuid = Uuid::now_v7();
    let parent_uuid = Uuid::now_v7();
    let event = Event::Mark(MarkEvent::new(
        BaseEvent::builder()
            .name("transformed-propagation-root")
            .propagation_root_uuid(root_uuid)
            .propagation_parent_uuid(parent_uuid)
            .build(),
        None,
        None,
    ));
    let transform: super::EventTransformFn = Box::new(|_| {
        Box::pin(async {
            Event::Mark(MarkEvent::new(
                BaseEvent::builder().name("replacement-event").build(),
                None,
                None,
            ))
        })
    });

    let (published, nested) =
        sanitize_event_snapshot(event, Some(transform), Vec::new(), Vec::new(), None);

    let published = published.unwrap();
    assert_eq!(published.propagation_root_uuid(), Some(root_uuid));
    assert_eq!(published.propagation_parent_uuid(), Some(parent_uuid));
    assert!(nested.is_empty());
}

#[test]
fn middleware_stages_share_a_runtime_only_within_one_event() {
    let _lock = crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let runtimes = Arc::new(Mutex::new(Vec::new()));
    for context in ["first", "second"] {
        let event = Event::Mark(MarkEvent::new(
            BaseEvent::builder().name(context).build(),
            None,
            None,
        ));
        let (cancelled_tx, mut cancelled_rx) = tokio::sync::oneshot::channel::<()>();
        let observed = Arc::clone(&runtimes);
        let transform: super::EventTransformFn = Box::new(move |event| {
            Box::pin(async move {
                assert_eq!(publication_context::<String>().unwrap().as_str(), context);
                observed
                    .lock()
                    .unwrap()
                    .push(tokio::runtime::Handle::current().id());
                tokio::spawn(async move {
                    let _cancelled_tx = cancelled_tx;
                    std::future::pending::<()>().await;
                });
                event
            })
        });
        let observed = Arc::clone(&runtimes);
        let injector: EventMetadataInjectorFn = Arc::new(move |_| {
            let observed = Arc::clone(&observed);
            Box::pin(async move {
                assert_eq!(publication_context::<String>().unwrap().as_str(), context);
                observed
                    .lock()
                    .unwrap()
                    .push(tokio::runtime::Handle::current().id());
                tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                Ok(BTreeMap::from([(
                    "nv.test.context".into(),
                    serde_json::json!(context),
                )]))
            })
        });
        let observed = Arc::clone(&runtimes);
        let sanitizer: EventSanitizeFn = Arc::new(move |event, fields| {
            let observed = Arc::clone(&observed);
            Box::pin(async move {
                assert_eq!(publication_context::<String>().unwrap().as_str(), context);
                assert_eq!(event.metadata().unwrap()["nv.test.context"], context);
                observed
                    .lock()
                    .unwrap()
                    .push(tokio::runtime::Handle::current().id());
                Ok(fields)
            })
        });
        let (published, nested) = sanitize_event_snapshot(
            event,
            Some(transform),
            vec![RegistryRecord::new("runtime-injector", 0, injector)],
            vec![RegistryRecord::new("runtime-sanitizer", 0, sanitizer)],
            Some(Arc::new(context.to_string())),
        );
        assert!(published.is_some());
        assert!(nested.is_empty());
        assert!(matches!(
            cancelled_rx.try_recv(),
            Err(tokio::sync::oneshot::error::TryRecvError::Closed)
        ));
    }
    let runtimes = runtimes.lock().unwrap();
    assert_eq!(runtimes.len(), 6);
    assert_eq!(runtimes[0], runtimes[1]);
    assert_eq!(runtimes[1], runtimes[2]);
    assert_eq!(runtimes[3], runtimes[4]);
    assert_eq!(runtimes[4], runtimes[5]);
    assert_ne!(runtimes[0], runtimes[3]);
}

#[test]
fn panicking_transform_cancels_its_detached_tasks() {
    let event = Event::Mark(MarkEvent::new(
        BaseEvent::builder().name("panicking-transform").build(),
        None,
        None,
    ));
    let (cancelled_tx, mut cancelled_rx) = tokio::sync::oneshot::channel::<()>();
    let transform: super::EventTransformFn = Box::new(move |_| {
        Box::pin(async move {
            tokio::spawn(async move {
                let _cancelled_tx = cancelled_tx;
                std::future::pending::<()>().await;
            });
            panic!("transform failed");
        })
    });
    let (published, nested) =
        sanitize_event_snapshot(event, Some(transform), Vec::new(), Vec::new(), None);
    assert!(published.is_none());
    assert!(nested.is_empty());
    assert!(matches!(
        cancelled_rx.try_recv(),
        Err(tokio::sync::oneshot::error::TryRecvError::Closed)
    ));
}

#[test]
fn detached_blocking_sanitizer_work_does_not_stall_publication() {
    let event: crate::api::event::Event = serde_json::from_value(serde_json::json!({
        "kind": "mark",
        "atof_version": "0.1",
        "uuid": "019c1df6-4a57-7000-8000-000000000016",
        "timestamp": "2026-07-28T00:00:00Z",
        "name": "detached-blocking-work"
    }))
    .expect("valid event");
    let (release_tx, release_rx) = mpsc::channel();
    let release_rx = Arc::new(Mutex::new(Some(release_rx)));
    let sanitizer: EventSanitizeFn = Arc::new(move |_, fields| {
        let release_rx = release_rx.lock().unwrap().take().unwrap();
        Box::pin(async move {
            tokio::task::spawn_blocking(move || {
                let _ = release_rx.recv();
            });
            Ok(fields)
        })
    });

    let (completed_tx, completed_rx) = mpsc::channel();
    let publication = std::thread::spawn(move || {
        let result = sanitize_event_snapshot(
            event,
            None,
            Vec::new(),
            vec![RegistryRecord::new("detached-blocking", 0, sanitizer)],
            None,
        );
        completed_tx.send(result).unwrap();
    });
    let result = completed_rx.recv_timeout(std::time::Duration::from_secs(1));
    let _ = release_tx.send(());
    publication.join().unwrap();

    let (published, nested) =
        result.expect("detached blocking work must not stall the subscriber dispatcher");
    assert!(published.is_some());
    assert!(nested.is_empty());
}

#[test]
fn sanitizer_spawned_tasks_inherit_the_binding_publication_context() {
    let _lock = crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let event: crate::api::event::Event = serde_json::from_value(serde_json::json!({
        "kind": "mark",
        "atof_version": "0.1",
        "uuid": "019c1df6-4a57-7000-8000-000000000012",
        "timestamp": "2026-07-28T00:00:00Z",
        "name": "spawned-publication-context"
    }))
    .expect("valid event");
    let (observed_tx, observed_rx) = mpsc::channel();
    let sanitizer: EventSanitizeFn = Arc::new(move |_, fields| {
        let observed_tx = observed_tx.clone();
        Box::pin(async move {
            tokio::spawn(async move {
                observed_tx
                    .send(publication_context::<String>().map(|value| value.as_str().to_string()))
                    .unwrap();
            })
            .await
            .unwrap();
            Ok(fields)
        })
    });

    let (published, nested) = sanitize_event_snapshot(
        event.clone(),
        None,
        Vec::new(),
        vec![RegistryRecord::new("spawned-context", 0, sanitizer)],
        Some(Arc::new("binding-context".to_string())),
    );

    assert_eq!(published, Some(event));
    assert!(nested.is_empty());
    assert_eq!(
        observed_rx.recv().unwrap().as_deref(),
        Some("binding-context")
    );
}

#[test]
fn detached_sanitizer_tasks_cannot_inherit_a_later_publication_context() {
    let _lock = crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let first_event: crate::api::event::Event = serde_json::from_value(serde_json::json!({
        "kind": "mark",
        "atof_version": "0.1",
        "uuid": "019c1df6-4a57-7000-8000-000000000013",
        "timestamp": "2026-07-28T00:00:00Z",
        "name": "detached-publication-context"
    }))
    .expect("valid event");
    let second_event: crate::api::event::Event = serde_json::from_value(serde_json::json!({
        "kind": "mark",
        "atof_version": "0.1",
        "uuid": "019c1df6-4a57-7000-8000-000000000014",
        "timestamp": "2026-07-28T00:00:00Z",
        "name": "later-publication-context"
    }))
    .expect("valid event");
    let (release_tx, release_rx) = tokio::sync::oneshot::channel();
    let release_rx = Arc::new(Mutex::new(Some(release_rx)));
    let (observed_tx, observed_rx) = mpsc::channel();
    let first_sanitizer: EventSanitizeFn = Arc::new(move |_, fields| {
        let release_rx = release_rx.lock().unwrap().take().unwrap();
        let observed_tx = observed_tx.clone();
        Box::pin(async move {
            tokio::spawn(async move {
                let _ = release_rx.await;
                observed_tx
                    .send(publication_context::<String>().map(|value| value.as_str().to_string()))
                    .unwrap();
                let (done, _ignored) = mpsc::channel();
                enqueue_dispatch_message(DispatcherMessage::Flush {
                    done,
                    include_pending: true,
                });
            });
            Ok(fields)
        })
    });

    let (published, nested) = sanitize_event_snapshot(
        first_event.clone(),
        None,
        Vec::new(),
        vec![RegistryRecord::new("detached-context", 0, first_sanitizer)],
        Some(Arc::new("first-context".to_string())),
    );
    assert_eq!(published, Some(first_event));
    assert!(nested.is_empty());

    let release_tx = Arc::new(Mutex::new(Some(release_tx)));
    let second_sanitizer: EventSanitizeFn = Arc::new(move |_, fields| {
        let release_tx = release_tx.lock().unwrap().take().unwrap();
        Box::pin(async move {
            let _ = release_tx.send(());
            tokio::task::yield_now().await;
            tokio::task::yield_now().await;
            Ok(fields)
        })
    });
    let (published, nested) = sanitize_event_snapshot(
        second_event.clone(),
        None,
        Vec::new(),
        vec![RegistryRecord::new("later-context", 0, second_sanitizer)],
        Some(Arc::new("second-context".to_string())),
    );

    assert_eq!(published, Some(second_event));
    assert!(nested.is_empty());
    assert!(matches!(
        observed_rx.try_recv(),
        Err(mpsc::TryRecvError::Empty | mpsc::TryRecvError::Disconnected)
    ));
}
