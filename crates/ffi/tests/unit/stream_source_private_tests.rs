// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

unsafe extern "C" fn read_eof(_: *mut c_void, _: *mut *mut c_char) -> i32 {
    0
}

#[test]
fn managed_cancellation_prevents_selecting_a_late_foreign_read_error() {
    for cancel in [false, true] {
        let callbacks = Arc::new(crate::callable::StreamCallbackState::default());
        let pending = tokio_runtime()
            .spawn(async { Err(FlowError::Internal("provider read cancelled".into())) });
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while !pending.is_finished() {
            assert!(
                std::time::Instant::now() < deadline,
                "read did not complete"
            );
            std::thread::yield_now();
        }
        let mut source = ForeignSource {
            state: Arc::new(ForeignState {
                context: MiddlewareContinuationContext::from_scope_stack(Default::default()),
                read: read_eof,
                cancel: None,
                close: None,
                data: std::ptr::null_mut(),
                free: None,
                cancelled: AtomicBool::new(false),
                closed: OnceLock::new(),
            }),
            stream_state: Some(callbacks.clone()),
            pending: Some(pending),
            done: false,
        };
        let (_, receiver) = tokio::sync::mpsc::channel(1);
        let mut stream = crate::api::FfiStream {
            pending: std::sync::Mutex::new(None),
            receiver: tokio::sync::Mutex::new(receiver),
            cancel: tokio::sync::watch::channel(false).0,
            closed: tokio::sync::watch::channel(Some(
                nemo_relay_runtime::api::runtime::LlmStreamCloseOutcome {
                    cleanup: Ok(()),
                    finalizer: Ok(()),
                },
            ))
            .1,
            callbacks,
            close_result: tokio::sync::Mutex::new(None),
        };
        if cancel {
            unsafe { crate::api::nemo_relay_stream_cancel(&mut stream) };
        }

        let mut context = Context::from_waker(std::task::Waker::noop());
        let result = Pin::new(&mut source).poll_next(&mut context);
        if cancel {
            assert!(
                result.is_pending(),
                "read error selected after managed cancellation"
            );
        } else {
            assert!(
                matches!(result, Poll::Ready(Some(Err(error))) if error.to_string().contains("provider read cancelled"))
            );
        }
        tokio_runtime()
            .block_on(Pin::new(&mut source).close())
            .unwrap();
    }
}

#[test]
fn foreign_source_retains_managed_state_until_cleanup() {
    let callbacks = Arc::new(crate::callable::StreamCallbackState::default());
    let owner = Arc::downgrade(&callbacks);
    let source = tokio_runtime().block_on(STREAM_CALLBACK_STATE.scope(callbacks, async {
        unsafe {
            nemo_relay_stream_source_create(Some(read_eof), None, None, std::ptr::null_mut(), None)
        }
    }));
    assert!(!source.is_null());
    assert!(
        owner.upgrade().is_some(),
        "source lost its managed cancellation state"
    );
    unsafe {
        assert_eq!(nemo_relay_stream_source_close(source), NemoRelayStatus::Ok);
        nemo_relay_stream_source_free(source);
    }
    assert!(
        owner.upgrade().is_none(),
        "closed source retained the managed state"
    );
}
