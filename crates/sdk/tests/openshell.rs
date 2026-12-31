// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Applications register OpenShell checks through the public SDK namespace.

use nemo_relay::{
    FlowError,
    openshell::{
        HookCheck, HookDecision, HookInput, HookOutcome, deregister_check, register_check,
    },
};
use std::sync::Arc;

struct Registration(&'static str);

impl Drop for Registration {
    fn drop(&mut self) {
        let _ = deregister_check(self.0);
    }
}

#[test]
fn public_hook_registration_is_available_without_the_listener_feature() {
    const NAME: &str = "sdk-openshell-registration-only";
    let ownership = Arc::new(());
    let released = Arc::downgrade(&ownership);
    let callback: HookCheck = Arc::new(move |input: HookInput| {
        let ownership = ownership.clone();
        Box::pin(async move {
            let _ownership = ownership;
            Ok(HookOutcome {
                decision: HookDecision::Allow,
                state: input.state,
            })
        })
    });
    assert!(matches!(
        register_check(" ", callback.clone()),
        Err(FlowError::InvalidArgument(_))
    ));
    register_check(NAME, callback.clone()).unwrap();
    let _registration = Registration(NAME);
    assert!(matches!(
        register_check(NAME, callback.clone()),
        Err(FlowError::AlreadyExists(_))
    ));
    drop(callback);
    assert!(released.upgrade().is_some());
    assert!(deregister_check(NAME).unwrap());
    assert!(released.upgrade().is_none());
    assert!(!deregister_check(NAME).unwrap());
}

#[cfg(feature = "openshell-middleware")]
mod listener {
    use super::*;
    use nemo_relay::openshell::{Config, Hook, HookEvent, RequestCheck, Service, start};
    use serde_json::Value as Json;
    use std::{path::PathBuf, process::Command, sync::Mutex};

    fn inspecting_check(inputs: Arc<Mutex<Vec<HookInput>>>, ownership: Arc<()>) -> HookCheck {
        Arc::new(move |input| {
            let inputs = inputs.clone();
            let ownership = ownership.clone();
            Box::pin(async move {
                let _ownership = ownership;
                inputs.lock().unwrap().push(input.clone());
                let decision = match input.event {
                    HookEvent::HttpHead { .. } => HookDecision::InspectBody,
                    HookEvent::HttpBody { data, .. } => {
                        let body: Json = serde_json::from_slice(&data).unwrap();
                        assert_eq!(body["model"], "fixture-model");
                        assert_eq!(body["input"], "fixture input");
                        HookDecision::Allow
                    }
                    _ => HookDecision::Allow,
                };
                Ok(HookOutcome {
                    decision,
                    state: vec![42],
                })
            })
        })
    }

    async fn exchange(service: &Service, scenario: &'static str) {
        let executable = std::env::var_os("NEMO_RELAY_TEST_OPENSHELL_HOOK_CLIENT")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("../../target/debug")
                    .join(format!(
                        "nemo-relay-openshell-hook-client{}",
                        std::env::consts::EXE_SUFFIX
                    ))
            });
        let endpoint = format!("http://{}", service.address());
        let output = tokio::task::spawn_blocking(move || {
            Command::new(executable)
                .args(["--endpoint", &endpoint, "--scenario", scenario])
                .output()
        })
        .await
        .unwrap()
        .expect("build the repository's OpenShell hook-client fixture before running this test");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let result: Json = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(result["scenario"], scenario);
        assert_eq!(result["action"], scenario);
        assert!(result["grpc_code"].is_null());
        assert!(result["replacement"].is_null());
    }

    #[tokio::test]
    async fn selected_callbacks_survive_deregistration_and_listener_restarts_use_current_selection()
    {
        const NAME: &str = "sdk-openshell-selected-callback";
        let config = Config {
            http_request: Some(RequestCheck::Named(NAME.into())),
            ..Default::default()
        };
        let bind = "127.0.0.1:0".parse().unwrap();
        assert!(matches!(
            start(bind, config.clone()).await,
            Err(FlowError::InvalidArgument(message)) if message.contains(NAME)
        ));
        let inputs = Arc::new(Mutex::new(Vec::new()));
        let ownership = Arc::new(());
        let released = Arc::downgrade(&ownership);
        register_check(NAME, inspecting_check(inputs.clone(), ownership)).unwrap();
        let _registration = Registration(NAME);
        let selected: Service = start(bind, config.clone()).await.unwrap();
        let address = selected.address();
        assert_ne!(address.port(), 0);
        assert!(start(address, config.clone()).await.is_err());
        exchange(&selected, "allow").await;
        assert!(deregister_check(NAME).unwrap());
        assert!(released.upgrade().is_some());
        assert!(matches!(
            start(bind, config.clone()).await,
            Err(FlowError::InvalidArgument(message)) if message.contains(NAME)
        ));
        register_check(
            NAME,
            Arc::new(|input| {
                Box::pin(async move {
                    Ok(HookOutcome {
                        decision: HookDecision::Deny,
                        state: input.state,
                    })
                })
            }),
        )
        .unwrap();
        let replacement = start(bind, config.clone()).await.unwrap();
        exchange(&replacement, "deny").await;
        exchange(&selected, "allow").await;
        selected.shutdown().await.unwrap();
        assert!(released.upgrade().is_none());
        let rebound = start(address, config.clone()).await.unwrap();
        exchange(&rebound, "deny").await;
        rebound.shutdown().await.unwrap();
        replacement.shutdown().await.unwrap();
        assert!(deregister_check(NAME).unwrap());

        let restarted_ownership = Arc::new(());
        let restarted_released = Arc::downgrade(&restarted_ownership);
        register_check(NAME, inspecting_check(inputs.clone(), restarted_ownership)).unwrap();
        let restarted = start(address, config).await.unwrap();
        exchange(&restarted, "allow").await;
        assert!(deregister_check(NAME).unwrap());
        restarted.shutdown().await.unwrap();
        assert!(restarted_released.upgrade().is_none());

        let inputs = inputs.lock().unwrap();
        let heads: Vec<_> = inputs
            .iter()
            .filter(|input| matches!(input.event, HookEvent::HttpHead { .. }))
            .collect();
        let bodies: Vec<_> = inputs
            .iter()
            .filter(|input| matches!(input.event, HookEvent::HttpBody { .. }))
            .collect();
        assert_eq!((heads.len(), bodies.len()), (3, 3));
        for input in heads {
            assert!(matches!(input.context.hook, Hook::HttpRequest));
            assert_eq!(input.context.path, "/v1/responses");
            assert!(!input.context.request_id.is_empty());
            assert!(!input.context.sandbox_id.is_empty());
            assert!(input.state.is_empty());
        }
        for input in bodies {
            assert_eq!(input.state, [42]);
        }
    }
}
