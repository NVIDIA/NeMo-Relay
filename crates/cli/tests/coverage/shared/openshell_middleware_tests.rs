// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[test]
fn openshell_middleware_config_rejects_a_flag_selecting_the_same_hook() {
    let command = OpenShellMiddlewareCommand {
        bind: "127.0.0.1:50051".parse().unwrap(),
        check: Some("legacy".into()),
        raw_json: true,
        http_request_check: None,
        http_response_check: None,
        websocket_check: None,
    };
    let with_named_request = OpenShellMiddlewareConfig {
        http_request: Some(OpenShellRequestCheck::Traffic("named".into())),
        ..Default::default()
    };
    assert!(
        command
            .checks(with_named_request)
            .unwrap_err()
            .to_string()
            .contains("http_request")
    );

    let with_response = OpenShellMiddlewareConfig {
        http_response: Some("response".into()),
        ..Default::default()
    };
    let selected = command.checks(with_response).unwrap();
    assert_eq!(selected.http_response.as_deref(), Some("response"));
    assert!(selected.websocket.is_none());
    assert!(matches!(selected.http_request,
        Some(OpenShellRequestCheck::Legacy(OpenShellLegacyRequestCheck { legacy_intercept, input: OpenShellLegacyInput::ProviderJson }))
        if legacy_intercept == "legacy"
    ));
}
