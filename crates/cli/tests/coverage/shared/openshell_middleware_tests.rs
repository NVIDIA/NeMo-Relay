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
    let with_named_request = OpenShellConfig {
        http_request: Some(RequestCheck::Named("named".into())),
        ..Default::default()
    };
    assert!(
        command
            .checks(with_named_request)
            .unwrap_err()
            .to_string()
            .contains("http_request")
    );

    let with_response = OpenShellConfig {
        http_response: Some("response".into()),
        ..Default::default()
    };
    let selected = command.checks(with_response).unwrap();
    assert_eq!(selected.http_response.as_deref(), Some("response"));
    assert!(selected.websocket.is_none());
    assert!(matches!(selected.http_request,
        Some(RequestCheck::Legacy(LegacyRequestCheck { legacy_intercept, input: LegacyInput::ProviderJson }))
        if legacy_intercept == "legacy"
    ));
}

#[test]
fn serve_openshell_named_flags_select_the_requested_checks_and_bind_address() {
    use crate::commands::root::{Cli, Command};
    use crate::commands::serve::{ServeCommand, ServiceCommand};
    use clap::Parser;

    let command = Cli::try_parse_from([
        "nemo-relay",
        "serve",
        "openshell",
        "--bind",
        "127.0.0.1:50052",
        "--http-request-check",
        "request-check",
        "--http-response-check",
        "response-check",
        "--websocket-check",
        "websocket-check",
    ])
    .unwrap();
    let Some(Command::Serve(ServeCommand {
        service: ServiceCommand::Openshell(command),
    })) = command.command
    else {
        panic!("expected serve openshell");
    };

    assert_eq!(command.bind, "127.0.0.1:50052".parse().unwrap());
    let selected = command.checks(OpenShellConfig::default()).unwrap();
    assert!(matches!(selected.http_request,
        Some(RequestCheck::Named(name)) if name == "request-check"
    ));
    assert_eq!(selected.http_response.as_deref(), Some("response-check"));
    assert!(matches!(selected.websocket,
        Some(RequestCheck::Named(name)) if name == "websocket-check"
    ));
}

#[test]
fn serve_openshell_legacy_flags_preserve_provider_json_selection_and_default_bind() {
    use crate::commands::root::{Cli, Command};
    use crate::commands::serve::{ServeCommand, ServiceCommand};
    use clap::Parser;

    let command = Cli::try_parse_from([
        "nemo-relay",
        "serve",
        "openshell",
        "--check",
        "legacy",
        "--raw-json",
    ])
    .unwrap();
    let Some(Command::Serve(ServeCommand {
        service: ServiceCommand::Openshell(command),
    })) = command.command
    else {
        panic!("expected serve openshell");
    };

    assert_eq!(command.bind, "127.0.0.1:50051".parse().unwrap());
    let selected = command.checks(OpenShellConfig::default()).unwrap();
    assert!(matches!(selected.http_request,
        Some(RequestCheck::Legacy(LegacyRequestCheck {
            legacy_intercept, input: LegacyInput::ProviderJson,
        })) if legacy_intercept == "legacy"
    ));
    assert!(selected.http_response.is_none());
    assert!(selected.websocket.is_none());
}
