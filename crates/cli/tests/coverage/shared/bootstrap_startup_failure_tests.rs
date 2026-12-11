// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::time::Duration;

use super::*;
use crate::bootstrap::state::{create_private_dir, mark_starting};
use crate::error::RequiredPluginStartupFailure;
use crate::test_support::EnvScope;

fn required_plugins() -> CliError {
    CliError::RequiredPluginStartup(vec![
        RequiredPluginStartupFailure {
            plugin_id: "acme.unsigned".into(),
            message: "dynamic plugin 'acme.unsigned' requires integrity.signature".into(),
        },
        RequiredPluginStartupFailure {
            plugin_id: "acme\n.second".into(),
            message: "blocked by\thost policy".into(),
        },
    ])
}

#[test]
fn sanitized_line_is_one_bounded_line() {
    let line = SanitizedLine::new("  \u{1b}[31mfirst\u{1b}[0m\r\n\tsecond\u{7}  third  ");
    assert_eq!(line.to_string(), "first second third");

    let long = SanitizedLine::new(&"x".repeat(MAX_LINE_WIDTH + 100));
    assert_eq!(console::measure_text_width(&long.0), MAX_LINE_WIDTH);
    assert!(long.0.ends_with('…'));
    assert_eq!(SanitizedLine::new(&long.0), long);
}

#[test]
fn required_plugin_failures_keep_one_entry_per_plugin() {
    let failure = StartupFailure::from_error(&required_plugins());

    assert_eq!(
        serde_json::to_value(&failure).unwrap(),
        serde_json::json!({
            "kind": "required_plugins",
            "plugins": [
                {
                    "id": "acme.unsigned",
                    "message": "dynamic plugin 'acme.unsigned' requires integrity.signature",
                },
                {"id": "acme .second", "message": "blocked by host policy"},
            ],
        })
    );
    assert_eq!(
        failure.to_string(),
        "required dynamic plugin startup preflight failed: acme.unsigned: dynamic plugin 'acme.unsigned' requires integrity.signature; acme .second: blocked by host policy"
    );
}

#[test]
fn other_startup_errors_become_one_gateway_line() {
    let failure = StartupFailure::from_error(&CliError::Config(
        "failed to parse plugins.toml:\n  |\n1 | enabled =\n  |".into(),
    ));

    assert_eq!(
        serde_json::to_value(&failure).unwrap(),
        serde_json::json!({
            "kind": "gateway",
            "message": "configuration error: failed to parse plugins.toml: | 1 | enabled = |",
        })
    );
    assert_eq!(
        failure.to_string(),
        "configuration error: failed to parse plugins.toml: | 1 | enabled = |"
    );
}

#[test]
fn report_is_private_and_taken_once() {
    let temp = tempfile::tempdir().unwrap();
    let ready = temp.path().join("gateway-1.ready.json");
    assert_eq!(
        report_path(&ready),
        temp.path().join("gateway-1.ready.json.failure.json")
    );
    assert_eq!(take_report(&ready).unwrap(), None);

    report(&ready, &required_plugins()).unwrap();

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        let mode = fs::metadata(report_path(&ready))
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o600);
    }
    assert_eq!(
        take_report(&ready).unwrap(),
        Some(StartupFailure::from_error(&required_plugins()))
    );
    assert!(!report_path(&ready).exists());
    assert_eq!(take_report(&ready).unwrap(), None);
}

#[test]
fn stored_text_is_sanitized_when_read() {
    let temp = tempfile::tempdir().unwrap();
    let ready = temp.path().join("gateway-1.ready.json");
    let stored = serde_json::json!({
        "kind": "required_plugins",
        "plugins": [{
            "id": "acme\u{1b}[2J.plugin",
            "message": format!("line one\nline two {}", "x".repeat(MAX_LINE_WIDTH)),
        }],
    });
    fs::write(report_path(&ready), stored.to_string()).unwrap();

    let failure = take_report(&ready).unwrap().unwrap();

    let StartupFailure::RequiredPlugins { plugins } = failure else {
        panic!("expected required plugin failures, got {failure:?}");
    };
    assert_eq!(plugins[0].id.to_string(), "acme.plugin");
    assert!(plugins[0].message.0.starts_with("line one line two xxx"));
    assert_eq!(
        console::measure_text_width(&plugins[0].message.0),
        MAX_LINE_WIDTH
    );
}

#[test]
fn unparsable_reports_are_errors_and_are_removed() {
    let temp = tempfile::tempdir().unwrap();
    let ready = temp.path().join("gateway-1.ready.json");
    for stored in ["{", r#"{"kind":"unknown","message":"cause"}"#] {
        fs::write(report_path(&ready), stored).unwrap();

        let outcome = take_report(&ready);

        assert!(
            matches!(
                &outcome,
                Err(error) if error.contains("failed to parse gateway startup failure")
            ),
            "{stored}: {outcome:?}"
        );
        assert!(!report_path(&ready).exists(), "{stored}");
    }
}

#[test]
fn record_is_stored_in_the_startup_lock_of_one_endpoint() {
    let temp = tempfile::tempdir().unwrap();
    let config = temp.path().join("config");
    let _environment = EnvScope::set(&[
        ("XDG_CONFIG_HOME", Some(config.as_os_str())),
        ("HOME", Some(temp.path().as_os_str())),
        ("USERPROFILE", None),
    ]);
    let state = state_dir().unwrap();
    let bind: SocketAddr = "127.0.0.1:47632".parse().unwrap();
    let other: SocketAddr = "127.0.0.1:47633".parse().unwrap();
    assert_eq!(recorded(bind).unwrap(), None);

    create_private_dir(&state).unwrap();
    let failure = StartupFailure::from_error(&required_plugins());
    record(mark_starting(&state, bind).unwrap(), &failure).unwrap();

    assert_eq!(recorded(bind).unwrap(), Some(failure));
    assert_eq!(recorded(other).unwrap(), None);
    let files: Vec<_> = fs::read_dir(&state)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(files, ["gateway-127.0.0.1-47632.starting"]);

    let starting = mark_starting(&state, bind).unwrap();

    assert_eq!(recorded(bind).unwrap(), None);

    drop(starting);

    assert_eq!(recorded(bind).unwrap(), None);
}

#[test]
fn clear_recorded_empties_the_record_of_one_endpoint() {
    let temp = tempfile::tempdir().unwrap();
    let config = temp.path().join("config");
    let _environment = EnvScope::set(&[
        ("XDG_CONFIG_HOME", Some(config.as_os_str())),
        ("HOME", Some(temp.path().as_os_str())),
        ("USERPROFILE", None),
    ]);
    let state = state_dir().unwrap();
    let bind: SocketAddr = "127.0.0.1:47632".parse().unwrap();
    let other: SocketAddr = "127.0.0.1:47633".parse().unwrap();
    create_private_dir(&state).unwrap();

    clear_recorded(bind).unwrap();

    assert_eq!(fs::read_dir(&state).unwrap().count(), 0);

    let failure = StartupFailure::from_error(&required_plugins());
    record(mark_starting(&state, bind).unwrap(), &failure).unwrap();
    record(mark_starting(&state, other).unwrap(), &failure).unwrap();

    clear_recorded(bind).unwrap();

    assert_eq!(recorded(bind).unwrap(), None);
    assert_eq!(recorded(other).unwrap(), Some(failure));
}

#[test]
fn startup_state_is_the_outcome_of_the_last_finished_start() {
    let temp = tempfile::tempdir().unwrap();
    let config = temp.path().join("config");
    let _environment = EnvScope::set(&[
        ("XDG_CONFIG_HOME", Some(config.as_os_str())),
        ("HOME", Some(temp.path().as_os_str())),
        ("USERPROFILE", None),
    ]);
    let state = state_dir().unwrap();
    let bind: SocketAddr = "127.0.0.1:47632".parse().unwrap();
    let failure = StartupFailure::from_error(&required_plugins());
    let later = || Instant::now() + Duration::from_secs(30);

    assert_eq!(wait_for_startup(bind, later()).unwrap(), StartupState::Idle);
    assert_eq!(
        wait_for_startup(bind, Instant::now()).unwrap(),
        StartupState::Pending
    );

    create_private_dir(&state).unwrap();
    let starting = mark_starting(&state, bind).unwrap();

    assert_eq!(
        wait_for_startup(bind, Instant::now() + Duration::from_millis(100)).unwrap(),
        StartupState::Pending
    );

    record(starting, &failure).unwrap();

    assert_eq!(
        wait_for_startup(bind, later()).unwrap(),
        StartupState::Failed(failure)
    );

    record(
        mark_starting(&state, bind).unwrap(),
        &StartupFailure::gateway("exit status: 3"),
    )
    .unwrap();

    assert_eq!(
        wait_for_startup(bind, later()).unwrap(),
        StartupState::Failed(StartupFailure::gateway("exit status: 3"))
    );

    fs::write(startup_path(&state, bind), "{").unwrap();

    let unreadable = wait_for_startup(bind, later()).unwrap();

    assert!(
        matches!(
            &unreadable,
            StartupState::Unreadable(error)
                if error.contains("failed to parse gateway startup failure")
        ),
        "{unreadable:?}"
    );

    drop(mark_starting(&state, bind).unwrap());

    assert_eq!(wait_for_startup(bind, later()).unwrap(), StartupState::Idle);
}

#[test]
fn report_read_failures_name_the_report() {
    let temp = tempfile::tempdir().unwrap();
    let ready = temp.path().join("gateway-1.ready.json");
    fs::create_dir(report_path(&ready)).unwrap();

    let error = take_report(&ready).unwrap_err();

    assert!(
        error.contains("failed to read gateway startup failure"),
        "{error}"
    );
}
