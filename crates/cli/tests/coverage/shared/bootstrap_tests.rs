// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::configuration::BootstrapChallengeKey;
use crate::gateway::client::listener_fingerprint;
use crate::test_support::{EnvScope, accept_bounded, header, read_headers};
use std::ffi::OsStr;
use std::io::Write;
use std::net::TcpListener;
use std::process::Command;

#[test]
fn gateway_failure_reasons_are_static_and_stage_specific() {
    assert_eq!(
        GatewayFailureReason::AcquisitionFailed.as_str(),
        "gateway_acquisition_failed"
    );
    assert_eq!(
        GatewayRecoveryError::Other("secret local detail".into())
            .failure_reason()
            .as_str(),
        "gateway_recovery_failed"
    );
    assert_eq!(
        GatewayRecoveryError::UnhealthyAfterRecovery
            .failure_reason()
            .as_str(),
        "gateway_recovered_then_unhealthy"
    );
}

#[test]
fn failed_reaper_spawn_terminates_and_reaps_the_retained_child() {
    let _cwd = crate::test_support::CwdTestScope::locked();
    let child = Command::new(std::env::current_exe().unwrap())
        .arg("--list")
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    let terminated = std::sync::atomic::AtomicBool::new(false);

    let error = hand_off_to_reaper_with(
        child,
        |_| Err(std::io::Error::other("thread limit")),
        |child| {
            terminated.store(true, std::sync::atomic::Ordering::SeqCst);
            let _ = child.kill();
            child.wait().unwrap();
        },
    )
    .unwrap_err();

    assert!(terminated.load(std::sync::atomic::Ordering::SeqCst));
    assert!(error.contains("failed to start gateway reaper thread"));
}

#[test]
fn persistent_gateway_requires_a_loopback_endpoint() {
    crate::test_support::enable_operational_logs();
    let non_loopback = GatewaySpec::new("0.0.0.0:47632".parse().unwrap())
        .acquire()
        .unwrap_err();
    assert!(non_loopback.contains("loopback"), "{non_loopback}");
}

fn answer_health_probe(listener: &TcpListener, key: &BootstrapChallengeKey, instance_id: &str) {
    let mut stream = accept_bounded(listener);
    let request = read_headers(&mut stream);
    let nonce = header(&request, "x-nemo-relay-bootstrap-nonce");
    let proof = key.proof(
        &listener_fingerprint("fingerprint", listener.local_addr().unwrap(), instance_id),
        &nonce,
    );
    let body = format!(
        "{{\"status\":\"ok\",\"service\":\"nemo-relay\",\"version\":\"{}\",\"bootstrap_protocol\":{},\"instance_id\":\"{instance_id}\"}}",
        "compatible-other-version", BOOTSTRAP_PROTOCOL_VERSION
    );
    stream
        .write_all(
            format!(
                "HTTP/1.1 200 OK\r\nX-NeMo-Relay-Bootstrap-Proof: {proof}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .as_bytes(),
        )
        .unwrap();
}

#[test]
fn compatible_gateway_is_reused_without_starting_another_process() {
    crate::test_support::enable_operational_logs();
    let temp = tempfile::tempdir().unwrap();
    let config = temp.path().join("config");
    let _environment = EnvScope::set(&[
        ("XDG_CONFIG_HOME", Some(config.as_os_str())),
        ("HOME", Some(temp.path().as_os_str())),
        ("USERPROFILE", None),
    ]);
    let key = BootstrapChallengeKey::load().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server =
        std::thread::spawn(move || answer_health_probe(&listener, &key, "existing-instance"));

    let endpoint = GatewaySpec::new(address)
        .with_fingerprint("fingerprint")
        .acquire()
        .unwrap();

    server.join().unwrap();
    assert_eq!(endpoint.address, address);
    assert_eq!(endpoint.instance_id, "existing-instance");
}

#[test]
fn foreign_and_incompatible_listeners_are_never_adopted() {
    crate::test_support::enable_operational_logs();
    let incompatible = format!(
        "{{\"status\":\"incompatible\",\"service\":\"nemo-relay\",\"version\":\"other\",\"bootstrap_protocol\":{BOOTSTRAP_PROTOCOL_VERSION},\"instance_id\":\"other\"}}"
    );
    let previous_protocol = format!(
        "{{\"status\":\"ok\",\"service\":\"nemo-relay\",\"version\":\"{}\",\"bootstrap_protocol\":{},\"instance_id\":\"previous\"}}",
        env!("CARGO_PKG_VERSION"),
        BOOTSTRAP_PROTOCOL_VERSION - 1,
    );
    for (status, body, expected) in [
        ("200 OK", "{}".to_string(), "not a compatible"),
        ("409 Conflict", incompatible, "different version"),
        ("200 OK", previous_protocol, "different version"),
    ] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let (stop_tx, stop_rx) = std::sync::mpsc::channel();
        let server = std::thread::spawn(move || {
            loop {
                if stop_rx.try_recv().is_ok() {
                    break;
                }
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        stream.set_nonblocking(false).unwrap();
                        stream
                            .set_read_timeout(Some(Duration::from_secs(5)))
                            .unwrap();
                        let _ = read_headers(&mut stream);
                        stream
                            .write_all(
                                format!(
                                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                                    body.len()
                                )
                                .as_bytes(),
                            )
                            .unwrap();
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    Err(error) => panic!("failed to accept test connection: {error}"),
                }
            }
        });

        let error = GatewaySpec::new(address).acquire().unwrap_err();
        stop_tx.send(()).unwrap();
        server.join().unwrap();
        assert!(error.contains(expected), "{error}");
    }
}

#[test]
fn readiness_file_requires_the_existing_server_identity() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("ready.json");
    assert!(read_ready_file(&path).unwrap().is_none());

    std::fs::write(
        &path,
        format!(
            "{{\"service\":\"nemo-relay\",\"version\":\"{}\",\"bootstrap_protocol\":{},\"address\":\"127.0.0.1:47632\",\"instance_id\":\"ready\"}}",
            env!("CARGO_PKG_VERSION"),
            BOOTSTRAP_PROTOCOL_VERSION
        ),
    )
    .unwrap();
    let endpoint = read_ready_file(&path).unwrap().unwrap();
    assert_eq!(endpoint.url, DEFAULT_URL);
    assert_eq!(endpoint.instance_id, "ready");

    std::fs::write(&path, "{}").unwrap();
    let error = read_ready_file(&path).unwrap_err();
    assert!(error.contains("failed to parse"), "{error}");
}

#[test]
fn persistent_gateway_resolution_keeps_server_configuration_in_one_spec() {
    let temp = tempfile::tempdir().unwrap();
    let _environment = EnvScope::set(&[
        ("XDG_CONFIG_HOME", Some(temp.path().as_os_str())),
        ("HOME", Some(temp.path().as_os_str())),
        ("USERPROFILE", None),
    ]);
    let bind = DEFAULT_BIND.parse().unwrap();
    let resolved = resolve_plugin_gateway(&GatewayOverrides::default(), bind).unwrap();

    assert_eq!(resolved.bind(), bind);
    assert!(resolved.bootstrap_fingerprint.is_some());
    let settings = resolve_hook_gateway(bind).unwrap();
    assert_eq!(
        settings.payload_limit(),
        crate::configuration::DEFAULT_MAX_HOOK_PAYLOAD_BYTES
    );
    let hook = settings
        .gateway(Instant::now() + BOOTSTRAP_START_TIMEOUT)
        .unwrap();
    assert_eq!(hook.bind(), resolved.bind());
    assert_eq!(hook.bootstrap_fingerprint, resolved.bootstrap_fingerprint);
    assert!(hook.launch_args.is_empty());
    assert!(
        resolved
            .launch_args
            .iter()
            .any(|arg| arg == "--max-hook-payload-bytes")
    );
}

#[test]
fn heartbeat_interval_stays_below_idle_timeout_and_rejects_unsafe_values() {
    let _environment = EnvScope::set(&[(
        crate::configuration::PLUGIN_IDLE_TIMEOUT_ENV,
        Some(OsStr::new("9")),
    )]);
    assert_eq!(plugin_idle_timeout().unwrap(), Duration::from_secs(9));
    assert_eq!(plugin_heartbeat_interval().unwrap(), Duration::from_secs(3));
    drop(_environment);

    let _environment = EnvScope::set(&[(
        crate::configuration::PLUGIN_IDLE_TIMEOUT_ENV,
        Some(OsStr::new("1")),
    )]);
    assert_eq!(
        plugin_heartbeat_interval().unwrap(),
        Duration::from_secs(1) / 3
    );
    drop(_environment);

    let _environment = EnvScope::set(&[
        (
            crate::configuration::PLUGIN_IDLE_TIMEOUT_ENV,
            Some(OsStr::new("300")),
        ),
        (
            crate::configuration::PLUGIN_HEARTBEAT_INTERVAL_ENV,
            Some(OsStr::new("7")),
        ),
    ]);
    assert_eq!(plugin_idle_timeout().unwrap(), Duration::from_secs(300));
    assert_eq!(plugin_heartbeat_interval().unwrap(), Duration::from_secs(7));
    drop(_environment);

    let _environment = EnvScope::set(&[
        (
            crate::configuration::PLUGIN_IDLE_TIMEOUT_ENV,
            Some(OsStr::new("3")),
        ),
        (
            crate::configuration::PLUGIN_HEARTBEAT_INTERVAL_ENV,
            Some(OsStr::new("3")),
        ),
    ]);
    assert!(
        plugin_heartbeat_interval()
            .unwrap_err()
            .contains("must be shorter")
    );
    drop(_environment);

    let _environment = EnvScope::set(&[(
        crate::configuration::PLUGIN_IDLE_TIMEOUT_ENV,
        Some(OsStr::new("0")),
    )]);
    assert!(
        plugin_idle_timeout()
            .unwrap_err()
            .contains("greater than 0")
    );
    drop(_environment);

    let _environment = EnvScope::set(&[(
        crate::configuration::PLUGIN_HEARTBEAT_INTERVAL_ENV,
        Some(OsStr::new("0")),
    )]);
    assert!(
        plugin_heartbeat_interval()
            .unwrap_err()
            .contains("greater than 0")
    );
}

#[cfg(unix)]
fn write_fake_relay(path: &Path, report: Option<&str>, exit_code: u8) {
    use std::os::unix::fs::PermissionsExt;

    let report = report.map_or_else(String::new, |report| {
        format!("    cat > \"$2.failure.json\" <<'REPORT'\n{report}\nREPORT\n")
    });
    std::fs::write(
        path,
        format!(
            "#!/bin/sh\nwhile [ $# -gt 0 ]; do\n  if [ \"$1\" = --ready-file ]; then\n{report}    :\n  fi\n  shift\ndone\nexit {exit_code}\n"
        ),
    )
    .unwrap();
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
}

fn unused_loopback_address() -> SocketAddr {
    TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
}

#[cfg(unix)]
#[test]
fn early_gateway_exit_reports_and_records_the_gateway_startup_failure() {
    let temp = tempfile::tempdir().unwrap();
    let config = temp.path().join("config");
    let binary = temp.path().join("fake-relay");
    let _environment = EnvScope::set(&[
        ("NEMO_RELAY_PLUGIN_BINARY", Some(binary.as_os_str())),
        ("XDG_CONFIG_HOME", Some(config.as_os_str())),
        ("HOME", Some(temp.path().as_os_str())),
        ("USERPROFILE", None),
    ]);
    let state = bootstrap_state_dir().unwrap();
    state::create_private_dir(&state).unwrap();
    let address = unused_loopback_address();
    let reported = serde_json::json!({
        "kind": "required_plugins",
        "plugins": [{
            "id": "acme.unsigned",
            "message": "dynamic plugin 'acme.unsigned' requires integrity.signature under host policy",
        }],
    });
    write_fake_relay(&binary, Some(&reported.to_string()), 1);

    let error = start_gateway(&GatewaySpec::new(address), &state).unwrap_err();

    assert_eq!(
        error,
        format!(
            "nemo-relay gateway exited before becoming ready at http://{address}: exit status: 1; gateway error: required dynamic plugin startup preflight failed: acme.unsigned: dynamic plugin 'acme.unsigned' requires integrity.signature under host policy"
        )
    );
    let recorded = startup_failure::recorded(address).unwrap().unwrap();
    assert_eq!(serde_json::to_value(&recorded).unwrap(), reported);

    write_fake_relay(&binary, None, 3);

    let error = start_gateway(&GatewaySpec::new(address), &state).unwrap_err();

    assert_eq!(
        error,
        format!(
            "nemo-relay gateway exited before becoming ready at http://{address}: exit status: 3"
        )
    );
    assert_eq!(
        startup_failure::recorded(address).unwrap(),
        Some(StartupFailure::gateway(&error))
    );
    let leftovers: Vec<_> = std::fs::read_dir(&state)
        .unwrap()
        .filter_map(Result::ok)
        .map(|entry| entry.file_name())
        .filter(|name| name.to_string_lossy().contains(".ready.json"))
        .collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");
}

#[cfg(unix)]
#[test]
fn unparsable_gateway_report_is_named_in_the_launcher_error() {
    let temp = tempfile::tempdir().unwrap();
    let config = temp.path().join("config");
    let binary = temp.path().join("fake-relay");
    let _environment = EnvScope::set(&[
        ("NEMO_RELAY_PLUGIN_BINARY", Some(binary.as_os_str())),
        ("XDG_CONFIG_HOME", Some(config.as_os_str())),
        ("HOME", Some(temp.path().as_os_str())),
        ("USERPROFILE", None),
    ]);
    let state = bootstrap_state_dir().unwrap();
    state::create_private_dir(&state).unwrap();
    let address = unused_loopback_address();
    write_fake_relay(&binary, Some(r#"{"kind":"unknown"}"#), 1);

    let error = start_gateway(&GatewaySpec::new(address), &state).unwrap_err();

    assert!(
        error.starts_with(&format!(
            "nemo-relay gateway exited before becoming ready at http://{address}: exit status: 1; failed to parse gateway startup failure"
        )),
        "{error}"
    );
    assert_eq!(
        startup_failure::recorded(address).unwrap(),
        Some(StartupFailure::gateway(&error))
    );
}

fn write_ready_file(path: &Path, address: SocketAddr, instance_id: &str) {
    std::fs::write(
        path,
        serde_json::json!({
            "service": "nemo-relay",
            "version": env!("CARGO_PKG_VERSION"),
            "bootstrap_protocol": BOOTSTRAP_PROTOCOL_VERSION,
            "address": address,
            "instance_id": instance_id,
        })
        .to_string(),
    )
    .unwrap();
}

#[test]
fn failed_reaper_hand_off_fails_the_start_of_a_ready_gateway() {
    let temp = tempfile::tempdir().unwrap();
    let config = temp.path().join("config");
    let _environment = EnvScope::set(&[
        ("XDG_CONFIG_HOME", Some(config.as_os_str())),
        ("HOME", Some(temp.path().as_os_str())),
        ("USERPROFILE", None),
    ]);
    let key = BootstrapChallengeKey::load().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let ready = temp.path().join("gateway.ready.json");
    write_ready_file(&ready, address, "ready-instance");
    let server = std::thread::spawn(move || answer_health_probe(&listener, &key, "ready-instance"));

    let error = wait_until_ready(
        &GatewaySpec::new(address).with_fingerprint("fingerprint"),
        &ready,
        Instant::now() + BOOTSTRAP_START_TIMEOUT,
        (),
        |()| Ok(None),
        |()| Err("failed to start gateway reaper thread: thread limit".into()),
    )
    .unwrap_err();

    server.join().unwrap();
    assert_eq!(
        error.message,
        "failed to start gateway reaper thread: thread limit"
    );
    assert_eq!(error.failure, StartupFailure::gateway(&error.message));
    assert!(!ready.exists());
}

#[test]
fn uninspectable_gateway_process_fails_the_start() {
    let temp = tempfile::tempdir().unwrap();
    let ready = temp.path().join("gateway.ready.json");
    write_ready_file(&ready, "127.0.0.1:47642".parse().unwrap(), "other-instance");

    let error = wait_until_ready(
        &GatewaySpec::new("127.0.0.1:47641".parse().unwrap()),
        &ready,
        Instant::now() + BOOTSTRAP_START_TIMEOUT,
        (),
        |()| Err(std::io::Error::other("no such process")),
        |()| Ok(()),
    )
    .unwrap_err();

    assert_eq!(
        error.message,
        "failed to inspect nemo-relay gateway process: no such process"
    );
    assert_eq!(error.failure, StartupFailure::gateway(&error.message));
    assert!(!ready.exists());
}

#[test]
fn gateway_that_is_not_ready_by_the_deadline_fails_the_start() {
    let temp = tempfile::tempdir().unwrap();
    let ready = temp.path().join("gateway.ready.json");
    let address: SocketAddr = "127.0.0.1:47641".parse().unwrap();
    write_ready_file(&ready, address, "late-instance");

    let error = wait_until_ready(
        &GatewaySpec::new(address),
        &ready,
        Instant::now(),
        (),
        |()| Ok(None),
        |()| Ok(()),
    )
    .unwrap_err();

    assert_eq!(
        error.message,
        format!("nemo-relay gateway did not become ready at http://{address}")
    );
    assert_eq!(error.failure, StartupFailure::gateway(&error.message));
    assert!(!ready.exists());
}

#[test]
fn launcher_start_failures_are_recorded_until_the_next_attempt() {
    let temp = tempfile::tempdir().unwrap();
    let config = temp.path().join("config");
    let missing = temp.path().join("missing-relay");
    let _environment = EnvScope::set(&[
        ("NEMO_RELAY_PLUGIN_BINARY", Some(missing.as_os_str())),
        ("XDG_CONFIG_HOME", Some(config.as_os_str())),
        ("HOME", Some(temp.path().as_os_str())),
        ("USERPROFILE", None),
    ]);
    let state = bootstrap_state_dir().unwrap();
    state::create_private_dir(&state).unwrap();
    let address = unused_loopback_address();
    let spec = GatewaySpec::new(address);

    let error = start_gateway(&spec, &state).unwrap_err();

    assert_eq!(
        error,
        format!(
            "NEMO_RELAY_PLUGIN_BINARY does not exist: {}",
            missing.display()
        )
    );
    assert_eq!(
        startup_failure::recorded(address).unwrap(),
        Some(StartupFailure::gateway(&error))
    );

    std::fs::create_dir(&missing).unwrap();

    let unspawned = start_gateway(&spec, &state).unwrap_err();

    assert!(
        unspawned.starts_with("failed to spawn nemo-relay gateway: "),
        "{unspawned}"
    );
    assert_eq!(
        startup_failure::recorded(address).unwrap(),
        Some(StartupFailure::gateway(&unspawned))
    );
}

#[test]
fn start_failure_that_cannot_be_recorded_names_the_startup_lock() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("gateway.starting");
    std::fs::write(&path, "").unwrap();
    let starting = state::StartupLock {
        file: std::fs::File::open(&path).unwrap(),
        path: path.clone(),
    };

    let message = GatewayStartError::from(String::from("gateway did not start")).record(starting);

    assert!(
        message.starts_with(&format!(
            "gateway did not start; failed to write {}: ",
            path.display()
        )),
        "{message}"
    );
}

#[test]
fn binary_override_is_explicit_and_validated() {
    let temp = tempfile::tempdir().unwrap();
    let binary = temp.path().join("nemo-relay");
    std::fs::write(&binary, "").unwrap();
    let _environment = EnvScope::set(&[("NEMO_RELAY_PLUGIN_BINARY", Some(binary.as_os_str()))]);
    assert_eq!(relay_binary().unwrap(), binary);
    drop(_environment);

    let missing = temp.path().join("missing");
    let _environment = EnvScope::set(&[("NEMO_RELAY_PLUGIN_BINARY", Some(missing.as_os_str()))]);
    assert!(relay_binary().unwrap_err().contains("does not exist"));
}

#[test]
fn windows_detachment_requests_only_supported_breakaway_flags() {
    let base = WINDOWS_CREATE_NEW_PROCESS_GROUP | WINDOWS_CREATE_NO_WINDOW;
    assert_eq!(windows_detached_creation_flags(None), (base, false));
    assert_eq!(
        windows_detached_creation_flags(Some(WINDOWS_JOB_OBJECT_LIMIT_BREAKAWAY_OK)),
        (base | WINDOWS_CREATE_BREAKAWAY_FROM_JOB, false)
    );
    assert_eq!(
        windows_detached_creation_flags(Some(WINDOWS_JOB_OBJECT_LIMIT_SILENT_BREAKAWAY_OK)),
        (base, false)
    );
    assert_eq!(windows_detached_creation_flags(Some(0)), (base, true));
}

#[test]
fn plugin_gateway_passes_the_resolved_gemini_url_to_the_child() {
    let temp = tempfile::tempdir().unwrap();
    let _env = crate::test_support::EnvScope::set(&[
        ("XDG_CONFIG_HOME", Some(temp.path().as_os_str())),
        ("HOME", Some(temp.path().as_os_str())),
        ("USERPROFILE", None),
        ("NEMO_RELAY_GEMINI_BASE_URL", None),
    ]);
    let url = "https://gemini.replacement.example";
    let resolved = resolve_plugin_gateway(
        &GatewayOverrides {
            gemini_base_url: Some(url.into()),
            ..Default::default()
        },
        DEFAULT_BIND.parse().unwrap(),
    )
    .unwrap();

    let args: Vec<String> = resolved
        .launch_args
        .iter()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
    let flag = args
        .iter()
        .position(|arg| arg == "--gemini-base-url")
        .expect("launch arguments include --gemini-base-url");
    assert_eq!(args[flag + 1], url);
}
