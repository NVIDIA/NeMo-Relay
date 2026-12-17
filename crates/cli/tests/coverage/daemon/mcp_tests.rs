// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::daemon::common::control::ACTIVATION_LIFETIME_MS;
use crate::daemon::common::protocol::WorkerProcess;
use crate::process::exit_watch::tests::pidfd_probe::host_can_watch_processes;
use tokio::net::TcpListener;

#[test]
fn pending_worker_child_fixture() {
    if std::env::var_os("NEMO_RELAY_TEST_PENDING_WORKER_FIXTURE").is_none() {
        return;
    }
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    println!("PENDING_WORKER_READY {}", listener.local_addr().unwrap());
    use std::io::Write as _;
    std::io::stdout().flush().unwrap();
    let mut line = String::new();
    std::io::stdin().read_line(&mut line).unwrap();
}

async fn pending_worker_fixture() -> (ActivationChild, SocketAddr) {
    use tokio::io::AsyncBufReadExt as _;
    let mut command = Command::new(std::env::current_exe().unwrap());
    command
        .args([
            "--exact",
            "daemon::mcp::tests::pending_worker_child_fixture",
            "--nocapture",
        ])
        .env("NEMO_RELAY_TEST_PENDING_WORKER_FIXTURE", "1")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped());
    #[cfg(unix)]
    command.process_group(0);
    let mut child = command.spawn().unwrap();
    let stdout = child.stdout.take().unwrap();
    let child = ActivationChild {
        child: WorkerChild::try_from(child).unwrap(),
        published: false,
        publication_uncertain: false,
    };
    let address = tokio::time::timeout(Duration::from_secs(10), async {
        let mut lines = tokio::io::BufReader::new(stdout).lines();
        while let Some(line) = lines.next_line().await.unwrap() {
            if let Some(address) = line.strip_prefix("PENDING_WORKER_READY ") {
                return address.parse::<SocketAddr>().unwrap();
            }
        }
        panic!("worker fixture exited before readiness");
    })
    .await
    .unwrap();
    (child, address)
}

#[tokio::test]
async fn failed_activation_cleanup_reaps_child_and_frees_its_listener() {
    let (child, address) = pending_worker_fixture().await;
    let mut pending = Some((
        "failed-activation".into(),
        child,
        tokio::time::Instant::now(),
    ));
    stop_pending_launch(&mut pending).await.unwrap();
    assert!(pending.is_none());
    let _replacement = TcpListener::bind(address)
        .await
        .expect("old worker listener released");
    stop_pending_launch(&mut pending).await.unwrap();
}

#[tokio::test]
async fn published_worker_survives_guard_drop_but_pending_worker_is_killed() {
    for published in [false, true] {
        let (mut child, address) = pending_worker_fixture().await;
        child.published = published;
        let mut stdin = child.child.take_stdin().unwrap();
        drop(child);
        if published {
            let _connection = tokio::net::TcpStream::connect(address)
                .await
                .expect("published worker must remain alive");
            stdin.write_all(b"exit\n").await.unwrap();
        }
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                if let Ok(listener) = TcpListener::bind(address).await {
                    break listener;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("worker must terminate");
        drop(stdin);
    }
}

#[test]
fn launch_directive_is_the_only_directive_with_a_worker_bootstrap() {
    assert!(WorkerBootstrap::from_directive(BrokerDirective::UsePassThrough).is_none());
    assert!(
        WorkerBootstrap::from_directive(BrokerDirective::WaitForWorker { retry_after_ms: 10 })
            .is_none()
    );
}

#[tokio::test]
async fn normal_shutdown_retains_only_negotiated_bootstrapped_children() {
    for (capable, transferred, reason, retain) in [
        (true, true, Shutdown::Normal, true),
        (false, true, Shutdown::Normal, false),
        (true, false, Shutdown::Normal, false),
        (true, true, Shutdown::Failed, false),
    ] {
        let (mut child, address) = pending_worker_fixture().await;
        let stdin = child.child.take_stdin().unwrap();
        child.publication_uncertain = transferred;
        let mut pending = Some(("retained".into(), child, tokio::time::Instant::now()));
        let mut lease = test_lease("http://127.0.0.1:1".into());
        lease.idle_retention = capable;
        retain_pending_launch(&mut lease, &mut pending, reason);
        assert_eq!(
            lease.retained_activation_id.as_deref(),
            retain.then_some("retained")
        );
        assert_eq!(pending.is_none(), retain);
        if retain {
            assert!(
                TcpListener::bind(address).await.is_err(),
                "retained child still owns its listener"
            );
            drop(stdin);
            tokio::time::timeout(Duration::from_secs(5), async {
                loop {
                    if TcpListener::bind(address).await.is_ok() {
                        break;
                    }
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("fixture exits after its input closes");
        } else {
            stop_pending_launch(&mut pending).await.unwrap();
            drop(stdin);
            TcpListener::bind(address)
                .await
                .expect("cancelled child released its listener");
        }
    }
}

#[test]
fn activation_timeout_uses_the_mcp_monotonic_clock() {
    let started = tokio::time::Instant::now();
    assert!(!activation_timed_out(
        "activation",
        "activation",
        started,
        started + Duration::from_millis(ACTIVATION_LIFETIME_MS - 1),
    ));
    assert!(activation_timed_out(
        "activation",
        "activation",
        started,
        started + Duration::from_millis(ACTIVATION_LIFETIME_MS),
    ));
    assert!(!activation_timed_out(
        "replacement",
        "activation",
        started,
        started + Duration::from_millis(ACTIVATION_LIFETIME_MS),
    ));
}

#[test]
fn prescribed_worker_network_accepts_host_or_ipv4_and_rejects_unsafe_values() {
    assert_eq!(
        parse_worker_network_overrides(Some("Worker.Example.com"), Some("9443"))
            .expect("hostname override"),
        (Some("worker.example.com".into()), Some(9443))
    );
    assert_eq!(
        parse_worker_network_overrides(Some("192.0.2.10"), None).expect("IPv4 override"),
        (Some("192.0.2.10".into()), None)
    );
    assert!(parse_worker_network_overrides(Some("0.0.0.0"), None).is_err());
    assert!(parse_worker_network_overrides(Some("[::1]"), None).is_err());
    assert!(parse_worker_network_overrides(Some("https://worker.example.com"), None).is_err());
    assert!(parse_worker_network_overrides(None, Some("0")).is_err());
}

#[tokio::test]
async fn loopback_daemon_uses_loopback_worker_network_and_environment_overrides() {
    let _environment = crate::test_support::EnvScope::set(&[
        (WORKER_ADVERTISE_ENV, None),
        (WORKER_PORT_ENV, None),
    ]);
    let hint = worker_network_hint("http://127.0.0.1:47632")
        .await
        .expect("loopback daemon network hint");
    assert_eq!(hint.advertised_host, "127.0.0.1");
    assert_eq!(hint.port, None);

    for origin in ["http://127.0.0.1:80", "https://127.0.0.1:443"] {
        let hint = worker_network_hint(origin)
            .await
            .expect("default-port network hint");
        assert_eq!(hint.advertised_host, "127.0.0.1");
        assert_eq!(hint.port, None);
    }

    drop(_environment);
    let _environment = crate::test_support::EnvScope::set(&[
        (
            WORKER_ADVERTISE_ENV,
            Some(std::ffi::OsStr::new("worker.example")),
        ),
        (WORKER_PORT_ENV, Some(std::ffi::OsStr::new("9443"))),
    ]);
    let hint = worker_network_hint("http://127.0.0.1:47632")
        .await
        .expect("explicit network hint");
    assert_eq!(hint.advertised_host, "worker.example");
    assert_eq!(hint.port, Some(9443));
}

#[cfg(unix)]
#[test]
fn worker_network_environment_requires_unicode() {
    use std::os::unix::ffi::OsStrExt;

    let _environment = crate::test_support::EnvScope::set(&[(
        WORKER_ADVERTISE_ENV,
        Some(std::ffi::OsStr::from_bytes(b"worker-\xff")),
    )]);
    assert!(optional_environment(WORKER_ADVERTISE_ENV).is_err());
}

#[tokio::test]
async fn ipv6_only_daemon_has_no_supported_worker_route() {
    let _environment = crate::test_support::EnvScope::set(&[
        (WORKER_ADVERTISE_ENV, None),
        (WORKER_PORT_ENV, None),
    ]);
    assert!(worker_network_hint("http://[::1]:47632").await.is_err());
}

#[tokio::test]
async fn remote_daemon_rejects_an_explicit_loopback_worker_advertisement() {
    let _environment = crate::test_support::EnvScope::set(&[
        (
            WORKER_ADVERTISE_ENV,
            Some(std::ffi::OsStr::new("127.0.0.1")),
        ),
        (WORKER_PORT_ENV, None),
    ]);
    let error = worker_network_hint("https://192.0.2.1:8443")
        .await
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("cannot be loopback for a remote daemon"),
        "unexpected network validation error: {error}"
    );
}

#[tokio::test]
async fn remote_daemon_derives_a_concrete_non_loopback_worker_advertisement() {
    let _environment = crate::test_support::EnvScope::set(&[
        (WORKER_ADVERTISE_ENV, None),
        (WORKER_PORT_ENV, Some(std::ffi::OsStr::new("9443"))),
    ]);
    let hint = match worker_network_hint("https://192.0.2.1:8443").await {
        Ok(hint) => hint,
        Err(CliError::Io(error))
            if matches!(
                error.kind(),
                std::io::ErrorKind::NetworkUnreachable | std::io::ErrorKind::HostUnreachable
            ) =>
        {
            return;
        }
        Err(error) => panic!("unexpected route derivation error: {error}"),
    };
    assert!(
        !hint
            .advertised_host
            .parse::<Ipv4Addr>()
            .unwrap()
            .is_loopback()
    );
    assert_eq!(hint.port, Some(9443));
}

#[test]
fn spawned_worker_explicitly_removes_the_public_route_credential() {
    let bootstrap = WorkerBootstrap {
        activation_id: "activation".into(),
        activation_token: SensitiveString::new("secret").expect("secret"),
        deadline_unix_ms: u64::MAX,
        bind_ip: Ipv4Addr::LOCALHOST,
        port: 0,
        advertise_address: None,
    };
    let command = worker_command(
        std::path::Path::new("nemo-relay"),
        "http://127.0.0.1:47632",
        &bootstrap,
    );
    assert!(
        command
            .as_std()
            .get_envs()
            .any(|(name, value)| { name == ROUTE_TOKEN_ENV && value.is_none() })
    );
}

#[test]
fn worker_command_keeps_only_documented_network_arguments() {
    let bootstrap = WorkerBootstrap {
        activation_id: "activation".into(),
        activation_token: SensitiveString::new("secret").expect("secret"),
        deadline_unix_ms: u64::MAX,
        bind_ip: Ipv4Addr::UNSPECIFIED,
        port: 9443,
        advertise_address: Some("worker.example".into()),
    };
    let origin = explicit_daemon_origin("https://daemon.example:443/").unwrap();
    let command = worker_command(std::path::Path::new("nemo-relay"), &origin, &bootstrap);
    let arguments = command
        .as_std()
        .get_args()
        .map(|argument| argument.to_string_lossy().into_owned())
        .collect::<Vec<_>>();
    assert_eq!(
        arguments,
        [
            "daemon",
            "worker",
            "--daemon-address",
            "https://daemon.example:443",
            "--bind",
            "0.0.0.0",
            "--port",
            "9443",
            "--advertise-address",
            "worker.example",
        ]
    );
}

#[tokio::test]
async fn ready_directives_complete_without_spawning_or_polling() {
    let mut lease = test_lease("http://127.0.0.1:1".into());
    make_route_ready(&mut lease, BrokerDirective::UsePassThrough)
        .await
        .unwrap();
    make_route_ready(
        &mut lease,
        BrokerDirective::ReuseWorker {
            endpoint: "http://127.0.0.1:2".into(),
            worker: None,
        },
    )
    .await
    .unwrap();
}

fn test_lease(daemon_origin: String) -> McpSession {
    McpSession {
        client: control_client().expect("client"),
        daemon_origin,
        route_credential: RouteCredential::parse(
            "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA".into(),
        )
        .expect("route credential"),
        identity: MachineIdentity::generate().expect("identity").identity,
        session_id: "mcp-test-session".into(),
        session_token: SensitiveString::new("session-secret").expect("session token"),
        sequence: 0,
        publication_cleanup: false,
        idle_retention: false,
        retained_activation_id: None,
        worker_exit_report: false,
        watched_worker: None,
        reused_worker: None,
    }
}

#[tokio::test]
async fn legacy_startup_is_not_replayed_after_mcp_initialization() {
    use futures_util::StreamExt;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let (shutdown, stop) = tokio::sync::watch::channel(Shutdown::Running);
    let (finished, finish) = tokio::sync::oneshot::channel();
    let server = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        let mut socket = tokio_tungstenite::accept_async(stream).await.unwrap();
        let unsolicited = tokio::time::timeout(Duration::from_millis(300), socket.next()).await;
        shutdown.send(Shutdown::Normal).unwrap();
        assert!(
            unsolicited.is_err(),
            "legacy MCP replayed its completed startup instead of waiting for a new directive"
        );
        let _ = finish.await;
    });
    let mut lease = test_lease(origin);
    assert!(!lease.publication_cleanup);
    lease
        .client
        .connect(&lease.daemon_origin, ComponentRole::Mcp)
        .await
        .unwrap();
    // An older daemon's startup grant has already completed before MCP begins serving stdio.
    let initial = BrokerDirective::LaunchWorker {
        activation_id: crate::daemon::common::control::random_secret(16).unwrap(),
        activation_token: SensitiveString::new("completed-startup-grant").unwrap(),
        deadline_unix_ms: u64::MAX,
        bind_ip: Ipv4Addr::LOCALHOST,
        port: 0,
        advertise_address: None,
    };
    let result = tokio::time::timeout(
        Duration::from_secs(2),
        maintain_session(&mut lease, initial, stop),
    )
    .await;
    let _ = finished.send(());
    server.await.unwrap();
    result.unwrap().unwrap();
}

#[tokio::test]
async fn worker_activation_failure_sends_sequence_one_and_propagates_socket_rejection() {
    use crate::daemon::common::socket::Request;
    use futures_util::{SinkExt, StreamExt};
    use tokio_tungstenite::tungstenite::Message;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let activation_id = crate::daemon::common::control::random_secret(16).unwrap();
    let expected_activation_id = activation_id.clone();
    let server = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        let mut socket = tokio_tungstenite::accept_async(stream).await.unwrap();
        let message = socket.next().await.unwrap().unwrap();
        let request: Request = serde_json::from_str(message.to_text().unwrap()).unwrap();
        let ControlCommand::ActivationFailed(payload) = request.command else {
            panic!("activation failure expected")
        };
        assert_eq!(payload.sequence, 1);
        assert_eq!(payload.session_id, "mcp-test-session");
        assert_eq!(payload.payload.activation_id, expected_activation_id);
        assert_eq!(
            payload.payload.failure_reason,
            WorkerActivationFailureReason::WorkerExitedBeforeReady
        );
        assert!(payload.validate_payload_hash());
        let response = Event::Reply {
            request_id: request.request_id,
            status: 500,
            payload: serde_json::json!({"error":{"message":"activation failure rejected"}}),
        };
        socket
            .send(Message::Text(
                serde_json::to_string(&response).unwrap().into(),
            ))
            .await
            .unwrap();
    });
    let mut lease = test_lease(origin);
    lease
        .client
        .connect(&lease.daemon_origin, ComponentRole::Mcp)
        .await
        .unwrap();
    // The unit-test executable rejects the worker CLI arguments and exits before readiness.
    let directive = BrokerDirective::LaunchWorker {
        activation_id,
        activation_token: SensitiveString::new("secret").unwrap(),
        deadline_unix_ms: u64::MAX,
        bind_ip: Ipv4Addr::LOCALHOST,
        port: 0,
        advertise_address: None,
    };
    let error = tokio::time::timeout(
        Duration::from_secs(5),
        make_route_ready(&mut lease, directive),
    )
    .await
    .unwrap()
    .unwrap_err();
    assert!(
        error.to_string().contains("activation failure rejected"),
        "{error}"
    );
    server.await.unwrap();
}

#[cfg(unix)]
#[test]
fn detached_worker_launcher_fixture() {
    let Some(path) = std::env::var_os("NEMO_RELAY_TEST_DETACHED_WORKER_PID") else {
        return;
    };
    let mut command = std::process::Command::new("sleep");
    command
        .arg("30")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    crate::process::detached::configure_detached(&mut command);
    let mut child = command.spawn().unwrap();
    std::fs::write(path, child.id().to_string()).unwrap();
    child.wait().unwrap();
}

#[cfg(unix)]
#[tokio::test]
async fn launcher_process_group_cleanup_preserves_detached_worker() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("worker.pid");
    let mut command = Command::new(std::env::current_exe().unwrap());
    command
        .args([
            "--exact",
            "daemon::mcp::tests::detached_worker_launcher_fixture",
            "--nocapture",
        ])
        .env("NEMO_RELAY_TEST_DETACHED_WORKER_PID", &path)
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let mut launcher = crate::process::SupervisedChild::spawn(&mut command)
        .await
        .unwrap();
    let worker = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if let Ok(pid) = std::fs::read_to_string(&path)
                && let Ok(pid) = pid.parse::<i32>()
            {
                break pid;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(unsafe { libc::getsid(worker) }, worker);
    launcher.terminate().await.unwrap();
    let alive = unsafe { libc::kill(worker, 0) };
    unsafe {
        libc::kill(worker, libc::SIGKILL);
    }
    assert_eq!(
        alive, 0,
        "launcher group cleanup must not terminate its detached worker"
    );
}

#[cfg(unix)]
#[test]
#[expect(
    clippy::zombie_processes,
    reason = "the leader exits and leaves its child behind in the process group"
)]
fn exiting_worker_leader_fixture() {
    if std::env::var_os("NEMO_RELAY_TEST_EXITING_LEADER_FIXTURE").is_none() {
        return;
    }
    let child = std::process::Command::new("sleep")
        .arg("600")
        .spawn()
        .unwrap();
    println!("{}", child.id());
}

#[cfg(unix)]
#[tokio::test]
async fn reaping_an_exited_worker_leader_signals_its_group_first() {
    use tokio::io::AsyncBufReadExt as _;
    let mut command = Command::new(std::env::current_exe().unwrap());
    command
        .args([
            "--exact",
            "daemon::mcp::tests::exiting_worker_leader_fixture",
            "--nocapture",
        ])
        .env("NEMO_RELAY_TEST_EXITING_LEADER_FIXTURE", "1")
        .stdout(std::process::Stdio::piped())
        .process_group(0);
    let mut child = command.spawn().unwrap();
    let stdout = child.stdout.take().unwrap();
    let mut worker = WorkerChild::try_from(child).unwrap();
    let mut lines = tokio::io::BufReader::new(stdout).lines();
    loop {
        let line = lines
            .next_line()
            .await
            .unwrap()
            .expect("the fixture prints its child pid");
        if line.trim().parse::<libc::pid_t>().is_ok() {
            break;
        }
    }
    let status = worker
        .wait_for_exit(Duration::from_secs(10))
        .await
        .unwrap()
        .expect("the leader exits on its own");
    assert!(status.success());
    tokio::time::timeout(Duration::from_secs(5), async {
        while lines.next_line().await.unwrap().is_some() {}
    })
    .await
    .expect("the grandchild holding the pipe dies with the worker group");
    worker.start_kill().unwrap();
}

#[cfg(windows)]
#[test]
fn detached_windows_worker_process_fixture() {
    if std::env::var_os("NEMO_RELAY_TEST_WINDOWS_DETACHED_WORKER").is_some() {
        std::thread::sleep(Duration::from_secs(30));
    }
}

#[cfg(windows)]
fn windows_worker_fixture_logging(path: &std::path::Path) -> nemo_relay_logging::LoggingRuntime {
    use nemo_relay_logging::{
        FileLogSinkConfig, LogFormat, LogLevel, LogSinkConfig, LoggingConfig, init_logging,
    };
    init_logging(&LoggingConfig {
        level: LogLevel::Info,
        stderr_enabled: false,
        sinks: vec![LogSinkConfig::File(FileLogSinkConfig {
            path: path.to_owned(),
            level: LogLevel::Info,
            format: LogFormat::Jsonl,
            ..FileLogSinkConfig::default()
        })],
        ..LoggingConfig::default()
    })
    .unwrap()
}

#[cfg(windows)]
#[test]
fn detached_windows_worker_launcher_fixture() {
    let Some(path) = std::env::var_os("NEMO_RELAY_TEST_WINDOWS_DETACHED_PID") else {
        return;
    };
    let path = std::path::PathBuf::from(path);
    let mut command = std::process::Command::new(std::env::current_exe().unwrap());
    command
        .args([
            "--exact",
            "daemon::mcp::tests::detached_windows_worker_process_fixture",
        ])
        .env("NEMO_RELAY_TEST_WINDOWS_DETACHED_WORKER", "1");
    let stderr = std::fs::File::create(path.with_extension("stderr")).unwrap();
    if std::env::var_os("NEMO_RELAY_TEST_WINDOWS_EXPECT_SPAWN_ERROR").is_some() {
        let error = crate::process::detached::spawn_worker_detached(&command, &stderr)
            .err()
            .expect("a UI-restricted job that denies breakaway rejects the launch");
        std::fs::write(path.with_extension("error"), error.to_string()).unwrap();
        return;
    }
    if std::env::var_os("NEMO_RELAY_TEST_WINDOWS_EXPECT_BREAKAWAY_DENIED").is_some() {
        let logging = windows_worker_fixture_logging(&path.with_extension("jsonl"));
        let (child, _bootstrap) =
            crate::process::detached::spawn_worker_detached(&command, &stderr).unwrap();
        logging.shutdown();
        std::fs::write(path.with_extension("pid"), child.id().to_string()).unwrap();
        return;
    }
    let (child, _bootstrap) =
        crate::process::detached::spawn_worker_detached(&command, &stderr).unwrap();
    std::fs::write(path, child.id().to_string()).unwrap();
    std::thread::sleep(Duration::from_secs(30));
}

#[cfg(windows)]
#[tokio::test]
async fn launcher_job_cleanup_preserves_explicitly_detached_worker() {
    use windows_sys::Win32::Foundation::{CloseHandle, WAIT_TIMEOUT};
    use windows_sys::Win32::System::Threading::{
        OpenProcess, PROCESS_SYNCHRONIZE, PROCESS_TERMINATE, TerminateProcess, WaitForSingleObject,
    };
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("worker.pid");
    let mut command = Command::new(std::env::current_exe().unwrap());
    let launcher_stderr = path.with_extension("launcher.stderr");
    command
        .args([
            "--exact",
            "daemon::mcp::tests::detached_windows_worker_launcher_fixture",
            "--nocapture",
        ])
        .env("NEMO_RELAY_TEST_WINDOWS_DETACHED_PID", &path)
        .stdout(Stdio::null())
        .stderr(std::fs::File::create(&launcher_stderr).unwrap());
    let mut launcher = crate::process::SupervisedChild::spawn(&mut command)
        .await
        .unwrap();
    let worker = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if let Ok(pid) = std::fs::read_to_string(&path)
                && let Ok(pid) = pid.parse::<u32>()
            {
                break pid;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap_or_else(|error| {
        panic!(
            "worker launcher did not report its child: {error}: {}",
            std::fs::read_to_string(&launcher_stderr).unwrap_or_default()
        )
    });
    // SAFETY: OpenProcess returns a separately owned handle, closed after cleanup below.
    let handle = unsafe { OpenProcess(PROCESS_TERMINATE | PROCESS_SYNCHRONIZE, 0, worker) };
    assert!(!handle.is_null());
    launcher.terminate().await.unwrap();
    // SAFETY: The live handle has synchronization and termination rights.
    let alive = unsafe { WaitForSingleObject(handle, 0) };
    unsafe {
        TerminateProcess(handle, 1);
        WaitForSingleObject(handle, 5000);
        CloseHandle(handle);
    }
    assert_eq!(
        alive, WAIT_TIMEOUT,
        "Relay Job cleanup killed a worker that requested breakaway"
    );
}

#[cfg(windows)]
#[tokio::test]
async fn restrictive_external_job_fixture() {
    use std::os::windows::io::{FromRawHandle, OwnedHandle};
    use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, IsProcessInJob,
    };
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_SYNCHRONIZE,
        PROCESS_TERMINATE, TerminateProcess, WaitForSingleObject,
    };
    let Some(path) = std::env::var_os("NEMO_RELAY_TEST_WINDOWS_EXTERNAL_JOB") else {
        return;
    };
    // This fixture runs in a separate process; its default job disallows all breakaway.
    // SAFETY: Null arguments create a private job. The owned handle closes it once.
    let raw_job = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
    assert!(!raw_job.is_null());
    let _job = unsafe { OwnedHandle::from_raw_handle(raw_job) };
    assert_ne!(
        unsafe { AssignProcessToJobObject(raw_job, GetCurrentProcess()) },
        0
    );
    let path = std::path::PathBuf::from(path);
    let logging = windows_worker_fixture_logging(&path.with_extension("failed.jsonl"));
    let missing_worker = std::process::Command::new(path.with_extension("missing.exe"));
    let stderr = std::fs::File::create(path.with_extension("failed.stderr")).unwrap();
    assert!(crate::process::detached::spawn_worker_detached(&missing_worker, &stderr).is_err());
    logging.shutdown();
    let launcher_args = [
        "--exact",
        "daemon::mcp::tests::detached_windows_worker_launcher_fixture",
    ];
    for (label, supervised) in [("direct", false), ("nested", true)] {
        let base = path.with_file_name(label);
        if supervised {
            let mut command = Command::new(std::env::current_exe().unwrap());
            command
                .args(launcher_args)
                .env("NEMO_RELAY_TEST_WINDOWS_DETACHED_PID", &base)
                .env("NEMO_RELAY_TEST_WINDOWS_EXPECT_BREAKAWAY_DENIED", "1")
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            let mut launcher = crate::process::SupervisedChild::spawn(&mut command)
                .await
                .unwrap();
            assert!(launcher.wait().await.unwrap().success());
        } else {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(launcher_args)
                .env("NEMO_RELAY_TEST_WINDOWS_DETACHED_PID", &base)
                .env("NEMO_RELAY_TEST_WINDOWS_EXPECT_BREAKAWAY_DENIED", "1")
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .unwrap();
            assert!(status.success());
        }
        let worker_pid: u32 = std::fs::read_to_string(base.with_extension("pid"))
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        // SAFETY: OpenProcess returns a separately owned handle, closed after the checks below.
        let worker = unsafe {
            OpenProcess(
                PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_TERMINATE | PROCESS_SYNCHRONIZE,
                0,
                worker_pid,
            )
        };
        assert!(!worker.is_null());
        let mut in_job = 0;
        // SAFETY: Both handles are live and the output pointer is valid.
        let queried = unsafe { IsProcessInJob(worker, raw_job, &mut in_job) };
        // SAFETY: The handle has termination rights.
        let terminated = unsafe { TerminateProcess(worker, 1) };
        // SAFETY: The handle has synchronization rights and is still open.
        let waited = unsafe { WaitForSingleObject(worker, 5000) };
        // SAFETY: The handle was opened above and is not used after this call.
        unsafe { CloseHandle(worker) };
        assert_ne!(queried, 0);
        assert_ne!(
            in_job, 0,
            "{label} worker escaped the restrictive parent job"
        );
        assert_ne!(terminated, 0);
        assert_eq!(waited, WAIT_OBJECT_0);
    }
    std::fs::write(path, "host_scoped").unwrap();
}

#[cfg(windows)]
#[test]
fn ui_limited_external_job_fixture() {
    use std::ffi::{OsString, c_void};
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::io::{FromRawHandle, OwnedHandle};
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
    use windows_sys::Win32::System::JobObjects::{
        CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, JOB_OBJECT_UILIMIT_HANDLES,
        JOBOBJECT_BASIC_UI_RESTRICTIONS, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JobObjectBasicUIRestrictions, JobObjectExtendedLimitInformation, SetInformationJobObject,
    };
    use windows_sys::Win32::System::Threading::{
        CREATE_BREAKAWAY_FROM_JOB, CREATE_UNICODE_ENVIRONMENT, CreateProcessW,
        DeleteProcThreadAttributeList, EXTENDED_STARTUPINFO_PRESENT, GetExitCodeProcess,
        InitializeProcThreadAttributeList, PROC_THREAD_ATTRIBUTE_JOB_LIST, PROCESS_INFORMATION,
        STARTUPINFOEXW, UpdateProcThreadAttribute, WaitForSingleObject,
    };
    let Some(path) = std::env::var_os("NEMO_RELAY_TEST_WINDOWS_UI_LIMITED_JOB") else {
        return;
    };
    let path = std::path::PathBuf::from(path);
    // SAFETY: Null arguments create a private job. The owned handle closes it once.
    let raw_job = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
    assert!(!raw_job.is_null());
    // SAFETY: CreateJobObjectW returned an owned handle.
    let _job = unsafe { OwnedHandle::from_raw_handle(raw_job) };
    let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    // SAFETY: The job handle is live and the buffer matches the information class.
    let limited = unsafe {
        SetInformationJobObject(
            raw_job,
            JobObjectExtendedLimitInformation,
            std::ptr::from_ref(&limits).cast(),
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        )
    };
    assert_ne!(limited, 0, "{}", std::io::Error::last_os_error());
    let restrictions = JOBOBJECT_BASIC_UI_RESTRICTIONS {
        UIRestrictionsClass: JOB_OBJECT_UILIMIT_HANDLES,
    };
    // SAFETY: The job handle is live and the buffer matches the information class.
    let restricted = unsafe {
        SetInformationJobObject(
            raw_job,
            JobObjectBasicUIRestrictions,
            std::ptr::from_ref(&restrictions).cast(),
            std::mem::size_of::<JOBOBJECT_BASIC_UI_RESTRICTIONS>() as u32,
        )
    };
    assert_ne!(restricted, 0, "{}", std::io::Error::last_os_error());

    let mut attribute_bytes = 0;
    // SAFETY: A null first call obtains the required allocation size.
    unsafe { InitializeProcThreadAttributeList(std::ptr::null_mut(), 1, 0, &mut attribute_bytes) };
    let mut attribute_storage =
        vec![0_usize; attribute_bytes.div_ceil(std::mem::size_of::<usize>())];
    let attribute_list = attribute_storage.as_mut_ptr().cast::<c_void>();
    // SAFETY: The aligned allocation has the size returned by the sizing call.
    let initialized =
        unsafe { InitializeProcThreadAttributeList(attribute_list, 1, 0, &mut attribute_bytes) };
    assert_ne!(initialized, 0, "{}", std::io::Error::last_os_error());
    let job_list = [raw_job];
    // SAFETY: `job_list` holds the live job handle until the attribute list is deleted.
    let updated = unsafe {
        UpdateProcThreadAttribute(
            attribute_list,
            0,
            PROC_THREAD_ATTRIBUTE_JOB_LIST as usize,
            job_list.as_ptr().cast(),
            std::mem::size_of::<HANDLE>(),
            std::ptr::null_mut(),
            std::ptr::null(),
        )
    };
    assert_ne!(updated, 0, "{}", std::io::Error::last_os_error());

    let exe = std::env::current_exe().unwrap();
    let mut command_line: Vec<u16> = format!(
        "\"{}\" --exact daemon::mcp::tests::detached_windows_worker_launcher_fixture",
        exe.display()
    )
    .encode_utf16()
    .collect();
    command_line.push(0);
    let mut environment = Vec::new();
    for (key, value) in std::env::vars_os().chain([
        (
            OsString::from("NEMO_RELAY_TEST_WINDOWS_DETACHED_PID"),
            path.clone().into_os_string(),
        ),
        (
            OsString::from("NEMO_RELAY_TEST_WINDOWS_EXPECT_SPAWN_ERROR"),
            OsString::from("1"),
        ),
    ]) {
        environment.extend(key.encode_wide());
        environment.push(u16::from(b'='));
        environment.extend(value.encode_wide());
        environment.push(0);
    }
    environment.push(0);
    let mut startup = STARTUPINFOEXW::default();
    startup.StartupInfo.cb = std::mem::size_of::<STARTUPINFOEXW>() as u32;
    startup.lpAttributeList = attribute_list;
    let mut process = PROCESS_INFORMATION::default();
    // SAFETY: Every pointer references initialized storage that remains live for this call.
    let created = unsafe {
        CreateProcessW(
            std::ptr::null(),
            command_line.as_mut_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            0,
            CREATE_BREAKAWAY_FROM_JOB | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT,
            environment.as_mut_ptr().cast(),
            std::ptr::null(),
            (&raw const startup).cast(),
            &mut process,
        )
    };
    let create_error = std::io::Error::last_os_error();
    // SAFETY: The attribute list was initialized above and is unused after this call.
    unsafe { DeleteProcThreadAttributeList(attribute_list) };
    assert_ne!(created, 0, "{create_error}");
    // SAFETY: The process handle is owned until closed below.
    let waited = unsafe { WaitForSingleObject(process.hProcess, 20_000) };
    let mut exit_code = 0;
    // SAFETY: The process handle is live and the output pointer is valid.
    let queried = unsafe { GetExitCodeProcess(process.hProcess, &mut exit_code) };
    // SAFETY: Both handles were returned by CreateProcessW and are unused after this point.
    unsafe {
        CloseHandle(process.hThread);
        CloseHandle(process.hProcess);
    }
    assert_eq!(waited, WAIT_OBJECT_0);
    assert_ne!(queried, 0);
    assert_eq!(exit_code, 0, "the launcher fixture must exit cleanly");
    let error = std::fs::read_to_string(path.with_extension("error")).unwrap();
    assert!(
        error.contains("UI restrictions and denies breakaway"),
        "{error}"
    );
    std::fs::write(path, "ui_limited").unwrap();
}

#[cfg(windows)]
#[tokio::test]
async fn worker_launch_from_a_ui_limited_job_reports_the_limitation() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("result");
    let output = tokio::time::timeout(
        Duration::from_secs(30),
        Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "daemon::mcp::tests::ui_limited_external_job_fixture",
            ])
            .env("NEMO_RELAY_TEST_WINDOWS_UI_LIMITED_JOB", &path)
            .kill_on_drop(true)
            .output(),
    )
    .await
    .unwrap()
    .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "ui_limited");
    let error = std::fs::read_to_string(path.with_extension("error")).unwrap();
    assert!(
        error.contains("UI restrictions and denies breakaway"),
        "{error}"
    );
}

#[cfg(windows)]
#[tokio::test]
async fn worker_starts_without_escaping_restrictive_external_parent_job() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("result");
    let output = tokio::time::timeout(
        Duration::from_secs(20),
        Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "daemon::mcp::tests::restrictive_external_job_fixture",
            ])
            .env("NEMO_RELAY_TEST_WINDOWS_EXTERNAL_JOB", &path)
            .output(),
    )
    .await
    .unwrap()
    .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "host_scoped");
    let lifetime_warnings = |file: &str| -> Vec<serde_json::Value> {
        std::fs::read_to_string(path.with_file_name(file))
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .filter(|record: &serde_json::Value| record["event"] == "worker_lifetime_limited")
            .collect()
    };
    let direct = lifetime_warnings("direct.jsonl");
    assert_eq!(
        direct.len(),
        1,
        "a launcher whose own job denies breakaway warns once"
    );
    assert_eq!(
        direct[0]["fields"]["reason"],
        "windows_job_breakaway_denied"
    );
    assert!(
        lifetime_warnings("nested.jsonl").is_empty(),
        "a launcher whose own job permits breakaway cannot observe the external job"
    );
    assert!(
        lifetime_warnings("result.failed.jsonl").is_empty(),
        "failed launches must not emit a worker lifetime warning"
    );
}

#[test]
fn a_credential_rejection_after_reconnect_keeps_serving_without_a_route() {
    assert!(matches!(
        control_end(Err(CliError::RouteCredentialRejected(
            "route token limit reached".into()
        ))),
        ControlEnd::ServeWithoutRoute
    ));
    // Every other ending keeps its previous behavior.
    assert!(matches!(control_end(Ok(())), ControlEnd::Finish(Ok(()))));
    assert!(matches!(
        control_end(Err(CliError::Launch(
            "control reconnect grace period expired".into()
        ))),
        ControlEnd::Finish(Err(CliError::Launch(_)))
    ));
}

/// The launching MCP keeps the published worker's handle so a crash is seen at once, not after
/// the broker's reconnect grace.
#[tokio::test]
async fn launcher_sees_its_published_worker_exit() {
    use tokio::io::AsyncWriteExt as _;
    let (mut child, _address) = pending_worker_fixture().await;
    child.published = true;
    let mut stdin = child.child.take_stdin().unwrap();
    let mut lease = test_lease("http://127.0.0.1:9".into());
    lease.worker_exit_report = true;
    assert_eq!(
        take_exited_worker(&mut lease),
        None,
        "nothing is watched yet"
    );
    lease.watched_worker = Some(("activation-1".to_owned(), child));
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(
        take_exited_worker(&mut lease),
        None,
        "a running worker is not reported"
    );
    assert!(lease.watched_worker.is_some());
    stdin.write_all(b"\n").await.unwrap();
    drop(stdin);
    let activation_id = tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            if let Some(activation_id) = take_exited_worker(&mut lease) {
                return activation_id;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .expect("the worker exit is seen");
    assert_eq!(activation_id, "activation-1");
    assert!(lease.watched_worker.is_none(), "an exit is reported once");
}

/// A child that has already exited, standing in for a crashed worker.
async fn exited_worker_child() -> ActivationChild {
    let mut command = Command::new(std::env::current_exe().unwrap());
    command
        .args(["--exact", "daemon::mcp::tests::no_such_test"])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    #[cfg(unix)]
    command.process_group(0);
    let mut child = WorkerChild::try_from(command.spawn().unwrap()).unwrap();
    child
        .wait_for_exit(Duration::from_secs(10))
        .await
        .unwrap()
        .expect("the stand-in worker exits");
    ActivationChild {
        child,
        published: true,
        publication_uncertain: false,
    }
}

async fn reply(
    socket: &mut tokio_tungstenite::WebSocketStream<tokio::net::TcpStream>,
    request_id: String,
    status: u16,
    payload: serde_json::Value,
) {
    use futures_util::SinkExt;
    let response = Event::Reply {
        request_id,
        status,
        payload,
    };
    socket
        .send(tokio_tungstenite::tungstenite::Message::Text(
            serde_json::to_string(&response).unwrap().into(),
        ))
        .await
        .unwrap();
}

/// The MCP spends a crashed worker's reconnect grace inside `supervise_route`, so the exit must be
/// reported from there; a real SIGKILL run waited the full 30 s when only the idle loop checked.
#[tokio::test]
async fn supervise_route_reports_a_dead_watched_worker() {
    use crate::daemon::common::socket::Request;
    use futures_util::StreamExt;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let (shutdown, mut stop) = tokio::sync::watch::channel(Shutdown::Running);
    let server = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        let mut socket = tokio_tungstenite::accept_async(stream).await.unwrap();
        let message = socket.next().await.unwrap().unwrap();
        let request: Request = serde_json::from_str(message.to_text().unwrap()).unwrap();
        let ControlCommand::WorkerExited(report) = request.command else {
            panic!("worker exit report expected")
        };
        assert_eq!(report.sequence, 1);
        assert_eq!(report.payload.activation_id, "activation-1");
        assert!(report.validate_payload_hash());
        reply(
            &mut socket,
            request.request_id,
            204,
            serde_json::Value::Null,
        )
        .await;
        shutdown.send(Shutdown::Normal).unwrap();
        let _ = socket.next().await;
    });
    let mut lease = test_lease(origin);
    lease
        .client
        .connect(&lease.daemon_origin, ComponentRole::Mcp)
        .await
        .unwrap();
    lease.worker_exit_report = true;
    lease.watched_worker = Some(("activation-1".into(), exited_worker_child().await));
    tokio::time::timeout(
        Duration::from_secs(5),
        supervise_route(
            &mut lease,
            BrokerDirective::WaitForWorker {
                retry_after_ms: 1_000,
            },
            Some(&mut stop),
        ),
    )
    .await
    .expect("the report is sent while waiting for the broker")
    .unwrap();
    assert!(lease.watched_worker.is_none(), "an exit is reported once");
    server.abort();
}

fn reuse_directive(activation_id: &str, process: WorkerProcess) -> BrokerDirective {
    BrokerDirective::ReuseWorker {
        endpoint: "http://127.0.0.1:2".into(),
        worker: Some(ReusedWorker {
            activation_id: activation_id.into(),
            process,
        }),
    }
}

fn worker_process(child: &ActivationChild) -> WorkerProcess {
    let pid = match &child.child {
        WorkerChild::Local { child, .. } => child.id().unwrap(),
        #[cfg(windows)]
        WorkerChild::Detached { .. } => unreachable!("fixtures are local children"),
    };
    WorkerProcess {
        pid,
        start_identity: crate::bootstrap::state::process_identity(pid).unwrap(),
        pid_namespace: crate::process::exit_watch::pid_namespace().unwrap(),
    }
}

/// Once the launching MCP has exited, an MCP that only reused the worker is the one left to see
/// it crash; without its report the route waits out the broker's reconnect grace.
#[tokio::test]
async fn an_mcp_reports_the_exit_of_a_worker_it_reused() {
    use crate::daemon::common::socket::Request;
    use futures_util::StreamExt;

    if !host_can_watch_processes() {
        return;
    }
    let (mut child, _address) = pending_worker_fixture().await;
    let stdin = child.child.take_stdin().unwrap();
    let directive = reuse_directive("activation-1", worker_process(&child));
    let (watch, watching) = tokio::sync::oneshot::channel();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let (shutdown, mut stop) = tokio::sync::watch::channel(Shutdown::Running);
    let server = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        let mut socket = tokio_tungstenite::accept_async(stream).await.unwrap();
        // A live worker is never reported.
        watching.await.unwrap();
        assert!(
            tokio::time::timeout(Duration::from_millis(500), socket.next())
                .await
                .is_err()
        );
        drop(stdin);
        let message = socket.next().await.unwrap().unwrap();
        let request: Request = serde_json::from_str(message.to_text().unwrap()).unwrap();
        let ControlCommand::WorkerExited(report) = request.command else {
            panic!("worker exit report expected")
        };
        assert_eq!(report.payload.activation_id, "activation-1");
        reply(
            &mut socket,
            request.request_id,
            204,
            serde_json::Value::Null,
        )
        .await;
        shutdown.send(Shutdown::Normal).unwrap();
        let _ = socket.next().await;
    });
    let mut lease = test_lease(origin);
    lease
        .client
        .connect(&lease.daemon_origin, ComponentRole::Mcp)
        .await
        .unwrap();
    lease.worker_exit_report = true;
    supervise_route(&mut lease, directive, None).await.unwrap();
    watch.send(()).unwrap();
    let waiting = BrokerDirective::WaitForWorker {
        retry_after_ms: 1_000,
    };
    tokio::time::timeout(
        Duration::from_secs(10),
        supervise_route(&mut lease, waiting, Some(&mut stop)),
    )
    .await
    .expect("the exit is reported while waiting for the broker")
    .unwrap();
    assert!(lease.reused_worker.is_none(), "an exit is reported once");
    server.abort();
}

/// Anything short of the exact live process keeps the broker's reconnect grace: a reused PID, a
/// worker in another PID namespace, a worker or daemon that sends no process, and a daemon that
/// would not accept the report.
#[tokio::test]
async fn a_reused_worker_that_cannot_be_identified_is_not_watched() {
    let (mut child, _address) = pending_worker_fixture().await;
    let _stdin = child.child.take_stdin().unwrap();
    let process = worker_process(&child);
    let reused_pid = WorkerProcess {
        start_identity: process.start_identity + 1,
        ..process
    };
    let another_namespace = WorkerProcess {
        pid_namespace: process.pid_namespace + 1,
        ..process
    };
    let older_peer = BrokerDirective::ReuseWorker {
        endpoint: "http://127.0.0.1:2".into(),
        worker: None,
    };
    for (directive, accepts_reports) in [
        (reuse_directive("activation-1", reused_pid), true),
        (reuse_directive("activation-1", another_namespace), true),
        (older_peer, true),
        (reuse_directive("activation-1", process), false),
    ] {
        let mut lease = test_lease("http://127.0.0.1:9".into());
        lease.worker_exit_report = accepts_reports;
        supervise_route(&mut lease, directive.clone(), None)
            .await
            .unwrap();
        assert!(lease.reused_worker.is_none(), "{directive:?}");
    }
}

/// The launching MCP keeps its child handle, which also cleans up after the worker, and a
/// replacement launched by another MCP is watched instead of the worker it replaced. A directive
/// repeated after the exit must not drop the watch that is about to report it.
#[tokio::test]
async fn the_watch_follows_the_worker_on_the_route() {
    if !host_can_watch_processes() {
        return;
    }
    let (mut child, _address) = pending_worker_fixture().await;
    let stdin = child.child.take_stdin().unwrap();
    let process = worker_process(&child);
    let mut lease = test_lease("http://127.0.0.1:9".into());
    lease.worker_exit_report = true;
    lease.watched_worker = Some(("launched-here".into(), child));
    supervise_route(&mut lease, reuse_directive("launched-here", process), None)
        .await
        .unwrap();
    assert!(lease.watched_worker.is_some());
    assert!(lease.reused_worker.is_none());
    for activation_id in ["launched-elsewhere", "its-replacement"] {
        supervise_route(&mut lease, reuse_directive(activation_id, process), None)
            .await
            .unwrap();
        let watched = lease.reused_worker.as_ref().map(|(id, _)| id.as_str());
        assert_eq!(watched, Some(activation_id));
    }
    drop(stdin);
    let (_, child) = lease.watched_worker.as_mut().unwrap();
    let exited = child.child.wait_for_exit(Duration::from_secs(10)).await;
    assert!(exited.unwrap().is_some());
    supervise_route(
        &mut lease,
        reuse_directive("its-replacement", process),
        None,
    )
    .await
    .unwrap();
    assert_eq!(
        take_exited_worker(&mut lease).as_deref(),
        Some("its-replacement")
    );
}

/// The worker's control socket can close a moment after the process exits, so a refusal for a
/// still-connected worker is retried with the next sequence number.
#[tokio::test]
async fn worker_exit_report_retries_while_the_worker_control_is_still_connected() {
    use crate::daemon::common::socket::Request;
    use futures_util::StreamExt;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        let mut socket = tokio_tungstenite::accept_async(stream).await.unwrap();
        let mut sequences = Vec::new();
        for attempt in 0..2 {
            let message = socket.next().await.unwrap().unwrap();
            let request: Request = serde_json::from_str(message.to_text().unwrap()).unwrap();
            let ControlCommand::WorkerExited(report) = request.command else {
                panic!("worker exit report expected")
            };
            sequences.push(report.sequence);
            if attempt == 0 {
                let refusal =
                    serde_json::json!({"error": {"message": "worker control is still connected"}});
                reply(&mut socket, request.request_id, 409, refusal).await;
            } else {
                reply(
                    &mut socket,
                    request.request_id,
                    204,
                    serde_json::Value::Null,
                )
                .await;
            }
        }
        sequences
    });
    let mut lease = test_lease(origin);
    lease
        .client
        .connect(&lease.daemon_origin, ComponentRole::Mcp)
        .await
        .unwrap();
    tokio::time::timeout(
        Duration::from_secs(5),
        report_worker_exited(&mut lease, "activation-1"),
    )
    .await
    .expect("the retry finishes");
    assert_eq!(server.await.unwrap(), vec![1, 2]);
    assert_eq!(lease.sequence, 2);
}

/// When the broker answers a launch cleanup with `Published`, the launcher keeps the child so it
/// can report the worker's exit later instead of dropping the handle.
#[tokio::test]
async fn published_launch_cleanup_hands_the_child_back() {
    use crate::daemon::common::socket::Request;
    use futures_util::StreamExt;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        let mut socket = tokio_tungstenite::accept_async(stream).await.unwrap();
        let message = socket.next().await.unwrap().unwrap();
        let request: Request = serde_json::from_str(message.to_text().unwrap()).unwrap();
        let ControlCommand::CancelActivation(cancel) = request.command else {
            panic!("activation cancellation expected")
        };
        assert_eq!(cancel.payload.activation_id, "activation-1");
        reply(
            &mut socket,
            request.request_id,
            200,
            serde_json::json!("published"),
        )
        .await;
        let _ = socket.next().await;
    });
    let mut lease = test_lease(origin);
    lease.publication_cleanup = true;
    lease
        .client
        .connect(&lease.daemon_origin, ComponentRole::Mcp)
        .await
        .unwrap();
    let mut child = exited_worker_child().await;
    child.published = false;
    let mut launched: PendingLaunch =
        Some(("activation-1".into(), child, tokio::time::Instant::now()));
    let kept = tokio::time::timeout(
        Duration::from_secs(5),
        cleanup_pending_launch(&mut lease, &mut launched),
    )
    .await
    .unwrap()
    .unwrap();
    let (activation_id, child) = kept.expect("a published child is handed back");
    assert_eq!(activation_id, "activation-1");
    assert!(child.published);
    server.abort();
}

/// A daemon without `worker_exit_report_v1` would close the control connection on the command,
/// so a watched exit is dropped instead of reported after re-registering with such a daemon.
#[tokio::test]
async fn worker_exit_is_not_reported_without_the_daemon_capability() {
    let mut lease = test_lease("http://127.0.0.1:9".into());
    assert!(!lease.worker_exit_report);
    lease.watched_worker = Some(("activation-1".into(), exited_worker_child().await));
    assert_eq!(take_exited_worker(&mut lease), None);
    assert!(lease.watched_worker.is_none());
}

/// After an announced clean exit the broker has usually replaced the worker already; the MCP stops
/// at the first "not known" answer instead of retrying.
#[tokio::test]
async fn worker_exit_report_stops_when_the_worker_is_already_gone() {
    use crate::daemon::common::socket::Request;
    use futures_util::StreamExt;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        let mut socket = tokio_tungstenite::accept_async(stream).await.unwrap();
        let message = socket.next().await.unwrap().unwrap();
        let request: Request = serde_json::from_str(message.to_text().unwrap()).unwrap();
        assert!(matches!(request.command, ControlCommand::WorkerExited(_)));
        let gone = serde_json::json!({"error": {"message": "worker control is not known"}});
        reply(&mut socket, request.request_id, 404, gone).await;
        tokio::time::timeout(Duration::from_millis(500), socket.next())
            .await
            .is_err()
    });
    let mut lease = test_lease(origin);
    lease
        .client
        .connect(&lease.daemon_origin, ComponentRole::Mcp)
        .await
        .unwrap();
    tokio::time::timeout(
        Duration::from_secs(5),
        report_worker_exited(&mut lease, "activation-1"),
    )
    .await
    .expect("the report gives up at once");
    assert!(server.await.unwrap(), "no retry after the worker is gone");
    assert_eq!(lease.sequence, 1);
}

/// The report blocks directive handling, so a broker that never answers costs at most the report
/// window, not the control client's longer request timeout.
#[tokio::test]
async fn worker_exit_report_gives_up_within_its_window() {
    use futures_util::StreamExt;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let (received, mut frames) = tokio::sync::mpsc::unbounded_channel();
    let server = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        let mut socket = tokio_tungstenite::accept_async(stream).await.unwrap();
        // Read requests and never answer them.
        while socket.next().await.is_some() {
            let _ = received.send(());
        }
    });
    let mut lease = test_lease(origin);
    lease
        .client
        .connect(&lease.daemon_origin, ComponentRole::Mcp)
        .await
        .unwrap();
    let started = tokio::time::Instant::now();
    report_worker_exited(&mut lease, "activation-1").await;
    let waited = started.elapsed();
    assert!(
        waited < WORKER_EXIT_REPORT_WINDOW + Duration::from_millis(500),
        "the report waited {waited:?}"
    );
    assert!(
        waited >= WORKER_EXIT_REPORT_WINDOW - Duration::from_millis(100),
        "the report gave up early after {waited:?}"
    );
    assert!(frames.try_recv().is_ok(), "the report reached the broker");
    server.abort();
}

/// A report that times out has already spent its sequence number, so it must reach the broker
/// before the MCP's next request; the broker only accepts sequence numbers in order.
#[tokio::test]
async fn a_timed_out_worker_exit_report_keeps_its_place_before_the_next_request() {
    use crate::daemon::common::socket::Request;
    use futures_util::StreamExt;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let (received, mut sequences) = tokio::sync::mpsc::unbounded_channel();
    let server = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        let mut socket = tokio_tungstenite::accept_async(stream).await.unwrap();
        // Never answer, so the report runs out its window, then record what arrives in order.
        while let Some(Ok(message)) = socket.next().await {
            let Ok(text) = message.to_text() else {
                continue;
            };
            let request: Request = serde_json::from_str(text).unwrap();
            let sequence = match request.command {
                ControlCommand::WorkerExited(report) => ("worker_exited", report.sequence),
                ControlCommand::Release(release) => ("release", release.sequence),
                _ => continue,
            };
            let _ = received.send(sequence);
        }
    });
    let mut lease = test_lease(origin);
    lease
        .client
        .connect(&lease.daemon_origin, ComponentRole::Mcp)
        .await
        .unwrap();
    report_worker_exited(&mut lease, "activation-1").await;
    release(&mut lease).await;
    let mut arrived = Vec::new();
    while arrived.len() < 2 {
        let next = tokio::time::timeout(Duration::from_secs(10), sequences.recv())
            .await
            .expect("both requests reach the broker")
            .unwrap();
        arrived.push(next);
    }
    assert_eq!(arrived, vec![("worker_exited", 1), ("release", 2)]);
    server.abort();
}

#[cfg(target_vendor = "apple")]
#[test]
fn group_liveness_reports_live_members_and_ignores_zombies() {
    use std::os::unix::process::CommandExt;
    use std::time::{Duration, Instant};

    let mut zombie_only = std::process::Command::new("true")
        .process_group(0)
        .spawn()
        .unwrap();
    let mut mixed = std::process::Command::new("sh")
        .args(["-c", "sleep 600 >/dev/null 2>&1 & exit 0"])
        .process_group(0)
        .spawn()
        .unwrap();
    let zombie_group = zombie_only.id() as libc::pid_t;
    let mixed_group = mixed.id() as libc::pid_t;
    let deadline = Instant::now() + Duration::from_secs(10);
    while super::group_has_live_members(zombie_group).unwrap() {
        assert!(Instant::now() < deadline, "the zombie-only leader exits");
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(super::group_has_live_members(mixed_group).unwrap());
    // SAFETY: A negative PID addresses the test-owned process group and dereferences no memory.
    assert_eq!(unsafe { libc::kill(-mixed_group, libc::SIGKILL) }, 0);
    while super::group_has_live_members(mixed_group).unwrap() {
        assert!(
            Instant::now() < deadline,
            "the killed member leaves the group"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    zombie_only.wait().unwrap();
    mixed.wait().unwrap();
}
