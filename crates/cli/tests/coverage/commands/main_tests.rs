// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use clap::Parser;
use std::collections::HashSet;
use std::ffi::OsString;
#[cfg(unix)]
use std::io::{BufRead, BufReader};
use std::net::TcpListener;
use std::path::PathBuf;
#[cfg(unix)]
use std::process::{Command as ProcessCommand, Stdio};
#[cfg(unix)]
use std::time::{Duration, Instant};

use listeners::{Listener, Process, Protocol};

use super::serve::ServerArgs;
use super::*;
use crate::commands::configure::ConfigSubcommand;
use crate::commands::hook_forward::GatewayModeArg;
use crate::commands::model_pricing::{PricingScopeArgs, PricingSubcommand, PricingValidateCommand};
use crate::commands::plugins::{
    PluginsCommand, PluginsEditCommand, PluginsInspectCommand, PluginsListCommand,
    PluginsScopeArgs, PluginsSubcommand, PluginsValidateCommand,
};
use crate::commands::root::AgentArg;

#[test]
fn plugins_edit_treats_explicit_target_as_the_user_layer() {
    let config = PathBuf::from("/managed/config.toml");
    let server = crate::server::GatewayOverrides {
        config: Some(config),
        ..crate::server::GatewayOverrides::default()
    };

    let default = PluginsEditCommand::default();
    let request = plugins::edit_request(default, &server);
    assert_eq!(
        request.explicit_path,
        Some(PathBuf::from("/managed/plugins.toml"))
    );

    let server = crate::server::GatewayOverrides {
        config: Some(PathBuf::from("/managed/config.toml")),
        plugin_config_path: Some(PathBuf::from("/override/plugins.toml")),
        ..crate::server::GatewayOverrides::default()
    };
    let request = plugins::edit_request(PluginsEditCommand::default(), &server);
    assert_eq!(
        request.explicit_path,
        Some(PathBuf::from("/override/plugins.toml"))
    );

    let user = PluginsEditCommand {
        scope: PluginsScopeArgs {
            user: true,
            ..PluginsScopeArgs::default()
        },
    };
    let request = plugins::edit_request(user, &server);
    assert_eq!(
        request.explicit_path,
        Some(PathBuf::from("/override/plugins.toml"))
    );

    let global = PluginsEditCommand {
        scope: PluginsScopeArgs {
            global: true,
            ..PluginsScopeArgs::default()
        },
    };
    let request = plugins::edit_request(global, &server);
    assert_eq!(request.explicit_path, None);
}

#[test]
fn easy_path_setup_inherits_explicit_plugin_target() {
    let plugin_config_path = PathBuf::from("/managed/plugins.toml");
    let inherited = crate::server::GatewayOverrides {
        plugin_config_path: Some(plugin_config_path.clone()),
        ..crate::server::GatewayOverrides::default()
    };

    assert_eq!(
        run::easy_path_plugin_config_path(&inherited),
        Some(plugin_config_path)
    );
}

#[test]
fn operational_command_names_cover_logging_exempt_commands() {
    for (args, expected) in [
        (vec!["nemo-relay", "daemon"], "daemon"),
        (vec!["nemo-relay", "codex"], "codex"),
        (vec!["nemo-relay", "pi"], "pi"),
        (vec!["nemo-relay", "config"], "config"),
        (vec!["nemo-relay", "gateway", "start"], "gateway"),
        (vec!["nemo-relay", "gateway", "stop"], "gateway"),
        (vec!["nemo-relay", "uninstall", "pi"], "uninstall"),
    ] {
        let cli = Cli::try_parse_from(args).unwrap();
        assert_eq!(cli.command.unwrap().log_name(), expected);
    }
}

#[test]
fn command_scope_and_gateway_mode_conversions_cover_every_variant() {
    assert_eq!(
        crate::plugins::ConfigurationScope::from(PluginsScopeArgs {
            user: true,
            global: true,
        }),
        crate::plugins::ConfigurationScope::Invalid
    );
    assert_eq!(
        crate::plugins::ConfigurationScope::from(PricingScopeArgs {
            user: true,
            global: false,
        }),
        crate::plugins::ConfigurationScope::User
    );
    assert_eq!(
        crate::plugins::ConfigurationScope::from(PricingScopeArgs {
            user: false,
            global: true,
        }),
        crate::plugins::ConfigurationScope::Global
    );
    assert_eq!(
        crate::plugins::ConfigurationScope::from(PricingScopeArgs {
            user: true,
            global: true,
        }),
        crate::plugins::ConfigurationScope::Invalid
    );
    assert_eq!(
        crate::hooks::GatewayMode::from(GatewayModeArg::HookOnly),
        crate::hooks::GatewayMode::HookOnly
    );
    assert_eq!(
        crate::hooks::GatewayMode::from(GatewayModeArg::Passthrough),
        crate::hooks::GatewayMode::Passthrough
    );
}

#[test]
fn gateway_stop_uses_the_daemon_bind_and_parses_force() {
    let default = Cli::try_parse_from(["nemo-relay", "gateway", "stop"]).unwrap();
    assert_eq!(default.server.bind, None);
    assert_eq!(
        crate::server::automatic_gateway_binds().unwrap(),
        [
            "127.0.0.1:4040".parse().unwrap(),
            "127.0.0.1:47632".parse().unwrap()
        ]
    );

    let explicit = Cli::try_parse_from([
        "nemo-relay",
        "--bind",
        "127.0.0.1:47632",
        "gateway",
        "stop",
        "--force",
    ])
    .unwrap();
    assert_eq!(
        explicit.server.bind,
        Some("127.0.0.1:47632".parse().unwrap())
    );

    let zero = gateway::validate_stop_bind("127.0.0.1:0".parse().unwrap()).unwrap_err();
    assert!(zero.to_string().contains("nonzero port"), "{zero}");
    let remote = gateway::validate_stop_bind("192.0.2.1:4040".parse().unwrap()).unwrap_err();
    assert!(remote.to_string().contains("loopback address"), "{remote}");
}

#[test]
fn integrations_refresh_parses_the_default_and_legacy_install_directory_forms() {
    let default = Cli::try_parse_from(["nemo-relay", "integrations", "refresh"]).unwrap();
    assert_eq!(default.command.unwrap().log_name(), "integrations");

    let explicit = Cli::try_parse_from([
        "nemo-relay",
        "integrations",
        "refresh",
        "--install-dir",
        "/managed/plugins",
        "--dry-run",
    ])
    .unwrap();
    assert_eq!(explicit.command.unwrap().log_name(), "integrations");
}

#[test]
fn gateway_stop_selects_only_the_exact_relay_tcp_listener() {
    let bind = "127.0.0.1:4040".parse().unwrap();
    let listeners = [
        test_listener("127.0.0.1:4041", 10, "nemo-relay", Protocol::TCP),
        test_listener("127.0.0.1:4040", 11, "nemo-relay", Protocol::UDP),
        test_listener("127.0.0.1:4040", 13, "nemo-relay", Protocol::TCP),
    ];

    let process = gateway::select_relay_listener(bind, &listeners)
        .unwrap()
        .unwrap();
    assert_eq!(process.pid, 13);
}

#[test]
fn gateway_stop_recognizes_the_published_cli_bin_process_name() {
    let bind = "127.0.0.1:4040".parse().unwrap();

    let process = gateway::select_relay_listener(
        bind,
        &[test_listener(
            "127.0.0.1:4040",
            13,
            "nemo-relay-pinned",
            Protocol::TCP,
        )],
    )
    .unwrap()
    .unwrap();

    assert_eq!(process.pid, 13);
}

#[test]
fn gateway_stop_refuses_foreign_or_ambiguous_listener_owners() {
    let bind = "127.0.0.1:4040".parse().unwrap();
    let foreign = gateway::select_relay_listener(
        bind,
        &[test_listener(
            "127.0.0.1:4040",
            20,
            "postgres",
            Protocol::TCP,
        )],
    )
    .unwrap_err();
    assert!(
        foreign.to_string().contains("non-Relay process"),
        "{foreign}"
    );

    let ambiguous = gateway::select_relay_listener(
        bind,
        &[
            test_listener("127.0.0.1:4040", 21, "nemo-relay", Protocol::TCP),
            test_listener("127.0.0.1:4040", 22, "nemo-relay", Protocol::TCP),
        ],
    )
    .unwrap_err();
    assert!(
        ambiguous.to_string().contains("multiple processes listen"),
        "{ambiguous}"
    );
}

#[test]
fn gateway_stop_targets_no_process_when_the_listener_closes_between_lookups() {
    let bind = "127.0.0.1:4040".parse().unwrap();
    let mut lookups = [
        HashSet::from([test_listener(
            "127.0.0.1:4040",
            13,
            "nemo-relay",
            Protocol::TCP,
        )]),
        HashSet::new(),
    ]
    .into_iter();

    let target = gateway::confirm_relay_listener(bind, || Ok(lookups.next().unwrap())).unwrap();

    assert_eq!(target, None);
    assert!(lookups.next().is_none());
}

#[test]
fn gateway_stop_refuses_a_listener_whose_owner_changes_between_lookups() {
    let bind = "127.0.0.1:4040".parse().unwrap();
    let mut lookups = [13, 14]
        .map(|pid| {
            HashSet::from([test_listener(
                "127.0.0.1:4040",
                pid,
                "nemo-relay",
                Protocol::TCP,
            )])
        })
        .into_iter();

    let changed =
        gateway::confirm_relay_listener(bind, || Ok(lookups.next().unwrap())).unwrap_err();

    assert!(
        changed
            .to_string()
            .contains("changed from PID 13 to PID 14"),
        "{changed}"
    );
}

#[test]
fn gateway_stop_reports_the_endpoint_when_the_listener_lookup_fails() {
    let bind = "127.0.0.1:4040".parse().unwrap();

    let failed =
        gateway::confirm_relay_listener(bind, || Err("permission denied".into())).unwrap_err();

    assert!(
        failed
            .to_string()
            .contains("listening at 127.0.0.1:4040: permission denied"),
        "{failed}"
    );
}

#[test]
fn gateway_stop_requires_process_identity_only_for_shutdown() {
    use crate::gateway::client::ListenerKind;

    let bind = "127.0.0.1:4040";
    let select = |kind| {
        gateway::automatic_target(
            [bind.parse().unwrap(), "127.0.0.1:47632".parse().unwrap()],
            || {
                Ok(HashSet::from([test_listener(
                    bind,
                    u32::MAX,
                    "nemo-relay",
                    Protocol::TCP,
                )]))
            },
            |_| kind,
        )
    };
    assert!(matches!(
        select(Some(ListenerKind::Transparent)),
        Ok(gateway::StopDecision::Report(message)) if message.contains("transparent gateway")
    ));
    for (kind, expected) in [
        (Some(ListenerKind::Daemon), "Relay daemon"),
        (None, "gateway type"),
        (Some(ListenerKind::Gateway), "process identity"),
    ] {
        let error = select(kind).unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
    }
}

#[test]
fn gateway_stop_rechecks_both_endpoints_before_signaling() {
    let default = "127.0.0.1:4040";
    let managed = "127.0.0.1:47632";
    let mut snapshots = ["postgres", "nemo-relay"].into_iter();
    let error = gateway::automatic_target(
        [default.parse().unwrap(), managed.parse().unwrap()],
        || {
            Ok(HashSet::from([
                test_listener(default, 30, snapshots.next().unwrap(), Protocol::TCP),
                test_listener(
                    managed,
                    std::process::id(),
                    "nemo-relay-pinned",
                    Protocol::TCP,
                ),
            ]))
        },
        |_| Some(crate::gateway::client::ListenerKind::Gateway),
    )
    .unwrap_err();
    assert!(error.to_string().contains("listeners changed"), "{error}");
    assert!(snapshots.next().is_none());
}

#[test]
fn gateway_stop_reserves_the_vacant_address_until_dispatch() {
    let peer = TcpListener::bind("127.0.0.1:0").unwrap();
    let default = peer.local_addr().unwrap();
    let managed = "127.0.0.1:47632";
    let select = || {
        gateway::automatic_target(
            [default, managed.parse().unwrap()],
            || {
                Ok(HashSet::from([test_listener(
                    managed,
                    std::process::id(),
                    "nemo-relay",
                    Protocol::TCP,
                )]))
            },
            |_| Some(crate::gateway::client::ListenerKind::Gateway),
        )
    };
    // Simulate a competing bind that the last snapshot missed.
    assert!(select().unwrap_err().to_string().contains("reserve"));
    drop(peer);
    let decision = select().unwrap();
    assert!(TcpListener::bind(default).is_err());
    drop(decision);
    TcpListener::bind(default).unwrap();
}

#[cfg(unix)]
#[test]
fn gateway_force_stop_terminates_descendants() {
    let mut gateway = ProcessCommand::new("/bin/sh")
        .args(["-c", "sleep 30 & echo $!; wait"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut stdout = BufReader::new(gateway.stdout.take().unwrap());
    let mut child_pid = String::new();
    stdout.read_line(&mut child_pid).unwrap();
    let child_pid = child_pid.trim().parse::<u32>().unwrap();
    let native_child_pid = libc::pid_t::try_from(child_pid).unwrap();

    let identity = crate::bootstrap::state::process_identity(gateway.id()).unwrap();
    let stale = gateway::signal_process(gateway.id(), true, Some(identity.wrapping_add(1)));
    assert!(stale.unwrap_err().contains("identity changed"));
    assert!(gateway.try_wait().unwrap().is_none());

    if let Err(error) = gateway::signal_process(gateway.id(), true, Some(identity)) {
        let _ = gateway.kill();
        // SAFETY: best-effort cleanup for the test child if force-stop fails.
        unsafe { libc::kill(native_child_pid, libc::SIGKILL) };
        panic!("force stop failed: {error}");
    }
    gateway.wait().unwrap();

    let deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < deadline {
        // SAFETY: signal 0 only checks whether the test child still exists.
        if unsafe { libc::kill(native_child_pid, 0) } == -1
            && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
        {
            return;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    // SAFETY: best-effort cleanup for a failed process-tree assertion.
    unsafe { libc::kill(native_child_pid, libc::SIGKILL) };
    panic!("force stop left child PID {child_pid} running");
}

#[cfg(windows)]
#[test]
fn gateway_force_stop_accepts_an_already_exited_process() {
    let mut child = std::process::Command::new("cmd.exe")
        .args(["/d", "/c", "exit", "0"])
        .spawn()
        .unwrap();
    assert!(child.wait().unwrap().success());
    // The child still holds the original process handle, keeping its PID from being reused.
    gateway::terminate_windows_process(child.id()).unwrap();
}

fn test_listener(address: &str, pid: u32, name: &str, protocol: Protocol) -> Listener {
    Listener {
        process: Process {
            pid,
            name: name.into(),
            path: format!("/test/{name}"),
        },
        socket: address.parse().unwrap(),
        protocol,
    }
}

#[tokio::test]
async fn gateway_start_uses_the_requested_bind() {
    let temp = tempfile::tempdir().unwrap();
    let _environment = EnvScope::hermetic(&temp);

    let occupied = TcpListener::bind("127.0.0.1:0").unwrap();
    let occupied_address = occupied.local_addr().unwrap();
    let start = Cli::try_parse_from([
        "nemo-relay",
        "--bind",
        &occupied_address.to_string(),
        "gateway",
        "start",
    ])
    .unwrap();
    assert!(
        run_command(start.command.clone().unwrap(), &start, None, None)
            .await
            .is_err(),
        "gateway start should attempt to serve on the requested bind"
    );
}

#[test]
fn bootstrap_shutdown_token_is_removed_before_runtime_startup() {
    let _environment = crate::test_support::EnvScope::set(&[(
        crate::bootstrap::state::BOOTSTRAP_SHUTDOWN_TOKEN_ENV,
        Some(std::ffi::OsStr::new("private-token")),
    )]);

    assert_eq!(
        crate::take_bootstrap_shutdown_token().as_deref(),
        Some("private-token")
    );
    assert!(std::env::var_os(crate::bootstrap::state::BOOTSTRAP_SHUTDOWN_TOKEN_ENV).is_none());
}

struct EnvScope {
    _cwd_guard: Option<crate::test_support::CwdTestScope>,
    _guard: std::sync::MutexGuard<'static, ()>,
    values: Vec<(&'static str, Option<OsString>)>,
}

impl EnvScope {
    fn hermetic(temp: &tempfile::TempDir) -> Self {
        let xdg = temp.path().join("xdg");
        std::fs::create_dir_all(&xdg).unwrap();
        Self::set_with_cwd_guard(
            &[
                ("HOME", Some(temp.path().as_os_str())),
                ("XDG_CONFIG_HOME", Some(xdg.as_os_str())),
            ],
            Some(crate::test_support::CwdTestScope::locked()),
        )
    }

    fn set_with_cwd_guard(
        values: &[(&'static str, Option<&std::ffi::OsStr>)],
        cwd_guard: Option<crate::test_support::CwdTestScope>,
    ) -> Self {
        let guard = crate::test_support::ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let previous = values
            .iter()
            .map(|(key, _)| (*key, std::env::var_os(key)))
            .collect::<Vec<_>>();
        for (key, value) in values {
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
        Self {
            _cwd_guard: cwd_guard,
            _guard: guard,
            values: previous,
        }
    }
}

impl Drop for EnvScope {
    fn drop(&mut self) {
        for (key, value) in self.values.drain(..) {
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

#[test]
fn completions_helper_reports_missing_shell_and_generates_requested_shell() {
    let error = generate_completions_to(None, &mut Vec::new())
        .unwrap_err()
        .to_string();
    assert!(error.contains("missing shell argument"));

    let mut output = Vec::new();
    generate_completions_to(Some(clap_complete::Shell::Bash), &mut output).unwrap();
    let script = String::from_utf8(output).unwrap();
    assert!(script.contains("_nemo-relay"));
}

#[test]
fn completions_helper_returns_output_write_errors() {
    struct FailingWriter(std::io::ErrorKind);

    impl std::io::Write for FailingWriter {
        fn write(&mut self, _bytes: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::new(self.0, "completion output failed"))
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    for kind in [
        std::io::ErrorKind::BrokenPipe,
        std::io::ErrorKind::PermissionDenied,
    ] {
        let error =
            generate_completions_to(Some(clap_complete::Shell::Bash), &mut FailingWriter(kind))
                .unwrap_err();
        assert!(matches!(error, error::CliError::Io(error) if error.kind() == kind));
    }
}

#[test]
fn cli_parses_serve_openshell_as_a_service_command() {
    use super::serve::{ServeCommand, ServiceCommand};

    let command = Cli::try_parse_from(["nemo-relay", "serve", "openshell"]).unwrap();
    assert!(matches!(
        command.command,
        Some(Command::Serve(ServeCommand {
            service: ServiceCommand::Openshell(_)
        }))
    ));
}

#[test]
fn cli_serve_without_a_service_displays_subcommand_help() {
    let error = Cli::try_parse_from(["nemo-relay", "serve"]).unwrap_err();
    assert_eq!(
        error.kind(),
        clap::error::ErrorKind::DisplayHelpOnMissingArgumentOrSubcommand
    );
    let help = error.to_string();
    assert!(
        help.contains("nemo-relay serve [OPTIONS] <COMMAND>"),
        "{help}"
    );
    assert!(help.contains("openshell"), "{help}");
}

#[test]
fn cli_serve_openshell_help_lists_preserved_hook_flags() {
    let error = Cli::try_parse_from(["nemo-relay", "serve", "openshell", "--help"]).unwrap_err();
    assert_eq!(error.kind(), clap::error::ErrorKind::DisplayHelp);
    let help = error.to_string();
    assert!(help.contains("nemo-relay serve openshell"), "{help}");
    for flag in [
        "--bind",
        "--check",
        "--raw-json",
        "--http-request-check",
        "--http-response-check",
        "--websocket-check",
    ] {
        assert!(help.contains(flag), "missing {flag}: {help}");
    }
}

#[test]
fn cli_rejects_the_old_openshell_root_command_and_invalid_flag_combinations() {
    let error = Cli::try_parse_from(["nemo-relay", "openshell-middleware"]).unwrap_err();
    assert_eq!(error.kind(), clap::error::ErrorKind::InvalidSubcommand);

    for arguments in [
        vec!["nemo-relay", "serve", "openshell", "--raw-json"],
        vec![
            "nemo-relay",
            "serve",
            "openshell",
            "--check",
            "legacy",
            "--http-request-check",
            "named",
        ],
    ] {
        assert!(Cli::try_parse_from(arguments).is_err());
    }
}

#[test]
fn cli_without_a_subcommand_preserves_gateway_startup_arguments() {
    let command = Cli::try_parse_from(["nemo-relay"]).unwrap();
    assert!(command.command.is_none());

    let command = Cli::try_parse_from(["nemo-relay", "--bind", "127.0.0.1:4041"]).unwrap();
    assert!(command.command.is_none());
    assert_eq!(command.server.bind, Some("127.0.0.1:4041".parse().unwrap()));
}

#[test]
fn cli_parses_native_mcp_subcommand_and_bind_override() {
    let cli = Cli::try_parse_from(["nemo-relay", "mcp"]).unwrap();
    assert!(matches!(cli.command, Some(Command::Mcp)));
    assert!(cli.server.bind.is_none());

    let cli = Cli::try_parse_from(["nemo-relay", "--bind", "127.0.0.1:4041", "mcp"]).unwrap();
    assert!(matches!(cli.command, Some(Command::Mcp)));
    assert_eq!(cli.server.bind.unwrap().to_string(), "127.0.0.1:4041");

    assert!(Cli::try_parse_from(["nemo-relay", "mcp", "--agent", "codex"]).is_err());
}

#[test]
fn cli_parses_daemon_server_defaults_and_pass_through() {
    let cli = Cli::try_parse_from(["nemo-relay", "daemon"]).unwrap();
    let Some(Command::Daemon(command)) = cli.command else {
        panic!("expected daemon command");
    };
    assert_eq!(command.bind, std::net::Ipv4Addr::LOCALHOST);
    assert_eq!(command.port, 47_632);
    assert!(!command.pass_through);
    assert!(command.command.is_none());

    let cli = Cli::try_parse_from(["nemo-relay", "daemon", "--pass-through"]).unwrap();
    let Some(Command::Daemon(command)) = cli.command else {
        panic!("expected daemon command");
    };
    assert!(command.pass_through);

    assert!(
        Cli::try_parse_from(["nemo-relay", "daemon", "--client-token-file", "/tmp/tokens"])
            .is_err()
    );

    let cli = Cli::try_parse_from([
        "nemo-relay",
        "daemon",
        "--advertise-address",
        "https://relay.example.com:443",
        "--tls-cert",
        "/etc/nemo-relay/tls.crt",
        "--tls-key",
        "/etc/nemo-relay/tls.key",
    ])
    .unwrap();
    let Some(Command::Daemon(command)) = cli.command else {
        panic!("expected daemon command");
    };
    assert_eq!(
        command.tls_cert.as_deref(),
        Some(std::path::Path::new("/etc/nemo-relay/tls.crt"))
    );
    assert_eq!(
        command.tls_key.as_deref(),
        Some(std::path::Path::new("/etc/nemo-relay/tls.key"))
    );
    assert!(
        Cli::try_parse_from([
            "nemo-relay",
            "daemon",
            "--tls-cert",
            "/etc/nemo-relay/tls.crt",
        ])
        .is_err()
    );
}

#[test]
fn cli_requires_explicit_valid_daemon_targets_for_clients() {
    for arguments in [
        vec!["nemo-relay", "daemon", "mcp"],
        vec!["nemo-relay", "daemon", "hook", "codex"],
        vec!["nemo-relay", "daemon", "worker"],
        vec![
            "nemo-relay",
            "daemon",
            "mcp",
            "--daemon-address",
            "http://relay.example.com:47632",
        ],
        vec![
            "nemo-relay",
            "daemon",
            "mcp",
            "--daemon-address",
            "https://relay.example.com",
        ],
        vec![
            "nemo-relay",
            "daemon",
            "mcp",
            "--daemon-address",
            "https://0.0.0.0:47632",
        ],
    ] {
        assert!(Cli::try_parse_from(arguments).is_err());
    }

    for address in [
        "http://127.0.0.1:47632",
        "http://localhost:47632",
        "https://relay.example.com:443",
        "https://relay.example.com:8443",
    ] {
        assert!(
            Cli::try_parse_from(["nemo-relay", "daemon", "mcp", "--daemon-address", address,])
                .is_ok(),
            "address should be accepted: {address}"
        );
    }
}

#[test]
fn cli_rejects_daemon_listener_flags_for_daemon_clients() {
    for arguments in [
        vec![
            "nemo-relay",
            "daemon",
            "--bind",
            "127.0.0.1",
            "mcp",
            "--daemon-address",
            "http://127.0.0.1:47632",
        ],
        vec![
            "nemo-relay",
            "daemon",
            "--port",
            "47633",
            "worker",
            "--daemon-address",
            "http://127.0.0.1:47632",
        ],
        vec![
            "nemo-relay",
            "daemon",
            "--advertise-address",
            "https://relay.example.com:443",
            "hook",
            "codex",
            "--daemon-address",
            "http://127.0.0.1:47632",
        ],
        vec![
            "nemo-relay",
            "daemon",
            "--pass-through",
            "mcp",
            "--daemon-address",
            "http://127.0.0.1:47632",
        ],
    ] {
        assert!(
            Cli::try_parse_from(arguments).is_err(),
            "daemon listener flags must not be accepted by a daemon client subcommand"
        );
    }
}

#[test]
fn cli_parses_managed_hook_agent_and_failure_policy() {
    let cli = Cli::try_parse_from([
        "nemo-relay",
        "daemon",
        "hook",
        "claude",
        "--daemon-address",
        "https://relay.example.com:8443",
        "--fail-closed",
    ])
    .unwrap();
    let Some(Command::Daemon(command)) = cli.command else {
        panic!("expected daemon command");
    };
    let Some(daemon::DaemonSubcommand::Hook(hook)) = command.command else {
        panic!("expected daemon hook command");
    };
    assert_eq!(hook.agent, AgentArg::Claude);
    assert!(hook.fail_closed);
    assert!(!hook.fail_open);

    assert!(
        Cli::try_parse_from([
            "nemo-relay",
            "daemon",
            "hook",
            "pi",
            "--daemon-address",
            "http://127.0.0.1:47632",
            "--fail-open",
            "--fail-closed",
        ])
        .is_err()
    );
}

#[test]
fn cli_worker_defaults_to_loopback_with_an_implicit_ephemeral_port() {
    let cli = Cli::try_parse_from([
        "nemo-relay",
        "daemon",
        "worker",
        "--daemon-address",
        "http://127.0.0.1:47632",
    ])
    .unwrap();
    let Some(Command::Daemon(command)) = cli.command else {
        panic!("expected daemon command");
    };
    let Some(daemon::DaemonSubcommand::Worker(worker)) = command.command else {
        panic!("expected daemon worker command");
    };
    assert_eq!(worker.bind, std::net::Ipv4Addr::LOCALHOST);
    assert_eq!(worker.port, None);

    for arguments in [
        vec![
            "nemo-relay",
            "daemon",
            "worker",
            "--daemon-address",
            "http://127.0.0.1:47632",
            "--bind",
            "192.0.2.1",
        ],
        vec![
            "nemo-relay",
            "daemon",
            "worker",
            "--daemon-address",
            "http://127.0.0.1:47632",
            "--port",
            "0",
        ],
    ] {
        assert!(Cli::try_parse_from(arguments).is_err());
    }
}

#[test]
fn cli_parses_managed_bundle_creation_as_an_ambient_config_free_command() {
    let cli = Cli::try_parse_from([
        "nemo-relay",
        "daemon",
        "managed-bundle",
        "--output",
        "/srv/nemo-relay/bundle-v1",
        "--daemon-address",
        "https://relay.example.com:443",
        "--dispatcher-command",
        "/opt/nvidia/bin/nemo-relay-dispatch",
        "--platform",
        "linux",
        "--agent",
        "codex",
        "--agent",
        "claude",
    ])
    .unwrap();
    let command = cli.command.unwrap();
    assert!(command.skips_logging());
    let Command::Daemon(command) = command else {
        panic!("expected daemon command");
    };
    let Some(daemon::DaemonSubcommand::ManagedBundle(bundle)) = command.command else {
        panic!("expected managed-bundle command");
    };
    assert_eq!(bundle.output, PathBuf::from("/srv/nemo-relay/bundle-v1"));
    assert_eq!(
        bundle.dispatcher_command,
        "/opt/nvidia/bin/nemo-relay-dispatch"
    );
    assert_eq!(bundle.platform, daemon::ManagedPlatformArg::Linux);
    assert_eq!(bundle.agents, [AgentArg::Codex, AgentArg::Claude]);

    assert!(
        Cli::try_parse_from([
            "nemo-relay",
            "daemon",
            "managed-bundle",
            "--output",
            "/srv/nemo-relay/bundle-v1",
            "--daemon-address",
            "https://relay.example.com:443",
            "--dispatcher-command",
            "/opt/nvidia/bin/nemo-relay-dispatch",
            "--platform",
            "linux",
        ])
        .is_err(),
        "at least one explicit managed agent is required"
    );
}

#[tokio::test]
async fn daemon_execute_validates_server_and_worker_bind_contracts() {
    let cli = Cli::try_parse_from(["nemo-relay", "daemon", "--bind", "0.0.0.0"]).unwrap();
    let Command::Daemon(command) = cli.command.unwrap() else {
        panic!("daemon command");
    };
    assert!(matches!(daemon::execute(command, &cli.server).await,
        Err(crate::error::CliError::Config(message)) if message.contains("requires --advertise-address")));

    let cli = Cli::try_parse_from([
        "nemo-relay",
        "daemon",
        "worker",
        "--daemon-address",
        "http://127.0.0.1:47632",
        "--bind",
        "0.0.0.0",
    ])
    .unwrap();
    let Command::Daemon(command) = cli.command.unwrap() else {
        panic!("daemon worker command");
    };
    assert!(matches!(daemon::execute(command, &cli.server).await,
        Err(crate::error::CliError::Config(message)) if message == "a worker bound to 0.0.0.0 requires --advertise-address"));
}

#[tokio::test]
async fn daemon_execute_creates_an_immutable_managed_bundle() {
    let directory = tempfile::tempdir().unwrap();
    let output = directory.path().join("bundle-v1");
    let cli = Cli::try_parse_from([
        "nemo-relay",
        "daemon",
        "managed-bundle",
        "--output",
        output.to_str().unwrap(),
        "--daemon-address",
        "https://relay.example.com:443",
        "--dispatcher-command",
        "/opt/nvidia/bin/nemo-relay-dispatch",
        "--platform",
        "linux",
        "--agent",
        "codex",
        "--agent",
        "pi",
    ])
    .unwrap();
    let Command::Daemon(command) = cli.command.unwrap() else {
        panic!("managed bundle command");
    };
    assert_eq!(
        daemon::execute(command, &cli.server).await.unwrap(),
        ExitCode::SUCCESS
    );
    for relative in [
        "nemo-relay-managed-v1.manifest.json",
        "codex/plugin-v1/.codex-plugin/plugin.json",
        "codex/plugin-v1/.mcp.json",
        "codex/plugin-v1/hooks/hooks.json",
        "codex/settings-v1/config.toml",
        "pi/extension-v1/README.md",
        "pi/extension-v1/index.ts",
        "pi/extension-v1/managed-config.json",
        "pi/extension-v1/package.json",
        "pi/extension-v1/tsconfig.json",
    ] {
        let metadata = std::fs::metadata(output.join(relative)).unwrap();
        assert!(metadata.is_file(), "missing {relative}");
        assert!(metadata.permissions().readonly(), "{relative} is writable");
    }
}

#[test]
fn cli_logging_options_override_environment_source() {
    let _environment = crate::test_support::EnvScope::set(&[
        ("NEMO_RELAY_LOG", Some(std::ffi::OsStr::new("warn"))),
        ("NEMO_RELAY_LOG_STDERR_FORMAT", None),
        ("NEMO_RELAY_LOG_CONFIG_PATH", None),
    ]);
    let cli = Cli::try_parse_from([
        "nemo-relay",
        "--log-level",
        "trace",
        "--log-stderr-format",
        "jsonl",
        "agents",
    ])
    .unwrap();

    let config = cli.logging.resolve_without_ambient_config().unwrap();

    assert_eq!(config.level, nemo_relay_logging::LogLevel::Trace);
    assert_eq!(config.stderr_format, nemo_relay_logging::LogFormat::Jsonl);
    assert!(config.sinks.is_empty());
}

#[test]
fn cli_logging_overlays_preserve_file_sinks_and_unspecified_fields() {
    let _environment = crate::test_support::EnvScope::set(&[
        ("NEMO_RELAY_LOG", Some(std::ffi::OsStr::new("info"))),
        ("NEMO_RELAY_LOG_STDERR", Some(std::ffi::OsStr::new("true"))),
        ("NEMO_RELAY_LOG_STDERR_FORMAT", None),
        ("NEMO_RELAY_LOG_CONFIG_PATH", None),
    ]);
    let temp = tempfile::tempdir().unwrap();
    let config_path = temp.path().join("config.toml");
    std::fs::write(
        &config_path,
        r#"[logging]
level = "debug"
stderr_enabled = false
stderr_format = "jsonl"
flush_interval_millis = 73
[[logging.sinks]]
path = "worker.log"
level = "warn"
queue_capacity = 37
max_file_size_bytes = 1024
retained_files = 2

[daemon.logging]
level = "error"
stderr_enabled = false
stderr_format = "jsonl"
flush_interval_millis = 91
[[daemon.logging.sinks]]
path = "daemon.log"
"#,
    )
    .unwrap();
    let cli = Cli::try_parse_from(["nemo-relay", "agents"]).unwrap();
    for daemon in [false, true] {
        let base = if daemon {
            crate::configuration::resolve_daemon_logging_config(Some(&config_path))
        } else {
            crate::configuration::resolve_logging_config(Some(&config_path))
        }
        .unwrap();
        let mut expected = base;
        expected.level = nemo_relay_logging::LogLevel::Info;
        expected.stderr_enabled = true;
        let actual = if daemon {
            cli.logging.resolve_daemon(Some(&config_path))
        } else {
            cli.logging.resolve(Some(&config_path))
        }
        .unwrap();
        assert_eq!(actual, expected);

        let cli = Cli::try_parse_from(["nemo-relay", "--log-level", "trace", "agents"]).unwrap();
        expected.level = nemo_relay_logging::LogLevel::Trace;
        let actual = if daemon {
            cli.logging.resolve_daemon(Some(&config_path))
        } else {
            cli.logging.resolve(Some(&config_path))
        }
        .unwrap();
        assert_eq!(actual, expected);
    }
}

#[test]
fn cli_logging_resolves_explicit_relay_config() {
    let _cwd = crate::test_support::CwdTestScope::locked();
    let _environment = crate::test_support::EnvScope::set(&[
        ("NEMO_RELAY_LOG", None),
        ("NEMO_RELAY_LOG_STDERR_FORMAT", None),
        ("NEMO_RELAY_LOG_CONFIG_PATH", None),
    ]);
    let temp = tempfile::tempdir().unwrap();
    let config_path = temp.path().join("config.toml");
    std::fs::write(
        &config_path,
        r#"
[logging]
level = "warn"
stderr_format = "jsonl"
"#,
    )
    .unwrap();
    let cli = Cli::try_parse_from(vec![
        OsString::from("nemo-relay"),
        OsString::from("--config"),
        config_path.into_os_string(),
        OsString::from("agents"),
    ])
    .unwrap();

    let config = cli.logging.resolve(cli.server.config.as_deref()).unwrap();

    assert_eq!(config.level, nemo_relay_logging::LogLevel::Warn);
    assert_eq!(config.stderr_format, nemo_relay_logging::LogFormat::Jsonl);
    assert!(config.sinks.is_empty());
}

#[test]
fn daemon_logging_uses_its_own_config_section_but_keeps_explicit_overrides() {
    let _environment = crate::test_support::EnvScope::set(&[
        ("NEMO_RELAY_LOG", None),
        ("NEMO_RELAY_LOG_STDERR", None),
        ("NEMO_RELAY_LOG_STDERR_FORMAT", None),
        ("NEMO_RELAY_LOG_CONFIG_PATH", None),
    ]);
    let temp = tempfile::tempdir().unwrap();
    let config_path = temp.path().join("config.toml");
    std::fs::write(
        &config_path,
        "[logging]\nlevel = \"trace\"\n\n[daemon.logging]\nlevel = \"warn\"\n",
    )
    .unwrap();
    let cli = Cli::try_parse_from(vec![
        OsString::from("nemo-relay"),
        OsString::from("--config"),
        config_path.clone().into_os_string(),
        OsString::from("daemon"),
    ])
    .unwrap();
    assert_eq!(
        resolve_command_logging_config(&cli).unwrap().0.level,
        nemo_relay_logging::LogLevel::Warn
    );

    // SAFETY: `EnvScope` holds the process-wide environment lock for this test.
    unsafe { std::env::set_var("NEMO_RELAY_LOG", "info") };
    assert_eq!(
        resolve_command_logging_config(&cli).unwrap().0.level,
        nemo_relay_logging::LogLevel::Info
    );

    let cli = Cli::try_parse_from(vec![
        OsString::from("nemo-relay"),
        OsString::from("--config"),
        config_path.into_os_string(),
        OsString::from("--log-level"),
        OsString::from("debug"),
        OsString::from("daemon"),
    ])
    .unwrap();
    assert_eq!(
        resolve_command_logging_config(&cli).unwrap().0.level,
        nemo_relay_logging::LogLevel::Debug
    );
}

#[test]
fn cli_logging_file_selectors_bypass_ambient_config() {
    let temp = tempfile::tempdir().unwrap();
    let ambient = temp.path().join("config.toml");
    let logging = temp.path().join("logging.toml");
    std::fs::write(&ambient, "[logging\n").unwrap();
    std::fs::write(
        &logging,
        "[logging]\nlevel = \"warn\"\nstderr_enabled = false\n",
    )
    .unwrap();
    for from_environment in [false, true] {
        let _environment = crate::test_support::EnvScope::set(&[
            ("NEMO_RELAY_LOG", None),
            ("NEMO_RELAY_LOG_STDERR", None),
            ("NEMO_RELAY_LOG_STDERR_FORMAT", None),
            (
                "NEMO_RELAY_LOG_CONFIG_PATH",
                from_environment.then_some(logging.as_os_str()),
            ),
        ]);
        let mut args = vec![OsString::from("nemo-relay")];
        if from_environment {
            args.extend([OsString::from("--log-level"), OsString::from("debug")]);
        } else {
            args.extend([
                OsString::from("--log-config-path"),
                logging.clone().into_os_string(),
            ]);
        }
        args.push(OsString::from("agents"));
        let cli = Cli::try_parse_from(args).unwrap();
        let config = cli.logging.resolve(Some(&ambient)).unwrap();
        assert_eq!(
            config.level,
            if from_environment {
                nemo_relay_logging::LogLevel::Debug
            } else {
                nemo_relay_logging::LogLevel::Warn
            }
        );
        assert!(!config.stderr_enabled);
    }
}

#[test]
fn cli_rejects_mixed_direct_and_file_logging_options() {
    let config_path = std::env::current_dir().unwrap().join("logging.toml");
    let error = Cli::try_parse_from(vec![
        OsString::from("nemo-relay"),
        OsString::from("--log-level"),
        OsString::from("info"),
        OsString::from("--log-config-path"),
        config_path.into_os_string(),
        OsString::from("agents"),
    ])
    .unwrap_err();

    assert_eq!(error.kind(), clap::error::ErrorKind::ArgumentConflict);
    assert!(error.to_string().contains("cannot be used with"));
}

#[test]
fn command_logging_policy_excludes_only_configuration_editors() {
    let config = Cli::try_parse_from(["nemo-relay", "config"]).unwrap();
    assert!(config.command.as_ref().unwrap().skips_logging());

    let plugins_edit = Cli::try_parse_from(["nemo-relay", "plugins", "edit", "--user"]).unwrap();
    assert!(plugins_edit.command.as_ref().unwrap().skips_logging());

    let plugins_list = Cli::try_parse_from(["nemo-relay", "plugins", "list"]).unwrap();
    assert!(!plugins_list.command.as_ref().unwrap().skips_logging());

    let agents = Cli::try_parse_from(["nemo-relay", "agents"]).unwrap();
    assert!(!agents.command.as_ref().unwrap().skips_logging());
}

#[test]
fn uninstall_logging_ignores_malformed_ambient_relay_config() {
    let _cwd = crate::test_support::CwdTestScope::locked();
    let temp = tempfile::tempdir().unwrap();
    let xdg = temp.path().join("xdg");
    let config_path = xdg.join("nemo-relay/config.toml");
    std::fs::create_dir_all(config_path.parent().unwrap()).unwrap();
    std::fs::write(&config_path, "[logging\n").unwrap();
    let _environment = crate::test_support::EnvScope::set(&[
        ("NEMO_RELAY_LOG", None),
        ("NEMO_RELAY_LOG_STDERR", None),
        ("NEMO_RELAY_LOG_STDERR_FORMAT", None),
        ("NEMO_RELAY_LOG_CONFIG_PATH", None),
        ("XDG_CONFIG_HOME", Some(xdg.as_os_str())),
        ("HOME", Some(temp.path().as_os_str())),
    ]);
    let cli = Cli::try_parse_from(["nemo-relay", "uninstall", "all"]).unwrap();

    let config = cli.logging.resolve_without_ambient_config().unwrap();

    assert_eq!(config, nemo_relay_logging::LoggingConfig::default());
}

#[test]
fn uninstall_logging_rejects_an_explicit_malformed_logging_config() {
    let _environment = crate::test_support::EnvScope::set(&[
        ("NEMO_RELAY_LOG", None),
        ("NEMO_RELAY_LOG_STDERR", None),
        ("NEMO_RELAY_LOG_STDERR_FORMAT", None),
        ("NEMO_RELAY_LOG_CONFIG_PATH", None),
    ]);
    let temp = tempfile::tempdir().unwrap();
    let config_path = temp.path().join("logging.toml");
    std::fs::write(&config_path, "[logging\n").unwrap();
    let cli = Cli::try_parse_from(vec![
        OsString::from("nemo-relay"),
        OsString::from("--log-config-path"),
        config_path.into_os_string(),
        OsString::from("uninstall"),
        OsString::from("all"),
    ])
    .unwrap();

    cli.logging.resolve_without_ambient_config().unwrap_err();
}

#[test]
fn cli_parses_force_uninstall() {
    let cli = Cli::try_parse_from(["nemo-relay", "uninstall", "all", "--force"]).unwrap();

    let Command::Uninstall(command) = cli.command.unwrap() else {
        panic!("expected uninstall command");
    };
    assert!(command.force);
}

#[test]
fn cli_parses_config_edit_scopes_and_rejects_conflicts() {
    let legacy = Cli::try_parse_from(["nemo-relay", "config", "codex"]).unwrap();
    let Command::Config(command) = legacy.command.unwrap() else {
        panic!("expected config command");
    };
    assert!(matches!(command.agent, Some(AgentArg::Codex)));

    let user = Cli::try_parse_from(["nemo-relay", "config", "edit"]).unwrap();
    let Command::Config(command) = user.command.unwrap() else {
        panic!("expected config command");
    };
    let Some(ConfigSubcommand::Edit(command)) = command.command else {
        panic!("expected config edit command");
    };
    assert!(!command.user);
    assert!(!command.global);

    let explicit = Cli::try_parse_from([
        "nemo-relay",
        "--config",
        "/managed/config.toml",
        "config",
        "edit",
    ])
    .unwrap();
    assert_eq!(
        explicit.server.config,
        Some(PathBuf::from("/managed/config.toml"))
    );

    assert!(Cli::try_parse_from(["nemo-relay", "config", "edit", "--project"]).is_err());
    assert!(Cli::try_parse_from(["nemo-relay", "plugins", "edit", "--project"]).is_err());
    assert!(Cli::try_parse_from(["nemo-relay", "model-pricing", "init", "--project"]).is_err());
    assert!(Cli::try_parse_from(["nemo-relay", "config", "--reset", "--scope", "user"]).is_err());

    let error =
        Cli::try_parse_from(["nemo-relay", "config", "edit", "--user", "--global"]).unwrap_err();
    assert_eq!(error.kind(), clap::error::ErrorKind::ArgumentConflict);

    for arguments in [
        ["nemo-relay", "config", "codex", "edit", "--reset"].as_slice(),
        ["nemo-relay", "config", "--reset", "edit"].as_slice(),
    ] {
        assert!(Cli::try_parse_from(arguments).is_err());
    }
}

#[test]
fn doctor_rejects_conflicting_agent_and_plugin_targets() {
    let error =
        Cli::try_parse_from(["nemo-relay", "doctor", "codex", "--plugin", "all"]).unwrap_err();
    assert!(error.to_string().contains("cannot be used with"));
}

#[test]
fn doctor_rejects_install_dir_without_plugin_target() {
    let error =
        Cli::try_parse_from(["nemo-relay", "doctor", "--install-dir", "/tmp/plugins"]).unwrap_err();
    assert_eq!(
        error.kind(),
        clap::error::ErrorKind::MissingRequiredArgument
    );
    assert!(error.to_string().contains("--plugin"));
}

#[test]
fn doctor_accepts_offline_flag() {
    let cli = Cli::try_parse_from(["nemo-relay", "doctor", "--offline"]).unwrap();
    match cli.command {
        Some(Command::Doctor(command)) => assert!(command.offline),
        other => panic!("expected doctor command, got {other:?}"),
    }
}

#[test]
fn agent_shortcut_parser_accepts_dry_run_before_forwarded_arguments() {
    for shortcut in ["claude", "codex", "pi"] {
        let cli = Cli::try_parse_from([
            "nemo-relay",
            shortcut,
            "--dry-run",
            "--",
            shortcut,
            "synthetic argument",
        ])
        .unwrap();
        let command = match cli.command {
            Some(Command::Claude(command))
            | Some(Command::Codex(command))
            | Some(Command::Pi(command)) => command,
            other => panic!("expected agent shortcut command, got {other:?}"),
        };
        assert!(command.dry_run);
        assert_eq!(command.command, [shortcut, "synthetic argument"]);
    }
}

#[test]
fn multi_agent_operations_attempt_every_target_before_reporting_errors() {
    let visited = std::cell::RefCell::new(Vec::new());
    let error = install::run_agent_operations(CodingAgent::ALL.to_vec(), "install", |agent| {
        visited.borrow_mut().push(agent);
        match agent {
            CodingAgent::Codex => Err(error::CliError::Install("codex failure".into())),
            CodingAgent::ClaudeCode | CodingAgent::Pi => Ok(ExitCode::FAILURE),
        }
    })
    .unwrap_err()
    .to_string();

    assert_eq!(*visited.borrow(), CodingAgent::ALL);
    assert!(error.contains("codex failure"), "{error}");
}

#[test]
fn safe_dispatch_helpers_cover_plugins_paths() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic(&temp);
    let config_path = temp.path().join("config.toml");
    std::fs::write(&config_path, "").unwrap();
    let server = ServerArgs {
        config: Some(config_path),
        ..ServerArgs::default()
    };

    assert_eq!(
        run_plugins(
            PluginsCommand {
                command: PluginsSubcommand::List(PluginsListCommand::default()),
            },
            &server
        )
        .unwrap(),
        ExitCode::SUCCESS
    );

    assert_eq!(
        run_plugins(
            PluginsCommand {
                command: PluginsSubcommand::Inspect(PluginsInspectCommand {
                    id: "missing.plugin".into(),
                    json: false,
                }),
            },
            &server,
        )
        .unwrap(),
        ExitCode::from(2)
    );

    assert_eq!(
        run_plugins(
            PluginsCommand {
                command: PluginsSubcommand::Validate(PluginsValidateCommand {
                    target: "missing.plugin".into(),
                    json: false,
                }),
            },
            &server,
        )
        .unwrap(),
        ExitCode::from(2)
    );

    assert_eq!(
        run_plugins(
            PluginsCommand {
                command: PluginsSubcommand::List(PluginsListCommand {
                    scope: PluginsScopeArgs::default(),
                    all: false,
                    json: false,
                }),
            },
            &server
        )
        .unwrap(),
        ExitCode::SUCCESS
    );
}

#[test]
fn safe_dispatch_plugin_json_errors_return_exit_codes() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic(&temp);
    let config_path = temp.path().join("config.toml");
    std::fs::write(&config_path, "").unwrap();
    let server = ServerArgs {
        config: Some(config_path),
        ..ServerArgs::default()
    };

    assert_eq!(
        run_plugins(
            PluginsCommand {
                command: PluginsSubcommand::Inspect(PluginsInspectCommand {
                    id: "missing.plugin".into(),
                    json: true,
                }),
            },
            &server,
        )
        .unwrap(),
        ExitCode::from(2)
    );

    assert_eq!(
        run_plugins(
            PluginsCommand {
                command: PluginsSubcommand::Validate(PluginsValidateCommand {
                    target: "missing.plugin".into(),
                    json: true,
                }),
            },
            &server,
        )
        .unwrap(),
        ExitCode::from(2)
    );
}

#[tokio::test]
async fn run_command_dispatches_safe_plugin_and_install_paths() {
    let dir = tempfile::tempdir().unwrap();
    let install_dir = dir.path().join("plugin-install");
    let install_dir_arg = install_dir.to_string_lossy().to_string();
    let cli = Cli::try_parse_from([
        "nemo-relay",
        "install",
        "codex",
        "--install-dir",
        install_dir_arg.as_str(),
        "--dry-run",
        "--skip-doctor",
    ])
    .unwrap();
    assert_eq!(
        run_command(cli.command.clone().unwrap(), &cli, None, None)
            .await
            .unwrap(),
        ExitCode::SUCCESS
    );

    let cli = Cli::try_parse_from([
        "nemo-relay",
        "uninstall",
        "codex",
        "--install-dir",
        install_dir_arg.as_str(),
        "--dry-run",
    ])
    .unwrap();
    assert_eq!(
        run_command(cli.command.clone().unwrap(), &cli, None, None)
            .await
            .unwrap(),
        ExitCode::SUCCESS
    );
}

#[tokio::test]
async fn run_command_install_requires_a_valid_bootstrap_key_except_dry_runs() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic(&temp);
    let install_dir = temp.path().join("plugin-install");
    let install_dir_arg = install_dir.to_string_lossy().to_string();
    let key_path = temp
        .path()
        .join("xdg/nemo-relay/bootstrap/fingerprint-hmac.key");
    std::fs::create_dir_all(key_path.parent().unwrap()).unwrap();
    std::fs::write(&key_path, [0_u8; 31]).unwrap();

    let cli = Cli::try_parse_from([
        "nemo-relay",
        "install",
        "codex",
        "--install-dir",
        install_dir_arg.as_str(),
        "--skip-doctor",
    ])
    .unwrap();
    let error = run_command(cli.command.clone().unwrap(), &cli, None, None)
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains("bootstrap HMAC key"));
    assert!(error.contains("invalid length 31"));
    assert!(!install_dir.exists());

    let cli = Cli::try_parse_from([
        "nemo-relay",
        "install",
        "codex",
        "--install-dir",
        install_dir_arg.as_str(),
        "--dry-run",
        "--skip-doctor",
    ])
    .unwrap();
    assert_eq!(
        run_command(cli.command.clone().unwrap(), &cli, None, None)
            .await
            .unwrap(),
        ExitCode::SUCCESS
    );
    assert_eq!(std::fs::read(key_path).unwrap(), [0_u8; 31]);
}

#[test]
fn pricing_validate_dispatch_covers_success_read_and_parse_errors() {
    let dir = tempfile::tempdir().unwrap();
    let valid = dir.path().join("pricing.json");
    std::fs::write(
        &valid,
        serde_json::json!({
            "version": 1,
            "entries": [{
                "provider": "test",
                "model_id": "model",
                "pricing_as_of": "2026-06-04",
                "pricing_source": "unit-test",
                "rates": {
                    "input_per_million": 1.0,
                    "output_per_million": 2.0
                },
                "prompt_cache": {
                    "read_accounting": "separate"
                }
            }]
        })
        .to_string(),
    )
    .unwrap();

    assert_eq!(
        run_pricing(PricingCommand {
            command: PricingSubcommand::Validate(PricingValidateCommand {
                path: valid.clone(),
            }),
        })
        .unwrap(),
        ExitCode::SUCCESS
    );

    let missing = run_pricing(PricingCommand {
        command: PricingSubcommand::Validate(PricingValidateCommand {
            path: dir.path().join("missing.json"),
        }),
    })
    .unwrap_err()
    .to_string();
    assert!(missing.contains("could not read model pricing catalog"));

    let invalid = dir.path().join("invalid.json");
    std::fs::write(&invalid, "{\"version\":2,\"entries\":[]}").unwrap();
    let invalid_error = run_pricing(PricingCommand {
        command: PricingSubcommand::Validate(PricingValidateCommand { path: invalid }),
    })
    .unwrap_err()
    .to_string();
    assert!(invalid_error.contains("invalid model pricing catalog"));
}

/// `--install-dir` reaches the hosts it means something for, and no further.
///
/// Filtering pi out of `all` instead was the first attempt and it regressed three things:
/// the exclusion was silent, the "no supported host was detected" error named pi as
/// undetected when it had been detected and filtered, and `uninstall all --install-dir`
/// exited 0 leaving a managed extension in place. Clearing the flag keeps every host in the
/// run.
#[test]
fn install_dir_is_cleared_for_pi_under_all_and_kept_everywhere_else() {
    let dir = std::path::PathBuf::from("/tmp/marketplace");
    let all = install::InstallTarget::All;
    let pi_only = install::InstallTarget::Pi;

    assert_eq!(
        install::scoped_for(CodingAgent::Pi, all, Some(dir.clone())),
        None,
        "pi has no marketplace root, so the flag has no meaning for it under `all`"
    );
    for agent in [CodingAgent::Codex, CodingAgent::ClaudeCode] {
        assert_eq!(
            install::scoped_for(agent, all, Some(dir.clone())),
            Some(dir.clone()),
            "{agent:?} still gets the directory the user named"
        );
    }
    assert_eq!(
        install::scoped_for(CodingAgent::Pi, pi_only, Some(dir.clone())),
        Some(dir.clone()),
        "named explicitly, the flag is the user's stated intent and must still error"
    );
    assert_eq!(install::scoped_for(CodingAgent::Pi, all, None), None);
}

#[test]
fn doctor_accepts_a_managed_bundle_without_changing_personal_install_flags() {
    const DIGEST: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let cli = Cli::try_parse_from([
        "nemo-relay",
        "doctor",
        "--managed-bundle",
        "/opt/nvidia/nemo-relay-managed-v1",
        "--managed-bundle-sha256",
        DIGEST,
        "--json",
    ])
    .unwrap();
    let command = cli.command.unwrap();
    assert!(command.skips_logging());
    let Command::Doctor(command) = command else {
        panic!("expected doctor command");
    };
    assert_eq!(
        command.managed_bundle,
        Some(PathBuf::from("/opt/nvidia/nemo-relay-managed-v1"))
    );
    assert_eq!(command.managed_bundle_sha256.unwrap().to_string(), DIGEST);
    assert!(command.json);

    for arguments in [
        vec![
            "nemo-relay",
            "doctor",
            "--managed-bundle",
            "/managed",
            "--plugin",
            "codex",
            "--managed-bundle-sha256",
            DIGEST,
        ],
        vec![
            "nemo-relay",
            "doctor",
            "--managed-bundle",
            "/managed",
            "--managed-bundle-sha256",
            DIGEST,
            "--offline",
        ],
        vec!["nemo-relay", "doctor", "--managed-bundle", "/managed"],
        vec![
            "nemo-relay",
            "doctor",
            "--managed-bundle",
            "/managed",
            "--managed-bundle-sha256",
            "ABCDEF",
        ],
    ] {
        assert!(Cli::try_parse_from(arguments).is_err());
    }
}

#[test]
fn chatgpt_codex_base_url_cli_accepts_flags_and_environment() {
    let _env = crate::test_support::EnvScope::set(&[(
        "NEMO_RELAY_CHATGPT_CODEX_BASE_URL",
        Some(std::ffi::OsStr::new("https://env.example/codex")),
    )]);
    let cli = Cli::try_parse_from(["nemo-relay"]).unwrap();
    assert_eq!(
        cli.server.to_runtime().chatgpt_codex_base_url.as_deref(),
        Some("https://env.example/codex")
    );
    assert!(cli.server.to_runtime().requested_daemon_mode());
    let cli = Cli::try_parse_from([
        "nemo-relay",
        "--chatgpt-codex-base-url",
        "https://flag.example/codex",
    ])
    .unwrap();
    assert_eq!(
        cli.server.to_runtime().chatgpt_codex_base_url.as_deref(),
        Some("https://flag.example/codex")
    );
    let cli = Cli::try_parse_from([
        "nemo-relay",
        "run",
        "--chatgpt-codex-base-url",
        "https://run.example/codex",
        "--dry-run",
        "--",
        "codex",
    ])
    .unwrap();
    let Some(Command::Run(run)) = cli.command else {
        panic!("expected run command")
    };
    assert_eq!(
        run.chatgpt_codex_base_url.as_deref(),
        Some("https://run.example/codex")
    );
}

#[test]
fn doctor_accepts_daemon_address_and_rejects_invalid_origins() {
    let cli = Cli::try_parse_from([
        "nemo-relay",
        "doctor",
        "--daemon-address",
        "http://127.0.0.1:47633",
        "--offline",
    ])
    .unwrap();
    let Some(Command::Doctor(command)) = cli.command else {
        panic!("expected doctor");
    };
    assert_eq!(
        command.daemon_address.as_deref(),
        Some("http://127.0.0.1:47633")
    );
    for address in [
        "http://127.0.0.1",
        "http://127.0.0.1:47632/path",
        "http://0.0.0.0:47632",
    ] {
        assert!(
            Cli::try_parse_from(["nemo-relay", "doctor", "--daemon-address", address]).is_err()
        );
    }
    assert!(
        Cli::try_parse_from([
            "nemo-relay",
            "doctor",
            "--daemon-address",
            "http://127.0.0.1:47632",
            "--plugin",
            "all"
        ])
        .is_err()
    );
}
