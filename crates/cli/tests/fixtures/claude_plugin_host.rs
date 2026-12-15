// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::path::Path;
use std::process::ExitCode;

const PLUGIN: &str = "nemo-relay-plugin";
const MARKETPLACE: &str = "nemo-relay-local";
const PLUGIN_ID: &str = "nemo-relay-plugin@nemo-relay-local";

fn main() -> ExitCode {
    let executable = std::env::current_exe().unwrap();
    let registry = executable.parent().unwrap();
    let plugin = registry.join("plugin.registered");
    let marketplace = registry.join("marketplace.registered");
    let arguments = std::env::args().skip(1).collect::<Vec<_>>();
    let arguments = arguments.iter().map(String::as_str).collect::<Vec<_>>();
    match arguments.as_slice() {
        ["--version"] => println!("2.1.341 (Claude Code)"),
        ["plugin", "list", "--json"] => print_registrations(&plugin, "id", PLUGIN_ID),
        ["plugin", "marketplace", "list", "--json"] => {
            print_registrations(&marketplace, "name", MARKETPLACE);
        }
        ["plugin", "marketplace", "add", _] => std::fs::write(&marketplace, "").unwrap(),
        ["plugin", "install", PLUGIN_ID, "--scope", "user"] => {
            std::fs::write(&plugin, "").unwrap();
        }
        ["plugin", "uninstall", PLUGIN] => {
            if registry.join("after-removal.json").exists() {
                std::fs::copy(
                    registry.parent().unwrap().join("install/claude-code.json"),
                    registry.join("state-before-removal.json"),
                )
                .unwrap();
            }
            if std::fs::remove_file(&plugin).is_err() {
                eprintln!(
                    "Failed to uninstall plugin \"{PLUGIN}\": Plugin \"{PLUGIN}\" not found in installed plugins"
                );
                return ExitCode::FAILURE;
            }
        }
        ["plugin", "marketplace", "remove", MARKETPLACE] => {
            if std::fs::remove_file(&marketplace).is_err() {
                eprintln!("Failed to remove marketplace: Marketplace '{MARKETPLACE}' not found");
                return ExitCode::FAILURE;
            }
            let settings = registry.join("after-removal.json");
            if settings.exists() {
                std::fs::copy(
                    settings,
                    registry.parent().unwrap().join(".claude/settings.json"),
                )
                .unwrap();
            }
        }
        _ => {
            eprintln!("unsupported arguments: {arguments:?}");
            return ExitCode::from(2);
        }
    }
    ExitCode::SUCCESS
}

fn print_registrations(registration: &Path, key: &str, value: &str) {
    if registration.exists() {
        println!("[{{\"{key}\":\"{value}\"}}]");
    } else {
        println!("[]");
    }
}
