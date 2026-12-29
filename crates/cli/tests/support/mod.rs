// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared helpers for CLI subprocess tests.

use std::path::PathBuf;
use std::process::Command;

pub fn gateway_command() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_nemo-relay"));
    isolate_profile(&mut command);
    command
}

pub fn isolate_profile(command: &mut Command) {
    // Windows can reuse a PID during a test run. Keep LLVM from merging into
    // an earlier child's profile and writing diagnostics to the CLI's stderr.
    if let Some(profile) = std::env::var_os("LLVM_PROFILE_FILE") {
        let path = PathBuf::from(profile);
        if let Some(name) = path.file_name() {
            let mut unique =
                std::ffi::OsString::from(format!("{}-", uuid::Uuid::now_v7().simple()));
            unique.push(name);
            command.env("LLVM_PROFILE_FILE", path.with_file_name(unique));
        }
    }
}
