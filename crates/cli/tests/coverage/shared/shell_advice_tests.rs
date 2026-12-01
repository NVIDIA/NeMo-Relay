// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[test]
fn windows_advice_uses_powershell_and_cmd_syntax() {
    assert_eq!(path_variable(true), "%PATH%");
    let example = openai_api_key_example(true);
    assert!(example.contains("$env:OPENAI_API_KEY = \"sk-...\""));
    assert!(example.contains("set OPENAI_API_KEY=sk-..."));
    assert!(!example.contains("export "));
}

#[test]
fn unix_advice_uses_posix_shell_syntax() {
    assert_eq!(path_variable(false), "$PATH");
    assert_eq!(
        openai_api_key_example(false),
        "`export OPENAI_API_KEY=sk-...`"
    );
}
