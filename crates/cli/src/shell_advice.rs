// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shell syntax used in user-facing setup and diagnostic messages.

pub(crate) fn path_variable(windows: bool) -> &'static str {
    if windows { "%PATH%" } else { "$PATH" }
}

pub(crate) fn openai_api_key_example(windows: bool) -> &'static str {
    if windows {
        "PowerShell: `$env:OPENAI_API_KEY = \"sk-...\"`; cmd: `set OPENAI_API_KEY=sk-...`"
    } else {
        "`export OPENAI_API_KEY=sk-...`"
    }
}

#[cfg(test)]
#[path = "../tests/coverage/shared/shell_advice_tests.rs"]
mod tests;
