// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::net::SocketAddr;

use semver::Version;
use serde_json::{Value, json};

use super::AgentDescriptor;
use crate::gateway::client::loopback_bind;

pub(super) mod assets;
pub(crate) mod doctor;
pub(super) mod host;
pub(crate) mod install;
pub(crate) mod launch;

pub(super) const DESCRIPTOR: AgentDescriptor = AgentDescriptor {
    argument: "claude",
    install_argument: "claude-code",
    label: "Claude Code",
    executable: "claude",
    hook_path: "/hooks/claude-code",
    version_product: "Claude Code",
    minimum_version: (2, 1, 121),
    hook_events: &[
        "SessionStart",
        "UserPromptSubmit",
        "UserPromptExpansion",
        "PreToolUse",
        "PostToolUse",
        "PostToolUseFailure",
        "SubagentStart",
        "SubagentStop",
        "Notification",
        "Stop",
        "StopFailure",
        "PreCompact",
        "PostCompact",
        "SessionEnd",
    ],
    capped_hook_events: (&[], 0),
};

pub(super) const GATEWAY_STARTUP_REMEDIATION: &str =
    "fix the reported cause, then reconnect the nemo-relay MCP server from /mcp in Claude Code";

pub(super) fn parse_version(raw: &str) -> Option<Version> {
    Version::parse(raw.strip_suffix(" (Claude Code)")?).ok()
}

pub(super) fn prompt_block(
    event: Option<&str>,
    gateway: SocketAddr,
    reason: &str,
    env: impl Fn(&str) -> Option<String>,
) -> Option<Value> {
    (event == Some("UserPromptSubmit")
        && env("ANTHROPIC_BASE_URL").is_some_and(|url| loopback_bind(&url) == Ok(gateway)))
    .then(|| json!({ "decision": "block", "reason": reason }))
}
