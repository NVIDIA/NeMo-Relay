<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Supported Integration Trials

Match the user's host and Relay release to the
[CLI harness inventory](https://docs.nvidia.com/nemo/relay/latest/nemo-relay-cli/about),
[supported integrations](https://docs.nvidia.com/nemo/relay/latest/supported-integrations/about),
and [quick-start index](https://docs.nvidia.com/nemo/relay/latest/getting-started/quick-start).
Use the links below to find a guide. The selected release's guide defines
setup, supported controls, and verification. If an older release lacks a
dedicated quick start, look for setup in that release's CLI or supported
integrations inventory. For a host-managed integration, check the host's
release guide too. Use the versioned docs or the matching release tag. For a
development preview, check the requested revision and identify unpublished
features and prerequisites.

## CLI Harnesses

Use the selected host's setup guide and the [CLI trial notes](cli-try-now.md).
The linked quick starts verify start and end records in a fresh Relay event
file (ATOF) after the wrapped run exits. Model capture requires supported
traffic through Relay's gateway. To edit or block model requests, use a managed
gateway route with the relevant Relay plugins configured.

| Setup guide | What you need | First evidence | What Relay can control |
|---|---|---|---|
| [Claude Code](https://docs.nvidia.com/nemo/relay/latest/getting-started/quick-start/claude-code) | Claude Code, Relay CLI, and authenticated Anthropic Messages access. | Turn, tool, and model records. | The pre-tool hook can block a call. Tool arguments stay as supplied. |
| [Codex CLI](https://docs.nvidia.com/nemo/relay/latest/getting-started/quick-start/codex) | Codex CLI, Relay CLI, a trusted Git directory, and authenticated OpenAI Responses access. | Turn, tool, and model records. | The pre-tool hook can block a call. Tool arguments stay as supplied. Remote activity can bypass local capture. |
| [pi (proof of concept)](https://docs.nvidia.com/nemo/relay/latest/getting-started/quick-start/pi) | Compatible pi and Node.js, the Relay CLI and pi extension, and an authenticated provider supported by Relay routing. | Agent, tool, and model records. | The extension can block tools and apply [edits that preserve the argument shape](https://docs.nvidia.com/nemo/relay/latest/nemo-relay-cli/pi#argument-transforms). Inline shell blocking applies in interactive and RPC modes. By default, tool calls can run when the gateway is unreachable. |

## Agent Runtimes

Use the [agent runtime trial notes](agent-runtimes-try-now.md) before changing
a gateway or enabling a plugin.

| Setup guide | What you need | First evidence | What Relay can control |
|---|---|---|---|
| [Hermes Agent](https://docs.nvidia.com/nemo/relay/latest/getting-started/quick-start/hermes) | A compatible Hermes installation with native Relay support and an authenticated tool-capable model. | Fresh ATOF agent, tool, and model records after a turn. | Managed middleware can edit or block wrapped calls. Check the installed Hermes release's integration guide for supported calls and bypasses such as overlapping turns and nested calls. |
| [OpenClaw](https://docs.nvidia.com/nemo/relay/latest/supported-integrations/openclaw-plugin) | A compatible OpenClaw gateway and Relay plugin package, a working provider, and a configured output. | Fresh output from the test session in the configured destination, such as a trajectory file (ATIF) or telemetry spans. Check for the tool or model record before claiming that call was captured. | Replay records activity. A separate pre-tool hook can block tools. Model blocking requires a compatible gateway and the documented opt-in hook. The plugin leaves requests unchanged. |

## Python Frameworks

Use the guide's Python requirements, integration extra, and provider setup.
Keep the project's package manager and framework wiring. The linked quick
starts check fresh ATOF records. To edit or block a request, use the managed
attachment with the relevant Relay plugins configured.

| Setup guide | What you need | First evidence | What Relay can control |
|---|---|---|---|
| [LangChain](https://docs.nvidia.com/nemo/relay/latest/getting-started/quick-start/langchain) | LangChain extra, a configured model, and Relay middleware and callbacks. | Agent, tool, and model records from one run. | Middleware supports request edits and blocks on wrapped tool and model calls. Callbacks report lifecycle activity. |
| [LangGraph](https://docs.nvidia.com/nemo/relay/latest/getting-started/quick-start/langgraph) | LangGraph extra and Relay callbacks. The local graph needs no provider credential. | Paired graph and node records. | The callback path observes the graph. Use the [managed ToolNode or agent middleware](https://docs.nvidia.com/nemo/relay/latest/supported-integrations/langgraph) for request edits and blocking on wrapped calls. |
| [Deep Agents](https://docs.nvidia.com/nemo/relay/latest/getting-started/quick-start/deep-agents) | Deep Agents extra, a configured model, and the Relay integration helper and callbacks. | Agent, tool, and model records from one run. | Wrapped model and tool calls support edits and blocks. A subagent scope alone does not show its internal calls use Relay middleware. |
| [Google ADK](https://docs.nvidia.com/nemo/relay/latest/getting-started/quick-start/google-adk) | Google ADK extra, a Gemini credential for the sample, and the Relay ADK plugin. | Agent, tool, and model records from one run. | Managed calls support edits and blocks. ADK live model calls and provider-run tools fall outside those controls. |

Follow [Guide-Based First-Value Checks](first-value.md). If the setup guide
names events without configuring where to see them, reuse an active Relay
output or follow the [Observability guide](https://docs.nvidia.com/nemo/relay/latest/configure-plugins/observability/about)
for the same release to set up one output.

To verify enforcement, first confirm an allowed call succeeds. Then try a
harmless call that a configured Relay rule should deny. Check that this rule
denied the call and that the tool never ran or the provider never received the
request. To verify a request edit, check what the tool or provider received.
