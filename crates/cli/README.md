<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

[![License](https://img.shields.io/github/license/NVIDIA/NeMo-Relay)](https://github.com/NVIDIA/NeMo-Relay/blob/main/LICENSE)
[![GitHub](https://img.shields.io/badge/github-repo-blue?logo=github)](https://github.com/NVIDIA/NeMo-Relay/)
[![Release](https://img.shields.io/github/v/release/NVIDIA/NeMo-Relay?color=green)](https://github.com/NVIDIA/NeMo-Relay/releases)
[![Codecov](https://codecov.io/gh/NVIDIA/NeMo-Relay/branch/main/graph/badge.svg)](https://app.codecov.io/gh/NVIDIA/NeMo-Relay)
[![PyPI](https://img.shields.io/pypi/v/nemo-relay?color=4B8BBE&logo=pypi)](https://pypi.org/project/nemo-relay/)
[![npm node](https://img.shields.io/npm/v/nemo-relay-node?label=nemo-relay-node&color=CC3534&logo=npm)](https://www.npmjs.com/package/nemo-relay-node)
[![Crates.io](https://img.shields.io/crates/v/nemo-relay?label=nemo-relay&color=B7410E&logo=rust)](https://crates.io/crates/nemo-relay)
[![Crates.io](https://img.shields.io/crates/v/nemo-relay-adaptive?label=nemo-relay-adaptive&color=B7410E&logo=rust)](https://crates.io/crates/nemo-relay-adaptive)
[![Crates.io](https://img.shields.io/crates/v/nemo-relay-cli?label=nemo-relay-cli&color=B7410E&logo=rust)](https://crates.io/crates/nemo-relay-cli)
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/NVIDIA/NeMo-Relay)

# NeMo Relay

`nemo-relay-cli` installs the NeMo Relay CLI, the `nemo-relay` binary for local
coding-agent observability. It can configure supported coding-agent hooks, run
agents through an ephemeral gateway, and diagnose local agent and exporter
readiness.

The CLI is a Rust package in this repository, but most users should interact
with the installed `nemo-relay` command rather than link against the crate.

## Why Use It?

The CLI is designed for these tasks:

- **Observe existing coding agents**: Run Claude Code or Codex through a local
  NeMo Relay gateway without changing the agent
  itself.
- **Configure transparent runs interactively**: Use the setup wizard to write
  project or user configuration for supported agents.
- **Export local sessions**: Write ATIF trajectory files, ATOF event JSONL
  streams, or typed OpenTelemetry spans from one shared config model.
- **Diagnose setup readiness**: Check config layers, `plugins.toml` discovery,
  agent binaries, persistent coding-agent integrations, hook status,
  observability outputs, and shell completions with `nemo-relay doctor`.

## What You Get

The CLI provides these capabilities:

- **`nemo-relay` binary**: The executable installed by the `nemo-relay-cli`
  Cargo package.
- **First-run setup**: Bare `nemo-relay` launches setup when no config exists,
  then runs doctor once config is present.
- **Agent shortcuts**: `nemo-relay claude` and `nemo-relay codex` start
  observed agent runs.
- **Configuration inspection**: `nemo-relay config show --origin` shows the settings
  Relay uses and where each value comes from. It hides credential values and URL
  paths. Settings written directly in the system file take priority over environment variables
  and CLI flags.
- **Config-driven launch**: `nemo-relay run` resolves config, environment, and
  CLI overrides for deterministic non-interactive use.
- **Hook forwarding server**: A local gateway accepts agent hook events and
  provider-shaped OpenAI or Anthropic requests.
- **Persistent agent integration**: `nemo-relay install` configures Codex or
  Claude Code with one generated MCP bootstrap and the host's
  canonical lifecycle hooks.
- **Shared gateway lifecycle**: Every persistent integration launches the same
  host-neutral `nemo-relay mcp` client. Concurrent clients share one native
  gateway on `127.0.0.1:47632`.

## Installation Options

Install the prebuilt CLI from PyPI:

```bash
pip install nemo-relay-cli-bin
```

Install the Python API and matching CLI with the optional extra:

```bash
pip install "nemo-relay[cli]"
```

Building from source requires the Protocol Buffers compiler (`protoc`) 31.1
or later and Buf 1.75.0 or later. Install both tools on `PATH`, or set `PROTOC`
and `BUF` to their executable paths. The first build needs access to the Buf
Schema Registry to download the locked validation schema.

Build and install the CLI from crates.io with Cargo:

```bash
cargo install nemo-relay-cli
```

Unix curl:

```bash
curl -fsSL https://raw.githubusercontent.com/NVIDIA/NeMo-Relay/main/install.sh | sh
```

Windows PowerShell:

```powershell
irm https://raw.githubusercontent.com/NVIDIA/NeMo-Relay/main/install.ps1 | iex
```

For version pinning, custom installation directories, uninstalling a
script-installed CLI, verification, troubleshooting, and CLI usage, refer to the
[NeMo Relay installation guide](https://docs.nvidia.com/nemo/relay/getting-started/installation).

After installation, verify the binary with:

```bash
nemo-relay --version
```

## Getting Started

Run the first-time setup wizard:

```bash
nemo-relay
```

After setup, inspect local readiness:

```bash
nemo-relay doctor
```

To troubleshoot a specific configuration file, pass it explicitly. Doctor reports a missing or
invalid file in its configuration checks instead of stopping before diagnostics:

```bash
nemo-relay --config /path/to/config.toml doctor
```

Run a supported agent through the gateway:

```bash
nemo-relay codex
nemo-relay claude -- "summarize this repository"
```

Install persistent integrations for the supported agent CLIs on `PATH`:

```bash
nemo-relay install all
```

Use `run --dry-run` to inspect resolved config without spawning the agent:

```bash
nemo-relay run --agent codex --dry-run
```

## Configuration

User settings live at `~/.config/nemo-relay/config.toml` or
`$XDG_CONFIG_HOME/nemo-relay/config.toml`. Relay loads the user file first and the
system file second. System settings take priority. Pass `--config` to choose a
file in place of the user file. Relay still loads the system file. Relay ignores
repository-local `.nemo-relay/config.toml` files unless you select one explicitly.

### Set Up Agents

Run the following command to choose agents and save their settings in your user
`config.toml`:

```bash
nemo-relay config
```

### Edit Gateway Configuration

Use the config editor to change request limits, provider settings, agent
commands, and log output. Run the following command to open it:

```bash
nemo-relay config edit
```

By default, the editor opens your user `config.toml`. To open a different file,
pass `--config path/to/config.toml` before `config edit`. Both `config edit` and
`config edit --user` use that file. Use `--global` to edit the system file at
`/etc/nemo-relay/config.toml` on Unix or
`%ProgramData%\nemo-relay\config.toml` on Windows.

On Unix, the editor saves system files with mode `0644`, which lets other users
read them. The editor rejects authorization headers and static API keys in
global files. Store those values in a user config or environment variables.

The **Provider upstreams** menu includes URLs, response timeouts, and
credentials. For OpenAI and Anthropic, choose an API key, an authorization
header, or an API key helper. Setting one source removes the provider's other
sources from the selected file. The editor hides credentials and helper commands
and arguments during entry and in **Preview**.

Use **Operational logging** for `[logging]` and **Daemon logging** for
`[daemon.logging]`. Both support standard error (stderr) and file output. Log
files can use inline tables or `[[logging.sinks]]` and `[[daemon.logging.sinks]]`
entries. The editor keeps the format you use.

Select **Preview** to review your changes. Select **Save** to check and save the
file. These checks do not run API key helpers. If a check fails, the file stays
unchanged and the editor stays open. Select **Cancel** to leave without saving.

Refer to [Edit Gateway Configuration](../../docs/nemo-relay-cli/configuration.mdx#edit-gateway-configuration)
for menu details and helper setup.

### Per-Request Upstream Credentials

Configure `[upstream.openai_api_key_helper]` or
`[upstream.anthropic_api_key_helper]` in `config.toml`. Set `command` and `args`
to run your helper. Use `timeout_ms` to set its timeout in milliseconds.
The default timeout is 10 seconds.

By default, Relay runs the helper for each outbound request attempt. It reads
the token from stdout.

To reuse tokens, set `cache_ttl_ms` to a value greater than `0`. The value is in
milliseconds. Omit it or set it to `0` to disable caching. After the cache
interval ends, the next request refreshes the token. Requests that arrive during
a refresh wait for the same result. If the refresh fails, Relay stops those
requests. It does not use the old token or another credential. Relay keeps
cached tokens in memory, with a separate cache for each provider and upstream.

OpenAI uses bearer authentication. Anthropic uses `x-api-key` by default. Set
`auth_scheme = "bearer"` for an Anthropic endpoint that requires bearer
authentication.

Choose one credential source for each provider. You can use a helper, a static
API key, or a custom authorization header. If the helper fails, Relay stops the
request before sending it upstream.

With an OpenAI helper, Relay warns about and ignores `OPENAI_API_KEY` and
`NEMO_RELAY_OPENAI_AUTH_HEADER`. With an Anthropic helper, it warns about and
ignores `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_API_KEY`, and
`NEMO_RELAY_ANTHROPIC_AUTH_HEADER`. Without a helper, Relay can still use
environment API keys.

Refer to [Generate API Keys Per Request](../../docs/nemo-relay-cli/authentication.mdx#generate-api-keys-per-request)
for examples and credential routing rules.

### Unauthenticated HTTP Model Gateways

Personal gateways, managed workers, and daemon pass-through routing can explicitly
trust remote HTTP inference hosts through
`[upstream] insecure_http_model_hosts = ["inference-gateway.internal"]` in
`config.toml`. This is for unauthenticated upstreams only: configured provider
credentials conflict, and credential/custom headers are removed before forwarding.
HTTP exposes model content without encryption. HTTPS remains the default; remote
HTTP WebSockets do not support this exception. The same header filter applies to
managed request trailers. Entries are exact
DNS hostnames or canonical IP addresses, without schemes, ports, paths, or wildcards.
DNS matching ignores case and a trailing dot; any port or path on the listed host
is permitted. An explicit empty list revokes remote HTTP trust. Hardened
deployments can set `insecure_http_model_hosts = []` under `[upstream]` in the
system `config.toml` to prevent lower-priority files from enabling remote HTTP
model hosts. Omitting the setting preserves the lower-priority list.

### Edit Plugin Configuration

Use the plugin editor to change `plugins.toml`. These settings include
observability exporters and other Relay components. Run the following command
to open it:

```bash
nemo-relay plugins edit
```

The user plugin file lives at `~/.config/nemo-relay/plugins.toml` or
`$XDG_CONFIG_HOME/nemo-relay/plugins.toml`. Pass `--plugin-config-path` to choose
another file. If you pass `--config path/to/config.toml`, the editor uses
`path/to/plugins.toml` unless you also set `--plugin-config-path`. The default
editor and `--user` both open the selected file. Put path options before
`plugins edit`.

Use `--global` to edit `/etc/nemo-relay/plugins.toml` on Unix or
`%ProgramData%\nemo-relay\plugins.toml` on Windows. Other users can read this
file. On Unix, the editor saves it with mode `0644`. Keep credentials out of
global plugin files. The editor rejects values that the plugin schema marks
as secret.

The editor menu lists built-in plugins and the dynamic plugin references in
the selected file. Dynamic plugins with a JSON Schema provide structured field
controls. Other dynamic plugins use a JSON object editor.

The following example enables ATIF output:

```toml
version = 1

[[components]]
kind = "observability"
enabled = true

[components.config.atif]
enabled = true
output_directory = "./atif"
```

### Plugin Files and Policy

Relay loads the user or explicit plugin file first and the system file second.
An explicit file replaces the user file. System policy still applies. Relay
ignores repository-local `.nemo-relay/plugins.toml` files unless you select one
explicitly. Relay skips missing files. It loads each file only once, even if
multiple symlinks point to it.

With the default host policy, Relay treats dynamic plugins as required and
checks for a valid signature from a trusted public key. You can install and
inspect unsigned plugins. The default policy blocks their activation. An
explicit host policy can change these defaults.

Worker processes receive only the environment variables allowed for startup
and TLS. Native plugins run in the host process. Treat them as trusted host
code after verification.

## Documentation

Refer to [NeMo Relay Documentation](https://docs.nvidia.com/nemo/relay).

## Runtime Diagnostics Inspection

`nemo-relay diagnostics --query '<JSON>'` accepts selectors and continuations
within the HTTP adapter's 4,096-byte URI query budget, including `query=` and
percent encoding. Reuse the original selection with the returned continuation;
the CLI applies the same budget to both. Refer to
[CLI and Daemon Diagnostics](../../docs/operate-and-troubleshoot/diagnostics/cli.mdx) for
configuration and [Diagnostics API](../../docs/operate-and-troubleshoot/diagnostics/api.mdx)
for pagination and response limits.
