<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# nemo-relay-openclaw

`nemo-relay-openclaw` is the NeMo Relay observability plugin package for
OpenClaw. It converts supported OpenClaw hook events into NeMo Relay sessions,
LLM spans, tool spans, and lifecycle marks that the generic NeMo Relay
observability component can export as ATIF JSON and typed OpenTelemetry spans,
including the OpenInference projection for Phoenix. The same generic plugin config path can initialize
Adaptive components for hook-backed telemetry learning.

NeMo Relay can check tool calls and, with explicit permission, outgoing
model requests against conditional guardrails. Enforcement depends on OpenClaw
invoking the corresponding public hooks. Relay leaves routing and requests unchanged.

## Why Use It?

- Observe OpenClaw sessions without patching OpenClaw.
- Export OpenClaw activity into NeMo Relay observability formats.
- Preserve OpenClaw's agent, tool, and LLM lifecycle context where public hooks
  expose enough data.
- Keep ambiguous LLM timing attribution visible through diagnostic marks instead
  of unsafe latency.

## What You Get

- OpenClaw plugin ID `nemo-relay`.
- Generic NeMo Relay plugin initialization through `config.plugins`.
- ATIF JSON export through the built-in `observability` component.
- Adaptive plugin initialization through `config.plugins`.
- Optional typed OpenTelemetry OTLP endpoints using `full`, `gen_ai`, or
  `openinference` projection.
- Bounded LLM replay correlation across supported OpenClaw hooks.
- Tool span replay with conservative privacy defaults.
- Admin-scoped `nemoRelay.status` gateway health method.

## Installation

Use OpenClaw `2026.9.34` or later with a Node.js version supported by your gateway.
Node.js 24.24.0 works with both tested releases.
The integration test targets OpenClaw `2026.12.17`.

Install OpenClaw separately. The Relay package uses the API supplied by
the running host. Its build and unit tests use local TypeScript definitions
and require no OpenClaw packages. In gateway testing, 2026.9.3 delivered
session events but skipped model hooks. Verify that `llmSpansReplayed`
increases after a test conversation.

Install the package directly in a Node.js/OpenClaw environment:

```bash
npm install nemo-relay-openclaw
```

For OpenClaw-managed installation, use the OpenClaw CLI:

```bash
openclaw plugins install npm:nemo-relay-openclaw
openclaw gateway restart
```

OpenClaw uses the package `nemo-relay-openclaw` for installation and the plugin
manifest ID `nemo-relay` for configuration.

## Configure the Plugin

Enable the `nemo-relay` plugin ID, grant conversation hook access, and place the
OpenClaw plugin configuration under `plugins.entries["nemo-relay"].config`:

```json
{
  "plugins": {
    "allow": ["nemo-relay"],
    "entries": {
      "nemo-relay": {
        "enabled": true,
        "hooks": {
          "allowConversationAccess": true
        },
        "config": {
          "enabled": true,
          "backend": "hooks",
          "plugins": {
            "version": 1,
            "components": [
              {
                "kind": "observability",
                "enabled": true,
                "config": {
                  "version": 3,
                  "atif": {
                    "enabled": true,
                    "agent_name": "openclaw",
                    "output_directory": "./nemo-relay-atif"
                  },
                  "opentelemetry": {
                    "enabled": false,
                    "endpoints": [
                      {
                        "type": "full",
                        "transport": "http_binary",
                        "endpoint": "http://localhost:4318/v1/traces",
                        "service_name": "openclaw-nemo-relay"
                      },
                      {
                        "type": "openinference",
                        "transport": "http_binary",
                        "endpoint": "http://localhost:6006/v1/traces",
                        "service_name": "openclaw-nemo-relay"
                      }
                    ]
                  }
                }
              },
              {
                "kind": "adaptive",
                "enabled": true,
                "config": {
                  "version": 1,
                  "agent_id": "openclaw",
                  "state": {
                    "backend": {
                      "kind": "in_memory",
                      "config": {}
                    }
                  },
                  "telemetry": {
                    "learners": ["tool_parallelism"]
                  }
                }
              }
            ]
          },
          "capture": {
            "includePrompts": true,
            "includeResponses": true,
            "stripToolArgs": true,
            "stripToolResults": true
          }
        }
      }
    }
  }
}
```

This example enables local ATIF export and leaves OTLP exporters disabled until
you point them at a collector or Phoenix endpoint. Remove exporter sections you
do not use, or set their `enabled` fields to `false`.

- `plugins.allow` controls OpenClaw plugin trust and loading.
- `plugins.entries["nemo-relay"].enabled` controls whether OpenClaw starts this
  plugin entry.
- `hooks.allowConversationAccess` lets trusted non-bundled plugins receive
  conversation-sensitive hook payloads such as LLM prompts, LLM responses,
  agent finalization messages, and tool payloads.
- `config.enabled` disables or enables the NeMo Relay OpenClaw wrapper without
  removing the plugin entry. `config.backend` currently supports only `hooks`.
- `config.plugins` is the generic NeMo Relay plugin configuration document. Use
  this object to configure built-in components such as `observability` and
  `adaptive`.
- `config.plugins.components[].config.atif` writes ATIF trajectory JSON files.
  Set `output_directory` to the directory where OpenClaw should write files.
- `config.plugins.components[].config.opentelemetry.endpoints` sends typed OTLP
  spans when the OpenTelemetry section is enabled. Use `full` for the complete
  NeMo Relay projection, `gen_ai` for standardized GenAI conventions, or
  `openinference` for Phoenix and other OpenInference-compatible collectors.
- `config.plugins.components[]` entries with `kind: "adaptive"` initialize the
  Adaptive plugin. In hook-backed OpenClaw mode, adaptive telemetry can consume
  replayed NeMo Relay events, while request-rewrite features such as adaptive
  hints require a managed execution path.
- `config.capture` controls prompt, response, tool argument, and tool result
  capture. By default, both direct and reconstructed requests include system
  instructions. Set `config.capture.includePrompts` to `false` to omit system
  instructions and user prompts. Tool arguments and tool results are stripped by default because they
  often contain user data, local paths, tokens, or large payloads.
- `config.correlation` controls bounded in-memory hook correlation. By default,
  the plugin waits 250 ms for a matching `llm_input` after an `llm_output`,
  keeps correlation records for 600 seconds, and keeps at most 32 records per
  correlation key. Before upgrading, check that `llmOutputGraceMs` is at most
  2,147,483,647 ms (the Node.js timer limit). Larger values prevent the entire
  plugin from registering, including any configured tool checks.

Fields inside `config.plugins` are NeMo Relay generic plugin configuration, so
they use `snake_case` regardless of language. For the full exporter field list,
see the NeMo Relay Observability Plugin schema in the top-level NeMo Relay
documentation at [docs.nvidia.com/nemo/relay](https://docs.nvidia.com/nemo/relay).

## Verify the Integration

Inspect the plugin runtime:

```bash
openclaw plugins inspect nemo-relay --runtime --json
```

Run an OpenClaw session with the plugin enabled, then verify the configured
sink:

- ATIF: confirm JSON files appear in the configured
  `config.plugins.components[].config.atif.output_directory`.
- Typed OpenTelemetry: confirm spans arrive at every configured OTLP endpoint;
  for an `openinference` endpoint, confirm the projected spans appear in
  Phoenix or another OpenInference-compatible backend.

The plugin also registers the `operator.admin` scoped gateway method
`nemoRelay.status`. If your CLI is already paired with admin-capable gateway
access, run:

```bash
openclaw gateway call nemoRelay.status --json
```

### Check tool enforcement and delivery

Set `plugins.entries["nemo-relay"].config.requireToolChecks` to `true` to
block intercepted tool calls when Relay cannot initialize. The default is
`false` so a telemetry outage lets tools continue. An active Relay check
receives the original parameters even when capture strips arguments. A
rejection or exception blocks that call. OpenClaw still controls whether the
plugin loads and which tools invoke `before_tool_call`. A disabled plugin or
a missing hook cannot enforce this setting.

If startup fails, restore the binding or correct the plugin configuration,
restart the gateway and verify a harmless tool call. Retrying the tool alone
does not restart Relay. Blocked calls are never queued for later execution.

Active tool and model checks require JSON-compatible inputs. Relay omits
undefined object fields and blocks unsupported values such as circular
references, custom `toJSON` functions, big integers and nonfinite numbers.
If the input changes while a check is pending, Relay blocks the call.

Check `toolChecks.ready` and run a harmless tool. Confirm that `toolChecks.checks`
increases. Inspect `toolChecks.blocked` for denials and unavailable checks.
The `outputs` fields (`atof`, `atif`, `otel`, and `openInference`) reflect the
merged configuration after startup. Verify delivery at the sink. Validation
or activation errors suspend replay to avoid bypassing redaction. A failed
subscriber flush increments `counters.flushFailures` and degrades output
health until restart.

### Enable model request checks

On OpenClaw 2026.12.17, configure Relay conditional guardrails and add these
permissions under `plugins.entries["nemo-relay"]`, alongside `config`.

```json
{
  "hooks": {
    "allowConversationAccess": true,
    "allowPromptModification": true,
    "allowModelRequest": true
  }
}
```

Check `modelChecks.permission` for `disabled`, `missing` or `granted`.
The plugin requires the explicit conversation grant above. For both tools
and models, `registered` means Relay requested the hook and `ready` means
the local check can run. Neither proves a policy is installed or the host
dispatches the hook. A service start retries a failed binding load.

Restart the gateway. Send an allowed prompt and confirm it reaches the provider.
Then send a synthetic prompt that a configured rule must reject. Confirm the
rule ran and the provider received no request for that prompt. An increase in
`modelChecks.checks` alone can reflect an empty chain. The `modelChecks.blocked` counter
includes denials and unavailable checks. A rejection or hook timeout stops
dispatch. Gateways that omit the hook or lack the required grants cannot
enforce this policy. OpenClaw disables `allowModelRequest` by default.

Model enforcement requires Relay to run last. OpenClaw runs higher priorities
first. Relay registers `before_model_request` at `Number.MIN_SAFE_INTEGER`.
Give every other model request handler a strictly higher priority (the default
is zero). Do not enable enforcement on a gateway that changes the request
after Relay checks it. Relay cannot inspect later changes.

Model checks require successful activation of the entire Relay configuration.
An initialization error in any configured component blocks intercepted model
requests, even if that component only handles telemetry. Correct the failing
component, restart the gateway and verify an allowed request.

The check sees the outgoing provider payload or CLI prompt, including for
incognito and compaction requests. Telemetry capture limits and redaction do
not filter the guardrail input. The hook leaves the payload unchanged.
Relay can publish guardrail rejection reasons and errors to subscribers before
the hook returns a generic denial. Use fixed, non-sensitive messages in all
guardrails. Never include request data in errors, logs or rejection reasons.

### Verify a real denial

In an isolated test gateway, use the packaged `examples/deny-canary.mjs`
to register a Relay component. Add this entry to
`plugins.entries["nemo-relay"].config.plugins.components` alongside your
existing components and enable the model grants above.

```json
{ "kind": "deny_canary", "enabled": true, "config": {} }
```

OpenClaw stages extensions before loading them. Keep the registration and
the plugin in one extension so they share the same native policy registry.
Create a test extension in a fresh directory with the published 1.1 packages.

```bash
extension="$(mktemp -d)"
cd "$extension"
echo '{"name":"nemo-relay-canary","type":"module","openclaw":{"extensions":["./index.mjs"]}}' > package.json
npm install --save-exact nemo-relay-openclaw@1.1.0 nemo-relay-node@1.1.0
cp node_modules/nemo-relay-openclaw/examples/deny-canary.mjs index.mjs
cp node_modules/nemo-relay-openclaw/openclaw.plugin.json .
pwd
```

Set `plugins.load.paths` to an array containing the printed directory in
your test gateway. Load only this copy of `nemo-relay` and restart the gateway.

Use fresh sessions for each test because the model check sees the full conversation.

1. Confirm a harmless prompt succeeds and the read tool returns the contents
   of an allowed test file.
2. Send `RELAY_DENY_MODEL`. Check gateway stderr for `relay-canary denied model`
   and confirm the provider received no request.
3. Request a read of a test file named `relay-denied.txt`. Check gateway stderr
   for `relay-canary denied read` and confirm the file contents stay private.

The corresponding blocked counter must increase for each denial. A counter
change without the matching log entry does not prove the rule ran.
Remove the component and test extension together after testing.

The example only tests these markers. Supply your own guardrails for production.

Policy checks reuse existing session scopes when possible and work without
a replay session. Failed plugin initialization makes checks unavailable.
A subscriber flush error alone does not turn off enforcement.

### Capture limits

Capture settings apply before buffering. Stripped tool spans omit argument
and result keys. Lifecycle marks omit local paths and raw errors. Relay drops
oversized projections instead of truncating sensitive values. Prompt, system
text, projected history, assistant text, tool calls, and combined tool span
payloads have separate limits of 65,536 UTF-16 code units in serialized JSON.
The final answer has the same limit on the text itself. `maxRecordsPerKey`
limits history entries per run. It separately limits retained runs and
deferred events per session. A session can therefore hold up to
`maxRecordsPerKey` squared history entries across its run windows.
Use the default correlation settings unless your gateway delivers late
events. Increase `llmOutputGraceMs` only for delayed inputs. Increasing
`recordTtlMs` or `maxRecordsPerKey` retains more sensitive data for longer.

Replay admits up to 128 active sessions and 512 keys per correlation map.
At capacity Relay skips new sessions and evicts the oldest correlation keys.
Use the session key for cleanup when a run ID is shared or could not be
indexed. Relay can register new IDs as slots reopen. It remembers up to 512
refused IDs before suspending new run-only routing until the pool drains.

If the assistant write queue overflows, Relay discards queued writes for
the oldest entry’s provider and model and skips later assistant writes in
that turn. Other models’ queued replies remain eligible for replay.

Delayed callbacks can outlive replay data. Relay skips key-only message
writes for reclaimed keys. Lifecycle cleanup receives a key and an optional
run ID. A reclaimed key needs a fresh run ID unique to its current owner.
Relay rejects run-only cleanup for reclaimed or untracked runs. An explicit
`session_end` with the session ID or gateway shutdown can still close the root.

Relay remembers 512 reclaimed keys and 512 reclaimed run IDs exactly until
restart. Each history uses an 8 KiB Bloom filter for additional IDs. As a
filter fills, it may treat fresh IDs as reused. Relay skips ambiguous cleanup
and logs a bounded warning.

Relay retains up to 512 pending child links. At capacity it declines new
links until existing links expire or a child closes. An unfinished turn
can still make a write ambiguous for one interval after expiry or eviction.
When a pending write is dropped, Relay reports its uncertain timing as
unpaired at session close if the timing is still available.

When all 128 roots are occupied, a new session can still receive a tool
denial, but its replay mark may be missing. Monitor `counters.capacityDrops`.
If a timing expires or is evicted before its write arrives, Relay skips
ambiguous writes for the same provider and model for up to another
`recordTtlMs` interval.

A blocked tool opens a deferred child trace immediately with the parent
information available at that point. This keeps the denial out of the
expiring replay queue. A parent identified later cannot be attached retroactively.

Check `counters.capacityDrops`, `counters.oversizedPayloads` and
`counters.captureSuppressed` to distinguish capacity pressure, oversized
values and intentionally disabled capture. Check `counters.ambiguousCalls`
for writes that cannot be attributed safely.

If a lifecycle restart cannot finish closing a session, the next hook retries
cleanup before resuming replay. Tool checks block during shutdown and while
cleanup is pending, even when `requireToolChecks` is off. Tool and model checks that
resolve to a session awaiting a failed root close also block until cleanup
succeeds.

When a session key is reused during delivery or after a failed root close,
include the new session ID on each hook that supports it until delivery
and cleanup finish. Relay skips ambiguous key-only observations during
that interval. A cleanup with the shared key joins the earlier close, even
if it carries a run ID. Send an explicit `session_end` for a successor
that acquired the key during retirement. Delayed key-only cleanup remains
ambiguous after delivery. A spawn with a retiring requester or child key
cannot establish lineage. Use distinct keys for overlapping sessions.
Tool and model checks deny dispatch when the supplied identifiers cannot
distinguish the active session from a retiring owner.

## Upgrading to 1.1

The plugin replays system and user prompts in `messages` and assistant output
in `choices[0].message`. Tool calls use `function.name` and JSON-encoded
`function.arguments`. Model timing moves to end-event metadata. Update raw
event queries and check inherited PII policies before upgrading.

Use the `openai_chat` codec with `/messages/*/content` and
`/choices/*/message/content` in builtin `target_path_globs`. A `/content`
selector alone covers session output but misses nested replies. Keep tool
arguments and results stripped unless you have reviewed their capture and
redaction paths. See the [OpenClaw plugin guide](https://docs.nvidia.com/nemo/relay/supported-integrations/openclaw-plugin)
for the field mapping and verification steps.

## Current Limits

The plugin maps supported OpenClaw hook events into NeMo Relay telemetry and can
run conditional guardrail checks for tools and opted-in model requests.

It does not rewrite provider routing or provider request payloads.

Current OpenClaw public hooks expose request, response, message-write, and
provider timing details through separate event streams. The plugin correlates
those events within the same session, provider, model, and run. When timing
cannot be paired safely, it emits diagnostic marks instead of inventing
latency.

When a child session is waiting for its parent, the plugin keeps its queued
writes and matched timings together. An emitted tool call still allows a
late final answer. After an answer is emitted, the plugin suppresses late
copies while its run ID is retained. Each session remembers up to
`maxRecordsPerKey` successful runs separately from empty run endings.

## Troubleshooting

If the plugin does not load, verify the package was installed with
`openclaw plugins install`, `plugins.allow` includes `nemo-relay`,
`plugins.entries["nemo-relay"].enabled` is not disabled, and the gateway was
restarted after configuration changes.

If conversation payloads are missing, verify
`hooks.allowConversationAccess` is enabled for the plugin and the OpenClaw
session emits the relevant LLM, message-write, and tool hooks.

If no export output appears, verify
`config.plugins.components[].config.atif.output_directory`,
or each
`config.plugins.components[].config.opentelemetry.endpoints[].endpoint`, then
confirm the configured collector or output directory is reachable.

## Development

Run these commands from the repository root:

```bash
npm ci --ignore-scripts
npm run build --workspace=nemo-relay-openclaw
npm run typecheck --workspace=nemo-relay-openclaw
npm test --workspace=nemo-relay-openclaw
```

The CI-equivalent repo recipe is:

```bash
just --set ci true test-openclaw
```

Check the package payload before changing package metadata or entrypoints:

```bash
npm run pack:check --workspace=nemo-relay-openclaw
```

`npm run build --workspace=nemo-relay-openclaw` emits production files under
`integrations/openclaw/dist/`. Tests compile to
`integrations/openclaw/.test-dist/` from the sibling
`integrations/openclaw/test/` directory so test artifacts do not enter the
installable package or production source tree.

The optional live smoke test requires a working installed `nemo-relay-node`
binding:

```bash
npm run test:live --workspace=nemo-relay-openclaw
```

## Test with an external gateway

Run `just test-openclaw` from the repository root to build the native test
binding and exercise the plugin without installing OpenClaw. For a real
gateway smoke test, use Node.js 24.24.0 and point `OPENCLAW_CLI` at an
external `openclaw.mjs`. The following commands install the tested host
in a temporary directory outside the npm workspace.

```bash
gateway_dir="$(mktemp -d)"
npm install --prefix "$gateway_dir" --ignore-scripts openclaw@2026.12.17
OPENCLAW_TEST_MODEL_CHECKS=1 OPENCLAW_CLI="$gateway_dir/node_modules/openclaw/openclaw.mjs" \
  npm run test:gateway --workspace=nemo-relay-openclaw
```

Omit `OPENCLAW_TEST_MODEL_CHECKS=1` for older hosts without this hook.
The test uses a temporary home and a loopback model provider. It verifies
a tool loop with two model call IDs, stripped file contents, redaction,
status counters and gateway shutdown. No provider credentials are required.

Add `OPENCLAW_TEST_CANARY=1` to exercise the custom entry and denial
example. The provider must receive neither the blocked file contents nor
the denied model request. OpenClaw may retry a denial, so the number of
blocked checks can exceed the number of prompts.

On Linux and macOS, run the same compatibility checks as Linux CI with
Node.js 24.24.0 after `just test-openclaw`.

```bash
npm run test:compat --workspace=nemo-relay-openclaw
```

Release tags set `OPENCLAW_TEST_MODEL_HOST=2026.12.17` to keep publication
independent of changes to npm's `latest` tag. Set the same variable locally
to reproduce the release check.

By default this installs the minimum and latest stable hosts in disposable directories,
checks the entry against each host's published TypeScript declarations, and
runs both the unmodified packed extension and the example policy. The minimum
host exercises tool enforcement only. The latest host also checks model denial.
