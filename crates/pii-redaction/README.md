<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# NeMo Relay PII Redaction

`nemo-relay-pii-redaction` is the first-party NeMo Relay plugin crate for
deterministic privacy redaction on tool and LLM observability payloads. It
ships the `pii_redaction` plugin contract, a production-ready `builtin`
backend, and the future `local_model` seam for model-backed detection and
redaction.

The plugin is designed for the common case where teams want a supported,
config-driven privacy policy surface instead of writing custom sanitize
middleware by hand.

## Key Features

NeMo Relay PII Redaction allows you to:

- Use `PiiRedactionConfig`, the canonical config contract for the top-level
  `pii_redaction` plugin component.
- Compose multiple ordered built-in or runtime-provided local-model policies
  inside one singleton component.
- Install deterministic redaction behavior through the NeMo Relay privacy
  plugin system instead of custom sanitize callbacks.
- Sanitize emitted tool request or response payloads and supported codec-backed
  LLM request/response payloads through one shared config surface.
- Choose explicit action semantics such as `remove`, `redact`,
  `regex_replace`, `hash`, or `mask`, depending on the privacy and debugging
  tradeoff you need.
- Use built-in detector presets as first-party detectors for common PII,
  structured secrets, and cloud credentials.
- Handle codec-aware LLMs with overlay support for `openai_chat`,
  `openai_responses`, `anthropic_messages`, `oci_genai`, and
  `gemini_generate_content`.
- Remove conversational trajectory content while preserving event structure,
  tool-call identity, model attribution, routing, usage, and cost analytics.
- Use the `local_model` config contract and provider registration surface for
  future model-backed implementations.

## Plugin Versus Raw Middleware

Use raw middleware when you need bespoke runtime logic. Use
`nemo-relay-pii-redaction` when you want a reusable privacy policy surface.

- **Raw middleware** gives you the generic hook mechanism and full code-level
  control.
- **`pii_redaction`** packages the common privacy policy contract on top of
  those hooks, including typed config, validation, editor support, detector
  presets, and cross-runtime behavior.

This crate does not change real callback arguments or return values. It
sanitizes emitted observability payloads through NeMo Relay sanitize guardrails.

## Installation

Install the plugin crate alongside the Rust SDK:

```bash
cargo add nemo-relay nemo-relay-pii-redaction
```

Building these crates requires `protoc` 31.1 or later and Buf 1.75.0 or later.
Install both on `PATH`, or select them with `PROTOC` and `BUF`. The first build
needs access to the Buf Schema Registry to download the locked validation schema.

For local source development:

```bash
cargo build -p nemo-relay-pii-redaction
cargo test -p nemo-relay-pii-redaction
```

## Getting Started

All SDKs and the CLI register `pii_redaction` automatically. Plugin configuration
controls activation. Custom embeddings using `nemo-relay-plugin-host` directly
can call this crate's component registration helper to choose their component set.

A profile-array config can apply multiple policies across every supported
sanitization surface:

```toml
[[components]]
kind = "pii_redaction"

[components.config]

[[components.config.profiles]]
mode = "builtin"
priority = 80

[components.config.profiles.builtin]
action = "redact"
detector = "email"

[[components.config.profiles]]
mode = "builtin"
priority = 90

[components.config.profiles.builtin]
action = "redact"
detector = "api_key"
```

Profiles execute by ascending priority, with array order breaking ties. Relay
assigns internal positional names such as `profile_0`; no user-supplied ID is
required. Profile-array mode covers marks, LLM and tool observability, and
scope metadata automatically. The original single-policy surface flags remain
available for backward compatibility but cannot be combined with `profiles`.

### Fail-Closed Trajectory Export

Use the `trajectory_context` preset when exported trajectories must retain
normalized analytical structure without retaining chat, reasoning, tool, or
multimodal payloads:

```toml
[[components]]
kind = "pii_redaction"
enabled = true

[components.config]
version = 1

[[components.config.profiles]]
mode = "builtin"
priority = 80

[components.config.profiles.builtin]
preset = "trajectory_context"
```

The preset discards original LLM request and response payloads and generates a
minimal provider-shaped projection from sanitized normalized annotations.
Only recognized built-in codec identities, or a configured legacy codec when
no active codec is present, are eligible for projection. Runtime and opaque
codec identities emit `{}` even when their payload resembles a built-in shape.
Unknown provider fields, extensions, additional choices or candidates, headers,
provider-native values, generic event data and metadata, category-profile extras,
and unknown custom-mark payloads cannot pass through that projection. Present
opaque typed JSON values become `{}`. The reserved `nemo_relay.log.severity` mark
metadata field is restored in canonical form when valid. Set
`custom_mark_payload_policy = "preserve"` only when an unknown custom-mark
producer is trusted and its original payload must remain available.

On custom scope start events, the preset keeps `nemo_relay_scope_role` when
its value is `turn`. The ATIF exporter uses this field to find the start of a
Claude Code trajectory.

The preset keeps `otel.status_code` values of `OK`, `ERROR`, and `UNSET`. For
`ERROR`, it keeps recognized `error.type` values, including `_OTHER`. The
`full` and `gen_ai` OpenTelemetry projections use `_OTHER` for errors without
a recognized type. The preset removes free-form status descriptions and
exception types. On guardrail scope end events, it keeps the reserved
`nemo_relay.guardrail.outcome` field when its value is `rejected` or `failed`.

Normalized LLM annotations retain message roles and content-part kinds; model,
tool, provider, and metric names; request tuning parameters; finish reasons;
token and cache usage; and normalized cost amounts, currency, and source
classification. Content strings and other application identifiers use the configured
replacement, which defaults to `[REDACTED]`. Opaque typed fields become `{}`;
approved typed numeric and boolean analytics remain available. Pricing provenance,
routing metadata, optimization contribution evidence, and unknown fields are
discarded. Relay event, parent, trace, and span identifiers are not sanitizer
fields, so trajectory hierarchy remains available.

Tool-call correlation IDs remain unchanged across LLM messages and tool
lifecycle events so exporters can associate results with the correct calls.
Response IDs and other application identifiers still use the replacement marker.

Provider, model, tool, and metric names are intentional free-form exceptions.
Producers must not place user content, secrets, or personal identifiers in those
name fields. Redacted application identifiers all use the same marker and must
not be used as correlation keys.

The preset can preserve explicitly approved, bounded string metric dimensions
without exposing arbitrary text:

```toml
[components.config.profiles.builtin.metric_string_attribute_allowlist]
"gen_ai.operation.name" = ["chat", "text_completion"]
```

Relay compares both the attribute name and value exactly and case-sensitively.
For string arrays, every element must be allowed or Relay drops the whole
attribute. Unlisted attributes, unexpected string values, and all numeric or
boolean attributes are dropped. The allowlist is empty by default and does
not apply to descriptions, mark metadata, category profiles, or non-metric
marks. Configure only fixed constants or bounded enum values; do not add
free-form identifiers or user-provided text.

The preset defines its own action and therefore cannot be combined with
`action`, `detector`, `pattern`, `target_paths`, or mask-specific fields. Its
optional `replacement` defaults to `[REDACTED]`.

## Built-In Backend

The shipped `builtin` backend supports these actions:

- `remove`
- `redact`
- `regex_replace`
- `hash`
- `mask`

The detector catalog includes:

- Common PII: `email`, `phone`, `ip_address`, `ipv6`, `url`
- Structured secrets: `api_key`, `uuid`, `bearer_token`, `jwt`, `credit_card`
- Cloud credentials: `aws_access_key_id`, `aws_secret_access_key`,
  `gcp_api_key`, `azure_storage_account_key`

Detector-aware masking defaults are available for the relevant detectors. For
high-risk secrets, prefer `redact` over partial `mask` behavior.

## Local Model Seam

`local_model` is included in the plugin contract now, but no runtime
implementation ships in this crate yet.

The seam exists so a future local detector/redactor backend can be added
without redesigning the public plugin surface. If `mode = "local_model"` is
configured today, the runtime expects a registered local backend provider and
fails fast if one is not installed.

## Documentation

[NeMo Relay documentation](https://docs.nvidia.com/nemo/relay)
