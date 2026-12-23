<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Agent Runtime Trial Routing

Choose the runtime's setup guide from [Supported Integration Trials](built-in-integrations-try-now.md#agent-runtimes).

## Hermes

Distinguish native Relay readiness from configured event export. Follow the
native integration guide instead of installing a duplicate runtime, a former
integration plugin, or a CLI wrapper. For an installation-only question, stop
at readiness; for a quick start, continue through the guide's observable proof.

Use the guide's current diagnostics to distinguish relevant Relay failures
from unrelated optional-service warnings. Native availability alone is not
proof that events were captured.

If the installed Hermes version has no matching Relay quick start, start from
the [Hermes integration guide](https://hermes-agent.nousresearch.com/docs/integrations/nemo-relay)
and use the instructions that match the installed Hermes release.

## OpenClaw

Preserve the user's working provider and choose an isolated test agent and
gateway when the guide requires service changes. Do not restart or stop a
shared gateway for a trial.

Read the guide's current provider compatibility notes and configuration sample.
Apply a documented workaround only when it applies to the user's setup; do not
retain an older workaround after the guide replaces it. Package installation,
plugin registration, and runtime activation are distinct checks.

Follow the guide's output locations and gateway finalization before verification.
Before suggesting model blocking, check that the matched release documents it
and that the gateway invokes the opt-in hook with the required grants and
Relay last in the handler order. Use the guide's limits when suggesting a
next plugin.

For both runtimes, use [Guide-Based First-Value Checks](first-value.md).
