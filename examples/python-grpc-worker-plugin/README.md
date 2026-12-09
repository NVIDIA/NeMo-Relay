<!--
SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Python gRPC Worker Plugin

This is the Python worker used by the NeMo Relay plugin guide. It supports all 17
`nvidia.nemo.relay.worker.v1` callback types. Configuration selects which callbacks
to register. The example shows annotations, pending marks, codec access, lazy
streams, and cleanup of scopes and cancelled work.

The worker targets Relay 1.x using the `nvidia.nemo.relay.worker.v1` protocol
(contract `1.0.0`). Its manifest requires `compat.relay = ">=1.0.0,<2.0"`.
Its tool continuation returns `ToolExecutionResult`. LLM execution callbacks
receive codec context before the continuation. Non-streaming callbacks can decode
a completed response. Streaming callbacks have request codec access only.

Install `uv` and Buf 1.75.0 or later. The tests build the SDK from source.
Run the tests from this directory.

```bash
uv run --locked --package nemo-relay-python-grpc-worker-example --group test pytest
```

Each test checks one behavior and can run on its own. The suite builds a wheel
in a clean temporary project. It checks the source digest, JSON Schema,
configuration, and all 17 registration types. Separate tests cover policies,
sanitizers, request changes, continuations, streams, marks, and scopes.

The seventeenth callback type is an optional conditional middleware guardrail.
The activation owns this guardrail. `registration_control.enabled` defaults to `false`. Its default kinds
are `["subscriber"]`, its target is `documentation-controlled-subscriber`, and its
reason is `disabled by documentation plugin`. The callback returns that reason for targets
whose names start with `documentation-controlled-` and returns `None` to leave other
matching targets enabled. The kinds, effective target, and reason must be nonempty. Refer to
[Conditional Middleware Guardrails](../../docs/about-nemo-relay/concepts/conditional-middleware-guardrails.mdx)
for the full runtime and ownership contract.

Refer to the [Python Worker guide](../../docs/build-plugins/workers/python.mdx)
for platform requirements and custom package indexes. The guide shows how to
install, test, and remove the worker in Bash and PowerShell.
