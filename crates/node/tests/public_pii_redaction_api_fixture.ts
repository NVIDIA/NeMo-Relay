// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { builtinConfig, ComponentSpec, type BuiltinConfig, type Config, type Profile } from '../dist/pii_redaction.js';

const trajectoryContext: BuiltinConfig = {
  preset: 'trajectory_context',
  custom_mark_payload_policy: 'preserve',
  metric_string_attribute_allowlist: { 'gen_ai.operation.name': ['chat'] },
};

builtinConfig(trajectoryContext);

// @ts-expect-error PII redaction supports only the trajectory-context preset.
builtinConfig({ preset: 'unknown_preset' });

// @ts-expect-error PII redaction supports only the documented custom-mark policies.
builtinConfig({ custom_mark_payload_policy: 'unknown_policy' });

const profiles: Config = {
  version: 1,
  profiles: [
    { priority: 10, builtin: builtinConfig({ action: 'mask', detector: 'email' }) },
    {
      mode: 'targeted',
      targets: [{ document: 'llm.response.normalized', globs: ['/reasoning_parts/*/text'] }],
      builtin: { action: 'redact', detector: 'api_key' },
    },
    { enabled: false, local: { backend: 'example' } },
  ],
};

ComponentSpec(profiles);

// @ts-expect-error Surface flags belong to the single-policy form, not to a profile.
const flaggedProfile: Profile = { input: false };
void flaggedProfile;
