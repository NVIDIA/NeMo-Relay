// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const plugin = require('../dist/plugin.js');
const piiRedaction = require('../dist/pii_redaction.js');

describe('pii_redaction plugin helpers', () => {
  it('validates an explicit response selector', () => {
    const report = plugin.validate({version: 1, components: [piiRedaction.ComponentSpec({
      mode: 'targeted', targets: [{document: 'llm.response.normalized', globs: ['/reasoning_parts/*/text']}],
      builtin: {action: 'redact', detector: 'email'},
    })]});
    assert.deepEqual(report.config.diagnostics, []);
  });

  it('builds defaults and plugin component shape', () => {
    assert.deepEqual(piiRedaction.defaultConfig(), {
      version: 1,
      mode: 'builtin',
      input: true,
      output: true,
      tool_input: true,
      tool_output: true,
      mark: true,
      priority: 100,
    });
    assert.deepEqual(piiRedaction.builtinConfig(), { action: 'remove' });
    assert.deepEqual(piiRedaction.builtinConfig({ target_path_globs: ['/messages/*/content'] }), {
      action: 'remove',
      target_path_globs: ['/messages/*/content'],
    });
    assert.deepEqual(
      piiRedaction.builtinConfig({
        preset: 'trajectory_context',
        custom_mark_payload_policy: 'preserve',
        metric_string_attribute_allowlist: { 'gen_ai.operation.name': ['chat'] },
      }),
      {
        preset: 'trajectory_context',
        custom_mark_payload_policy: 'preserve',
        metric_string_attribute_allowlist: { 'gen_ai.operation.name': ['chat'] },
      },
    );
    const trajectoryReport = plugin.validate({
      version: 1,
      components: [
        piiRedaction.ComponentSpec({
          ...piiRedaction.defaultConfig(),
          builtin: piiRedaction.builtinConfig({ preset: 'trajectory_context' }),
        }),
      ],
    }).config;
    assert.deepEqual(trajectoryReport.diagnostics, []);
    assert.deepEqual(piiRedaction.localModelConfig(), {});

    const component = piiRedaction.ComponentSpec({
      ...piiRedaction.defaultConfig(),
      builtin: piiRedaction.builtinConfig({ detector: 'email' }),
    });
    assert.equal(component.kind, piiRedaction.PII_REDACTION_PLUGIN_KIND);
    assert.equal(component.enabled, true);
  });

  it('lists builtin pii_redaction kind and validates bad values', () => {
    assert.equal(plugin.listKinds().includes(piiRedaction.PII_REDACTION_PLUGIN_KIND), true);
    const report = plugin.validate({
      version: 1,
      components: [
        piiRedaction.ComponentSpec({
          ...piiRedaction.defaultConfig(),
          input: false,
          output: false,
          builtin: piiRedaction.builtinConfig({ action: 'mask', detector: 'not_a_detector' }),
        }),
      ],
    }).config;
    assert.deepEqual(
      report.diagnostics.map((diagnostic) => diagnostic.field),
      ['builtin.detector'],
    );
  });
});
