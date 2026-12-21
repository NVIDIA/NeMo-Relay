// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Plugin config and registration tests for the OpenClaw integration shell.
 */
import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import * as fs from 'node:fs/promises';
import * as os from 'node:os';
import * as path from 'node:path';
import { describe, it } from 'node:test';

import type { JsonValue } from 'nemo-relay-node/typed';

import entry from '../index.js';
import { NEMO_RELAY_OPENCLAW_JSON_SCHEMA, nemoRelayConfigSchema, parseConfig } from '../src/config.js';
import {
  defaultNemoRelayModuleLoader,
  type NemoRelayModuleLoader,
  type NemoRelayModules,
  type NemoRelayRuntimeModule,
} from '../src/modules.js';
import { registerNemoRelayPlugin } from '../src/runtime-state.js';
import type { OpenClawPluginApi, PluginLogger } from '../src/openclaw-api.js';
import { callGatewayStatus, type TestGatewayMethodHandler } from './gateway-status.js';

const liveSmokeEnabled = process.env.NEMO_RELAY_OPENCLAW_LIVE_SMOKE === '1';

describe('nemo-relay OpenClaw plugin shell', () => {
  it('loads the public entry and registers with a structural host', () => {
    const api = createApi();
    assert.equal(entry.id, api.id);
    assert.equal(entry.configSchema.safeParse({}).success, true);
    entry.register(api);
    assert.equal(api.calls.services.length, 1);
    assert.ok(api.calls.hooks.some(({ hookName }) => hookName === 'llm_output'));
  });

  it('applies hook-backend config defaults', () => {
    const config = parseConfig(undefined);

    assert.equal(config.enabled, true);
    assert.equal(config.backend, 'hooks');
    assert.deepEqual(config.plugins, { version: 1, components: [] });
    assert.deepEqual(config.capture, {
      includePrompts: true,
      includeResponses: true,
      stripToolArgs: true,
      stripToolResults: true,
    });
    assert.deepEqual(config.correlation, {
      llmOutputGraceMs: 250,
      recordTtlMs: 600_000,
      maxRecordsPerKey: 32,
    });
  });

  it('keeps the generic plugin config shape under top-level plugins', () => {
    const pluginConfig = {
      version: 1,
      components: [
        {
          kind: 'observability',
          enabled: true,
          config: {
            version: 1,
            atif: { enabled: true, agent_name: 'openclaw' },
          },
        },
      ],
      policy: { unknown_component: 'error' },
    };

    const config = parseConfig({ plugins: pluginConfig });

    assert.deepEqual(config.plugins, pluginConfig);
  });

  it('rejects nested settings that the manifest disallows before startup', () => {
    for (const invalid of [
      { capture: { stripToolArg: true } },
      { correlation: { recordTTL: 500 } },
      { plugins: { components: [{}] } },
      { plugins: { components: [{ kind: 'custom', enabled: 'false' }] } },
      { plugins: { components: [{ kind: 'custom', config: [] }] } },
      { plugins: { policy: { unknown_field: 'pass' } } },
    ]) {
      assert.equal(entry.configSchema.safeParse(invalid).success, false);
    }
  });

  it('rejects config sections that would lose settings during registration', () => {
    const inherited = Object.create({ kind: 'pii_redaction' });
    for (const config of [{ plugins: { components: [inherited] } }, { capture: new Map() }]) {
      assert.equal(entry.configSchema.safeParse(config).success, false);
    }
    assert.equal(entry.configSchema.safeParse({ capture: Object.create(null) }).success, true);
  });

  it('snapshots nested plugin configuration before lazy startup', () => {
    const component = { kind: 'pii_redaction', enabled: true };
    const policy = { unknown_component: 'error' };
    const config = parseConfig({ plugins: { components: [component], policy } });
    component.enabled = false;
    policy.unknown_component = 'ignore';
    assert.deepEqual(config.plugins.components, [{ kind: 'pii_redaction', enabled: true }]);
    assert.deepEqual(config.plugins.policy, { unknown_component: 'error' });
  });

  it('keeps adaptive components in the generic plugin config path', () => {
    const pluginConfig = {
      version: 1,
      components: [
        {
          kind: 'adaptive',
          enabled: true,
          config: {
            version: 1,
            agent_id: 'openclaw',
            state: {
              backend: {
                kind: 'in_memory',
                config: {},
              },
            },
            telemetry: {
              learners: ['tool_parallelism'],
            },
            adaptive_hints: {
              priority: 100,
              break_chain: false,
              inject_header: true,
              inject_body_path: 'nvext.agent_hints',
            },
          },
        },
      ],
    };

    const config = parseConfig({ plugins: pluginConfig });

    assert.deepEqual(config.plugins, pluginConfig);
  });

  it('rejects fractional plugin versions at the public configuration boundary', () => {
    assert.equal(entry.configSchema.safeParse({ plugins: { version: 1.5 } }).success, false);
  });

  it('rejects correlation limits that lose integer precision', () => {
    for (const key of ['recordTtlMs', 'maxRecordsPerKey']) {
      assert.equal(entry.configSchema.safeParse({ correlation: { [key]: 2 ** 53 } }).success, false);
    }
  });

  it('rejects unsupported backends and invalid correlation values', () => {
    assert.throws(
      () => parseConfig({ backend: 'managed_execution' }),
      /unsupported nemo-relay backend: managed_execution/,
    );
    assert.throws(
      () => parseConfig({ correlation: { llmOutputGraceMs: 2_147_483_648 } }),
      /timer limit/,
    );
    assert.throws(
      () => parseConfig({ correlation: { llmOutputGraceMs: -1 } }),
      /correlation\.llmOutputGraceMs must be a non-negative integer/,
    );
    assert.throws(
      () => parseConfig({ correlation: { recordTtlMs: 1.5 } }),
      /correlation\.recordTtlMs must be a non-negative integer/,
    );
    assert.throws(
      () => parseConfig({ correlation: { maxRecordsPerKey: 0 } }),
      /correlation\.maxRecordsPerKey must be a positive integer/,
    );
  });

  it('rejects removed specialized OpenClaw output fields with migration errors', () => {
    assert.throws(
      () => parseConfig({ atif: { enabled: true } }),
      /atif was removed; configure plugins\.components\[\]\.config\.atif/,
    );
    assert.throws(
      () => parseConfig({ telemetry: { otel: { enabled: true } } }),
      /telemetry was removed; configure plugins\.components\[\]\.config\.opentelemetry\.endpoints/,
    );
    assert.throws(
      () => parseConfig({ nemoRelay: { pluginConfig: { version: 1, components: [] } } }),
      /nemoRelay\.pluginConfig was removed; use top-level plugins instead/,
    );
  });

  it('wraps manifest JSON Schema in OpenClawPluginConfigSchema', () => {
    assert.equal(typeof nemoRelayConfigSchema.safeParse, 'function');
    assert.deepEqual(nemoRelayConfigSchema.jsonSchema, NEMO_RELAY_OPENCLAW_JSON_SCHEMA);
    assert.equal(nemoRelayConfigSchema.safeParse?.({ backend: 'hooks' }).success, true);
    assert.equal(nemoRelayConfigSchema.safeParse?.({ backend: 'bad' }).success, false);
    assert.equal(nemoRelayConfigSchema.safeParse?.({ atif: { enabled: true } }).success, false);
  });

  it('returns without side effects outside full registration mode', () => {
    const api = createApi({ registrationMode: 'discovery' });

    registerPlugin(api);

    assert.equal(api.calls.services.length, 0);
    assert.equal(api.calls.lifecycle.length, 0);
    assert.equal(api.calls.gatewayMethods.length, 0);
    assert.equal(api.calls.hooks.length, 0);
  });

  it('returns without side effects when disabled', () => {
    const api = createApi({ pluginConfig: { enabled: false } });

    registerPlugin(api);

    assert.equal(api.calls.services.length, 0);
    assert.equal(api.calls.lifecycle.length, 0);
    assert.equal(api.calls.gatewayMethods.length, 0);
    assert.equal(api.calls.hooks.length, 0);
    assert.deepEqual(api.messages.info, ['nemo-relay observability disabled by plugin config']);
  });

  it('returns without side effects when config parsing fails during registration', () => {
    const api = createApi({ pluginConfig: { backend: 'managed_execution' } });

    registerPlugin(api);

    assert.equal(api.calls.services.length, 0);
    assert.equal(api.calls.lifecycle.length, 0);
    assert.equal(api.calls.gatewayMethods.length, 0);
    assert.equal(api.calls.hooks.length, 0);
    assert.match(api.messages.warn[0] ?? '', /nemo-relay observability disabled because plugin config is invalid/);
  });

  it('registers service, lifecycle, and health surfaces in full mode', () => {
    const api = createApi();

    registerPlugin(api, async () => createModules());

    assert.deepEqual(
      api.calls.services.map((service) => service.id),
      ['nemo-relay-observability'],
    );
    assert.deepEqual(
      api.calls.lifecycle.map((lifecycle) => lifecycle.id),
      ['nemo-relay-observability-cleanup'],
    );
    assert.deepEqual(
      api.calls.gatewayMethods.map((method) => method.method),
      ['nemoRelay.status'],
    );
    assert.deepEqual(
      api.calls.hooks.map((hook) => hook.hookName),
      [
        'gateway_start',
        'gateway_stop',
        'session_start',
        'session_end',
        'llm_input',
        'llm_output',
        'model_call_started',
        'model_call_ended',
        'before_tool_call',
        'after_tool_call',
        'before_message_write',
        'agent_end',
        'before_agent_finalize',
        'subagent_spawned',
        'subagent_ended',
      ],
    );
  });

  it('requires explicit conversation access and honors prompt modification denial for model checks', () => {
    for (const hooks of [
      { allowModelRequest: true },
      { allowModelRequest: true, allowConversationAccess: true, allowPromptModification: false },
    ]) {
      const api = createApi();
      registerNemoRelayPlugin({ ...api, config: { plugins: { entries: { 'nemo-relay': { hooks } } } } });
      assert.ok(!api.calls.hooks.some(h => h.hookName === 'before_model_request'));
    }
  });

  it('retries a failed load on service start and distinguishes missing hook grants', async () => {
    const api = createApi();
    const hooks = { allowModelRequest: true, allowConversationAccess: true, allowPromptModification: false };
    let attempts = 0;
    registerNemoRelayPlugin({ ...api, config: { plugins: { entries: { 'nemo-relay': { hooks } } } } }, async () => {
      if (++attempts === 1) throw new Error('transient failure');
      return createModules();
    });
    const service = api.calls.services[0]!;
    const ctx = { stateDir: '/tmp/openclaw-state', config: {}, logger: api.logger };
    const status = () => callGatewayStatus(api.calls.gatewayMethods[0]!.handler);
    await service.start(ctx);
    assert.equal((await status()).state, 'degraded');
    await service.start(ctx);
    const recovered = await status();
    assert.equal(recovered.state, 'ready');
    assert.equal(recovered.toolChecks.ready, true);
    assert.equal(recovered.modelChecks.permission, 'missing');
    assert.equal(recovered.modelChecks.registered, false);
    assert.equal(recovered.modelChecks.ready, false);
    await service.stop(ctx);
  });

  it('blocks optional tools after gateway_stop when binding startup failed', async () => {
    const api = createApi();
    registerPlugin(api, async () => { throw new Error('unavailable'); });
    const check = api.calls.hooks.find(h => h.hookName === 'before_tool_call')!.handler;
    const tool = { toolName: 'read', params: {} };
    assert.equal(await check(tool, {}), undefined);
    await api.calls.hooks.find(h => h.hookName === 'gateway_stop')!.handler({ reason: 'shutdown' }, {});
    assert.deepEqual(await check(tool, {}), { block: true, blockReason: 'NeMo Relay guardrails unavailable' });
    const status = await callGatewayStatus(api.calls.gatewayMethods[0]?.handler);
    assert.equal(status.toolChecks.blocked, 1);
  });

  it('blocks tools and models instead of checking an isolated stack for a reused key', async () => {
    const modules = createModules();
    const api = createApi();
    const hooks = { allowConversationAccess: true, allowModelRequest: true };
    registerNemoRelayPlugin({ ...api, config: { plugins: { entries: { 'nemo-relay': { hooks } } } } },
      async () => modules);
    const invoke = (name: string, event: unknown, ctx: unknown) =>
      api.calls.hooks.find(h => h.hookName === name)!.handler(event, ctx);
    const first = { sessionId: 'a', sessionKey: 'shared' };
    const next = { ...first, sessionId: 'b' };
    await invoke('session_start', first, first);
    let release!: () => void;
    const pending = new Promise<void>(resolve => { release = resolve; });
    let started!: () => void;
    const flushing = new Promise<void>(resolve => { started = resolve; });
    modules.nf.flushSubscribers = async () => { started(); await pending; };
    const closing = invoke('session_end', { ...first, messageCount: 0 }, first);
    await flushing;
    try {
      await invoke('session_start', next, next);
      const key = { sessionKey: 'shared' };
      const tool = { toolName: 'read', params: {} };
      assert.deepEqual(await invoke('before_tool_call', tool, key), {
        block: true, blockReason: 'NeMo Relay tool check failed or denied execution',
      });
      await assert.rejects(async () => invoke('before_model_request', { payload: {} }, key), /denied execution/);
      assert.equal(modules.nf.calls.toolConditionalExecution.length, 0);
      assert.equal(await invoke('before_tool_call', tool, next), undefined);
    } finally {
      release();
      await closing;
      await api.calls.services[0]!.stop({ stateDir: '/tmp', config: {}, logger: api.logger });
    }
  });

  it('blocks on an unavailable binding only when tool checks are required', async () => {
    for (const requireToolChecks of [true, false]) {
      const api = createApi({ pluginConfig: { requireToolChecks } });
      registerPlugin(api, async () => { throw new Error('unavailable'); });
      const check = api.calls.hooks.find((hook) => hook.hookName === 'before_tool_call')!.handler;
      assert.deepEqual(await check({ toolName: 'read', params: {} }, {}), requireToolChecks
        ? { block: true, blockReason: 'NeMo Relay guardrails unavailable' }
        : undefined);
    }
  });

  it('rejects model input that disappears during startup before calling the guardrail', async () => {
    const api = createApi();
    const modules = createModules();
    const hooks = { allowConversationAccess: true, allowModelRequest: true };
    const event: { payload?: string } = { payload: 'private' };
    let calls = 0;
    modules.nf.llmConditionalExecution = async () => { calls += 1; };
    registerNemoRelayPlugin({ ...api, config: { plugins: { entries: { 'nemo-relay': { hooks } } } } },
      async () => {
        delete event.payload;
        return modules;
      });
    const check = api.calls.hooks.find(h => h.hookName === 'before_model_request')!.handler;
    await assert.rejects(async () => check(event, {}), /denied execution/);
    assert.equal(calls, 0);
    await api.calls.services[0]!.stop({ stateDir: '/tmp', config: {}, logger: api.logger });
  });

  it('rejects in-place model payload changes during the guardrail check', async () => {
    const api = createApi();
    const modules = createModules();
    const hooks = { allowConversationAccess: true, allowModelRequest: true };
    const payload = { messages: [{ role: 'user', content: 'original' }] };
    modules.nf.llmConditionalExecution = async () => { payload.messages[0]!.content = 'changed'; };
    registerNemoRelayPlugin({ ...api, config: { plugins: { entries: { 'nemo-relay': { hooks } } } } },
      async () => modules);
    const check = api.calls.hooks.find(h => h.hookName === 'before_model_request')!.handler;
    await assert.rejects(async () => check({ payload }, {}), /denied execution/);
    assert.equal(payload.messages[0]!.content, 'changed');
    await api.calls.services[0]!.stop({ stateDir: '/tmp', config: {}, logger: api.logger });
  });

  it('does not read a model payload or start Relay after permission is withdrawn', async () => {
    const api = createApi();
    const hooks = { allowConversationAccess: true, allowModelRequest: true };
    let loads = 0;
    let reads = 0;
    registerNemoRelayPlugin({ ...api, config: { plugins: { entries: { 'nemo-relay': { hooks } } } } },
      async () => { loads += 1; return createModules(); });
    hooks.allowConversationAccess = false;
    const check = api.calls.hooks.find(h => h.hookName === 'before_model_request')!.handler;
    const event = { get payload() { reads += 1; return {}; } };
    await assert.rejects(async () => check(event, {}), /denied execution/);
    assert.equal(reads, 0);
    assert.equal(loads, 0);
  });

  it('does not forward a model payload after conversation access is withdrawn', async () => {
    const api = createApi();
    const modules = createModules();
    const hooks = { allowConversationAccess: true, allowModelRequest: true };
    let calls = 0;
    modules.nf.llmConditionalExecution = async () => { calls += 1; };
    registerNemoRelayPlugin({ ...api, config: { plugins: { entries: { 'nemo-relay': { hooks } } } } },
      async () => {
        hooks.allowConversationAccess = false;
        return modules;
      });
    const check = api.calls.hooks.find(h => h.hookName === 'before_model_request')!.handler;
    await assert.rejects(async () => check({ payload: 'private' }, {}), /denied execution/);
    assert.equal(calls, 0);
    const status = await callGatewayStatus(api.calls.gatewayMethods[0]?.handler);
    assert.equal(status.modelChecks.ready, false);
    assert.equal(status.modelChecks.permission, 'missing');
    await api.calls.services[0]!.stop({ stateDir: '/tmp', config: {}, logger: api.logger });
  });

  it('fails closed on missing model input and binding failure without exposing the payload', async () => {
    const api = createApi();
    const hooks = { allowConversationAccess: true, allowModelRequest: true };
    let loads = 0;
    registerNemoRelayPlugin({ ...api, config: { plugins: { entries: { 'nemo-relay': { hooks } } } } }, async () => {
      loads += 1;
      throw new Error('sensitive binding detail');
    });
    const check = api.calls.hooks.find((hook) => hook.hookName === 'before_model_request')!.handler;
    const expected = { message: 'NeMo Relay model check unavailable or denied execution' };
    await assert.rejects(async () => check({}, {}), expected);
    assert.equal(loads, 0);
    await assert.rejects(async () => check({ payload: { prompt: 'private input' } }, {}), expected);
    assert.equal(loads, 1);
    const status = await callGatewayStatus(api.calls.gatewayMethods[0]!.handler);
    assert.equal(status.modelChecks.blocked, 2);
    assert.equal(status.modelChecks.checks, 0);
    assert.doesNotMatch(JSON.stringify([status, api.messages]), /private input|sensitive binding detail/);
  });

  it('blocks malformed tool calls instead of checking synthetic empty arguments', async () => {
    const modules = createModules();
    const api = createApi();
    registerPlugin(api, async () => modules);
    const check = api.calls.hooks.find(h => h.hookName === 'before_tool_call')!.handler;
    for (const event of [{ toolName: 'read' }, { toolName: 'read', params: null },
      { toolName: 'read', params: [] }, { toolName: ' ', params: {} }]) {
      assert.deepEqual(await check(event, {}), {
        block: true, blockReason: 'NeMo Relay tool check failed or denied execution',
      });
    }
    assert.equal(modules.nf.calls.toolConditionalExecution.length, 0);
    await api.calls.services[0]!.stop({ stateDir: '/tmp', config: {}, logger: api.logger });
  });

  it('blocks changes that would compare equal after telemetry conversion', async () => {
    const modules = createModules();
    const api = createApi();
    const hooks = { allowConversationAccess: true, allowModelRequest: true };
    registerNemoRelayPlugin({ ...api, config: { plugins: { entries: { 'nemo-relay': { hooks } } } } },
      async () => modules);
    const tool = { toolName: 'read', params: { id: '42' as unknown } };
    const model = { payload: { limit: null as unknown } };
    modules.nf.toolConditionalExecution = async () => { tool.params.id = 42n; };
    modules.nf.llmConditionalExecution = async () => { model.payload.limit = Infinity; };
    const invoke = (name: string, event: unknown) => api.calls.hooks.find(h => h.hookName === name)!.handler(event, {});
    assert.deepEqual(await invoke('before_tool_call', tool), {
      block: true, blockReason: 'NeMo Relay tool check failed or denied execution',
    });
    await assert.rejects(async () => invoke('before_model_request', model), /denied execution/);
    await api.calls.services[0]!.stop({ stateDir: '/tmp', config: {}, logger: api.logger });
  });

  it('rejects approvals for tool and model inputs changed in place during a check', async () => {
    const modules = createModules();
    const api = createApi();
    const hooks = { allowConversationAccess: true, allowModelRequest: true };
    registerNemoRelayPlugin({ ...api, config: { plugins: { entries: { 'nemo-relay': { hooks } } } } },
      async () => modules);
    const tool = { toolName: 'read', params: { path: 'allowed' } };
    const model = { payload: { messages: [{ content: 'allowed' }] } };
    modules.nf.toolConditionalExecution = async () => { tool.params.path = 'changed'; };
    modules.nf.llmConditionalExecution = async () => { model.payload.messages[0]!.content = 'changed'; };
    const invoke = (name: string, event: unknown) => api.calls.hooks.find(h => h.hookName === name)!.handler(event, {});
    assert.deepEqual(await invoke('before_tool_call', tool), {
      block: true, blockReason: 'NeMo Relay tool check failed or denied execution',
    });
    await assert.rejects(async () => invoke('before_model_request', model), /denied execution/);
    await api.calls.services[0]!.stop({ stateDir: '/tmp', config: {}, logger: api.logger });
  });

  it('rejects a model approval if the grant changes during the check', async () => {
    const modules = createModules();
    const api = createApi();
    const hooks = { allowConversationAccess: true, allowModelRequest: true };
    registerNemoRelayPlugin({ ...api, config: { plugins: { entries: { 'nemo-relay': { hooks } } } } },
      async () => modules);
    modules.nf.llmConditionalExecution = async () => { hooks.allowModelRequest = false; };
    const check = api.calls.hooks.find(h => h.hookName === 'before_model_request')!.handler;
    await assert.rejects(async () => check({ payload: {} }, {}), /denied execution/);
    await api.calls.services[0]!.stop({ stateDir: '/tmp', config: {}, logger: api.logger });
  });

  it('reuses the recorded scope when only the tool event carries the run ID', async () => {
    const modules = createModules();
    const api = createApi();
    registerPlugin(api, async () => modules);
    const invoke = (name: string, event: unknown) => api.calls.hooks.find(h => h.hookName === name)!.handler(event, {});
    const create = modules.nf.createScopeStack;
    let stacks = 0;
    modules.nf.createScopeStack = () => { stacks += 1; return create(); };
    await invoke('after_tool_call', { runId: 'run', toolName: 'read', params: {} });
    assert.equal(stacks, 1);
    assert.equal(await invoke('before_tool_call', { runId: 'run', toolName: 'read', params: {} }), undefined);
    assert.equal(stacks, 1);
    assert.equal(modules.nf.calls.toolConditionalExecution.length, 1);
    await api.calls.services[0]!.stop({ stateDir: '/tmp', config: {}, logger: api.logger });
  });

  it('denies tool and model checks on a retained scope without blocking unrelated sessions', async () => {
    const modules = createModules();
    const api = createApi({ pluginConfig: { requireToolChecks: true } });
    const hooks = { allowConversationAccess: true, allowModelRequest: true };
    registerNemoRelayPlugin({ ...api, config: { plugins: { entries: { 'nemo-relay': { hooks } } } } },
      async () => modules);
    const ctx = { stateDir: '/tmp', config: {}, logger: api.logger };
    const service = api.calls.services[0]!;
    await service.start(ctx);
    const invoke = (name: string, event: unknown, sessionId = 'first') =>
      api.calls.hooks.find(h => h.hookName === name)!.handler(event, { sessionId });
    await invoke('session_start', { sessionId: 'first' });
    const pop = modules.nf.popScope;
    modules.nf.popScope = () => { throw new Error('failed pop'); };
    await invoke('session_end', { sessionId: 'first', messageCount: 0 });
    modules.nf.popScope = pop;
    const tool = { toolName: 'read', params: {} };
    assert.deepEqual(await invoke('before_tool_call', tool), {
      block: true, blockReason: 'NeMo Relay tool check failed or denied execution',
    });
    await assert.rejects(async () => invoke('before_model_request', { payload: {} }), /denied execution/);
    assert.equal(modules.nf.calls.toolConditionalExecution.length, 0);
    assert.equal(await invoke('before_tool_call', tool, 'unrelated'), undefined);
    assert.equal(modules.nf.calls.toolConditionalExecution.length, 1);
    await invoke('session_end', { sessionId: 'first', messageCount: 0 });
    assert.equal(await invoke('before_tool_call', tool), undefined);
    await service.stop(ctx);
  });

  it('blocks an optional tool check interrupted by stop in the same tick', async () => {
    const modules = createModules();
    const api = createApi();
    registerPlugin(api, async () => modules);
    const ctx = { stateDir: '/tmp', config: {}, logger: api.logger };
    const service = api.calls.services[0]!;
    await service.start(ctx);
    const check = api.calls.hooks.find(h => h.hookName === 'before_tool_call')!.handler;
    const decision = check({ toolName: 'read', params: {} }, {});
    await service.stop(ctx);
    assert.deepEqual(await decision, { block: true, blockReason: 'NeMo Relay tool check failed or denied execution' });
  });

  it('rejects tool and model decisions from a retired policy after restart', async () => {
    const modules = createModules();
    const api = createApi();
    const hooks = { allowConversationAccess: true, allowModelRequest: true };
    registerNemoRelayPlugin({ ...api, config: { plugins: { entries: { 'nemo-relay': { hooks } } } } },
      async () => modules);
    const ctx = { stateDir: '/tmp/openclaw-state', config: {}, logger: api.logger };
    const service = api.calls.services[0]!;
    await service.start(ctx);
    let release!: () => void;
    let signalStart!: () => void;
    const pending = new Promise<void>((resolve) => { release = resolve; });
    const started = new Promise<void>((resolve) => { signalStart = resolve; });
    let arrived = 0;
    const pause = async () => {
      if (++arrived === 2) signalStart();
      await pending;
    };
    modules.nf.toolConditionalExecution = pause;
    modules.nf.llmConditionalExecution = pause;
    const invoke = (name: string, event: unknown) => api.calls.hooks.find(h => h.hookName === name)!.handler(event, {});
    const tool = invoke('before_tool_call', { toolName: 'read', params: {} });
    const model = invoke('before_model_request', { payload: {} });
    await started;
    await service.stop(ctx);
    await service.start(ctx);
    release();
    await assert.rejects(async () => model, /denied execution/);
    assert.deepEqual(await tool, { block: true, blockReason: 'NeMo Relay tool check failed or denied execution' });
    const restarted = await callGatewayStatus(api.calls.gatewayMethods[0]?.handler);
    assert.equal(restarted.toolChecks.blocked, 0);
    assert.equal(restarted.modelChecks.blocked, 0);
    await service.stop(ctx);
  });

  it('blocks hidden serializers before they can replace a checked argument', async () => {
    const modules = createModules();
    const api = createApi();
    registerPlugin(api, async () => modules);
    const check = api.calls.hooks.find(h => h.hookName === 'before_tool_call')!.handler;
    const params = Object.defineProperty({ path: 'allowed' }, 'toJSON', { value: () => ({ path: 'denied' }) });
    assert.deepEqual(await check({ toolName: 'read', params }, {}), {
      block: true, blockReason: 'NeMo Relay tool check failed or denied execution',
    });
    assert.equal(modules.nf.calls.toolConditionalExecution.length, 0);
    await api.calls.services[0]!.stop({ stateDir: '/tmp', config: {}, logger: api.logger });
  });

  it('checks array contents as serialized even with a custom iterator', async () => {
    const modules = createModules();
    const api = createApi();
    registerPlugin(api, async () => modules);
    const check = api.calls.hooks.find(h => h.hookName === 'before_tool_call')!.handler;
    const paths = ['denied'];
    Object.defineProperty(paths, Symbol.iterator, { value: () => ['allowed'].values() });
    await check({ toolName: 'read', params: { paths } }, {});
    assert.deepEqual(modules.nf.calls.toolConditionalExecution, [{ name: 'read', args: { paths: ['denied'] } }]);
    await api.calls.services[0]!.stop({ stateDir: '/tmp', config: {}, logger: api.logger });
  });

  it('checks unstripped tool parameters and returns a safe block decision on rejection', async () => {
    const modules = createModules();
    const api = createApi();
    registerPlugin(api, async () => modules);
    const check = api.calls.hooks.find((hook) => hook.hookName === 'before_tool_call')!.handler;
    const event = { toolName: 'shell', params: { command: 'pwd' } };
    const ctx = { sessionId: 'session-1', runId: 'run-1' };
    assert.equal(await check(event, ctx), undefined);
    assert.deepEqual(modules.nf.calls.toolConditionalExecution, [{ name: 'shell', args: event.params }]);
    modules.nf.toolConditionalExecution = async () => { throw new Error('sensitive policy details'); };
    assert.deepEqual(await check(event, ctx), {
      block: true, blockReason: 'NeMo Relay tool check failed or denied execution',
    });
  });

  it('uses config parsed during registration when service starts', async () => {
    const api = createApi({ pluginConfig: { correlation: { maxRecordsPerKey: 1 } } });

    registerPlugin(api, async () => createModules());
    api.pluginConfig = { backend: 'managed_execution' };

    const service = api.calls.services[0];
    assert.ok(service);
    try {
      await assert.doesNotReject(async () => {
        await service.start({ stateDir: '/tmp/openclaw-state', config: {} as never, logger: api.logger });
      });
    } finally {
      await service.stop?.({ stateDir: '/tmp/openclaw-state', config: {} as never, logger: api.logger });
    }
  });

  it('validates and initializes configured generic plugin components', async () => {
    const configuredPlugins = {
      version: 1,
      components: [
        {
          kind: 'observability',
          enabled: true,
          config: {
            version: 4,
            atif: { enabled: true, agent_name: 'openclaw' },
            opentelemetry: {
              enabled: true,
              endpoints: [
                { type: 'full', endpoint: 'http://otel.example' },
                { type: 'openinference', endpoint: 'http://phoenix.example' },
              ],
            },
          },
        },
        {
          kind: 'adaptive',
          enabled: true,
          config: {
            version: 1,
            agent_id: 'openclaw',
            state: {
              backend: {
                kind: 'in_memory',
                config: {},
              },
            },
            telemetry: {
              learners: ['tool_parallelism'],
            },
          },
        },
      ],
    };
    const modules = createModules();
    const api = createApi({ pluginConfig: { plugins: configuredPlugins } });

    registerPlugin(api, async () => modules);
    const service = api.calls.services[0];
    assert.ok(service);
    try {
      await service.start({ stateDir: '/tmp/openclaw-state', config: {} as never, logger: api.logger });

      assert.deepEqual(modules.pluginHost.calls.validate, [configuredPlugins]);
      assert.deepEqual(modules.pluginHost.calls.initialize, [configuredPlugins]);
      const status = await callGatewayStatus(api.calls.gatewayMethods[0]?.handler);
      assert.equal(status.status.state, 'ready');
      assert.deepEqual(status.outputs, {
        atof: 'disabled',
        atif: 'enabled',
        otel: 'enabled',
        openInference: 'enabled',
      });
    } finally {
      await service.stop?.({ stateDir: '/tmp/openclaw-state', config: {} as never, logger: api.logger });
    }
  });

  it('passes adaptive helper components through plugin host initialization', async () => {
    const modules = createModules();
    const configuredPlugins = {
      version: 1,
      components: [
        modules.adaptive.ComponentSpec({
          version: 1,
          agent_id: 'openclaw-helper',
          state: {
            backend: {
              kind: 'in_memory',
              config: {},
            },
          },
          adaptive_hints: {
            priority: 100,
            break_chain: false,
            inject_header: true,
            inject_body_path: 'nvext.agent_hints',
          },
        }),
      ],
    };
    const api = createApi({ pluginConfig: { plugins: configuredPlugins } });

    registerPlugin(api, async () => modules);
    const service = api.calls.services[0];
    assert.ok(service);
    try {
      await service.start({ stateDir: '/tmp/openclaw-state', config: {} as never, logger: api.logger });

      assert.deepEqual(modules.pluginHost.calls.validate, [configuredPlugins]);
      assert.deepEqual(modules.pluginHost.calls.initialize, [configuredPlugins]);
      assert.equal(configuredPlugins.components[0]?.kind, modules.adaptive.ADAPTIVE_PLUGIN_KIND);
      assert.equal(configuredPlugins.components[0]?.enabled, true);
    } finally {
      await service.stop?.({ stateDir: '/tmp/openclaw-state', config: {} as never, logger: api.logger });
    }
  });

  it('reports OpenInference destinations from resolved traces', async () => {
    const modules = createModules({
      resolvedConfig: { components: [{ kind: 'observability', config: {
        opentelemetry: { enabled: true, traces: [{ type: 'openinference' }] },
      } }] },
    });
    const api = createApi();
    registerPlugin(api, async () => modules);
    const service = api.calls.services[0]!;
    const ctx = { stateDir: '/tmp', config: {}, logger: api.logger };
    await service.start(ctx);
    const status = await callGatewayStatus(api.calls.gatewayMethods[0]?.handler);
    assert.equal(status.outputs.openInference, 'enabled');
    await service.stop(ctx);
  });

  it('reports merged ATOF configuration and a failed subscriber flush without exposing error text', async () => {
    const modules = createModules({
      resolvedConfig: { components: [{ kind: 'observability', config: { atof: { enabled: true } } }] },
    });
    modules.nf.flushSubscribers = async () => { throw new Error('secret'); };
    const api = createApi();
    registerPlugin(api, async () => modules);
    const ctx = { sessionId: 'session' };
    const invoke = (name: string, event: unknown) => api.calls.hooks.find(h => h.hookName === name)!.handler(event, ctx);
    await invoke('session_start', ctx);
    const status = () => callGatewayStatus(api.calls.gatewayMethods[0]?.handler);
    const before = await status();
    assert.equal(before.outputs.atof, 'enabled');
    await invoke('before_tool_call', { toolName: 'read', params: {} });
    await invoke('session_end', { ...ctx, messageCount: 0 });
    const after = await status();
    assert.equal(after.counters.flushFailures, 1);
    assert.equal(after.outputs.atof, 'degraded');
    assert.equal(before.counters.flushFailures, 0);
    assert.equal(after.toolChecks.ready, true);
    assert.equal(after.toolChecks.checks, 1);
    assert.doesNotMatch(JSON.stringify([after, api.messages]), /secret/);
    await api.calls.services[0]!.stop?.({ stateDir: '/tmp', config: {} as never, logger: api.logger });
    const stopped = await status();
    assert.equal(stopped.outputs.atof, 'degraded');
    assert.equal(stopped.counters.flushFailures, 1);
  });

  it('skips telemetry when plugin host validation fails', async () => {
    const modules = createModules({
      validateDiagnostics: [{ level: 'error', code: 'bad_config', message: 'invalid' }],
    });
    const api = createApi({
      pluginConfig: {
        plugins: {
          version: 1,
          components: [
            {
              kind: 'observability',
              config: { version: 1, atif: { enabled: true } },
            },
          ],
        },
      },
    });

    registerPlugin(api, async () => modules);
    const service = api.calls.services[0];
    assert.ok(service);
    try {
      await service.start({ stateDir: '/tmp/openclaw-state', config: {} as never, logger: api.logger });

      const sessionStart = api.calls.hooks.find((hook) => hook.hookName === 'session_start');
      assert.ok(sessionStart);
      await sessionStart.handler({ sessionId: 'session-1' }, { sessionId: 'session-1' });

      const status = await callGatewayStatus(api.calls.gatewayMethods[0]?.handler);
      assert.deepEqual(
        modules.nf.calls.event.map((event) => event.name),
        [],
      );
      assert.equal(status.status.state, 'degraded');
      assert.equal(status.initializedPluginHost, false);
      assert.equal(status.outputs.atif, 'degraded');
    } finally {
      await service.stop?.({ stateDir: '/tmp/openclaw-state', config: {} as never, logger: api.logger });
    }
  });

  it('suspends replay on activation errors even after validation warnings', async () => {
    const modules = createModules({
      validateDiagnostics: [{ level: 'warning', code: 'warning', message: 'private settings' }],
      initializeDiagnostics: [{ level: 'error', code: 'failure', message: 'private detail' }],
    });
    const api = createApi();
    registerPlugin(api, async () => modules);
    const service = api.calls.services[0]!;
    const ctx = { stateDir: '/tmp', config: {}, logger: api.logger };
    await service.start(ctx);
    try {
      await api.calls.hooks.find(h => h.hookName === 'session_start')!.handler({ sessionId: 's' }, {});
      const status = await callGatewayStatus(api.calls.gatewayMethods[0]?.handler);
      assert.equal(status.status.state, 'degraded');
      assert.equal(status.status.reason, 'NeMo Relay plugin host initialization reported errors');
      assert.equal(modules.nf.calls.event.length, 0);
      assert.doesNotMatch(JSON.stringify([api.messages, status]), /private/);
    } finally {
      await service.stop(ctx);
    }
    assert.equal(modules.pluginHost.calls.close, 1);
  });

  it('reports configured outputs degraded when plugin host initialization returns error diagnostics', async () => {
    const modules = createModules({
      initializeDiagnostics: [{ level: 'error', code: 'activation_failed', message: 'failed to activate' }],
    });
    const api = createApi({
      pluginConfig: {
        plugins: {
          version: 1,
          components: [
            {
              kind: 'observability',
              config: { version: 1, atif: { enabled: true } },
            },
          ],
        },
      },
    });

    registerPlugin(api, async () => modules);
    const service = api.calls.services[0];
    assert.ok(service);
    try {
      await service.start({ stateDir: '/tmp/openclaw-state', config: {} as never, logger: api.logger });

      const status = await callGatewayStatus(api.calls.gatewayMethods[0]?.handler);
      assert.equal(status.status.state, 'degraded');
      assert.equal(status.status.reason, 'NeMo Relay plugin host initialization reported errors');
      assert.equal(status.initializedPluginHost, true);
      assert.equal(status.outputs.atif, 'degraded');
    } finally {
      await service.stop?.({ stateDir: '/tmp/openclaw-state', config: {} as never, logger: api.logger });
    }
  });

  it('degrades hook replay when plugin host validation throws', async () => {
    const modules = createModules({
      validateThrows: new Error('invalid plugin document'),
    });
    const api = createApi({
      pluginConfig: {
        plugins: {
          version: 1,
          components: [{ kind: 'unknown' }],
        },
      },
    });

    registerPlugin(api, async () => modules);
    const service = api.calls.services[0];
    assert.ok(service);
    try {
      await assert.doesNotReject(async () => {
        await service.start({ stateDir: '/tmp/openclaw-state', config: {} as never, logger: api.logger });
      });

      const sessionStart = api.calls.hooks.find((hook) => hook.hookName === 'session_start');
      assert.ok(sessionStart);
      await sessionStart.handler({ sessionId: 'session-1' }, { sessionId: 'session-1' });

      const status = await callGatewayStatus(api.calls.gatewayMethods[0]?.handler);
      assert.equal(status.status.state, 'degraded');
      assert.equal(status.initializedPluginHost, false);
      assert.match(status.status.reason, /failed to validate NeMo Relay plugin host config/);
      assert.deepEqual(
        modules.nf.calls.event.map((event) => event.name),
        [],
      );
    } finally {
      await service.stop?.({ stateDir: '/tmp/openclaw-state', config: {} as never, logger: api.logger });
    }
  });

  it(
    'exports ATIF with the documented observability component through the real plugin host',
    { skip: !liveSmokeEnabled },
    async () => {
      const outputDir = await fs.mkdtemp(path.join(os.tmpdir(), 'nemo-relay-openclaw-observability-'));
      const api = createApi({
        pluginConfig: {
          plugins: {
            version: 1,
            components: [
              {
                kind: 'observability',
                enabled: true,
                config: {
                  version: 1,
                  atif: {
                    enabled: true,
                    agent_name: 'openclaw',
                    output_directory: outputDir,
                    filename_template: 'openclaw-e2e-{session_id}.json',
                  },
                },
              },
            ],
          },
        },
      });
      let serviceStarted = false;

      try {
        registerPlugin(api, defaultNemoRelayModuleLoader);
        const service = api.calls.services[0];
        assert.ok(service);
        await service.start({ stateDir: outputDir, config: {} as never, logger: api.logger });
        serviceStarted = true;

        const sessionStart = api.calls.hooks.find((hook) => hook.hookName === 'session_start');
        const sessionEnd = api.calls.hooks.find((hook) => hook.hookName === 'session_end');
        assert.ok(sessionStart);
        assert.ok(sessionEnd);
        await sessionStart.handler({ sessionId: 'session-1' }, { sessionId: 'session-1' });
        await sessionEnd.handler(
          { sessionId: 'session-1', messageCount: 1, reason: 'done' },
          { sessionId: 'session-1' },
        );

        const files = await fs.readdir(outputDir);
        const atifFile = files.find((file) => file.startsWith('openclaw-e2e-') && file.endsWith('.json'));
        assert.ok(atifFile, 'expected generic observability ATIF export');
        const exported = JSON.parse(await fs.readFile(path.join(outputDir, atifFile), 'utf8')) as unknown;
        assert.equal(typeof exported, 'object');

        const status = await callGatewayStatus(api.calls.gatewayMethods[0]?.handler);
        assert.equal(status.status.state, 'ready');
        assert.equal(status.outputs.atif, 'enabled');
      } finally {
        if (serviceStarted) {
          await api.calls.services[0]?.stop?.({ stateDir: outputDir, config: {} as never, logger: api.logger });
        }
        await fs.rm(outputDir, { recursive: true, force: true });
      }
    },
  );

  it('keeps sessions and exporters alive from gateway_stop until service stop', async () => {
    const modules = createModules();
    const api = createApi();

    registerPlugin(api, async () => modules);
    const service = api.calls.services[0];
    assert.ok(service);
    await service.start({ stateDir: '/tmp/openclaw-state', config: {} as never, logger: api.logger });

    const sessionStart = api.calls.hooks.find((hook) => hook.hookName === 'session_start');
    const gatewayStop = api.calls.hooks.find((hook) => hook.hookName === 'gateway_stop');
    assert.ok(sessionStart);
    assert.ok(gatewayStop);
    await sessionStart.handler({ sessionId: 'session-1' }, { sessionId: 'session-1' });
    await gatewayStop.handler({ reason: 'test_stop' }, {});

    const status = await callGatewayStatus(api.calls.gatewayMethods[0]?.handler);
    assert.equal(status.status.state, 'ready');
    assert.equal(status.counters.marksEmitted, 1);
    assert.equal(modules.pluginHost.calls.initialize.length, 1);
    assert.equal(modules.pluginHost.calls.close, 0);

    const sessionEnd = api.calls.hooks.find((hook) => hook.hookName === 'session_end');
    assert.ok(sessionEnd);
    await sessionEnd.handler(
      { sessionId: 'session-1', messageCount: 1, reason: 'shutdown' },
      { sessionId: 'session-1' },
    );
    assert.equal(modules.pluginHost.calls.close, 0);
    await service.stop?.({ stateDir: '/tmp/openclaw-state', config: {} as never, logger: api.logger });
    const stoppedStatus = await callGatewayStatus(api.calls.gatewayMethods[0]?.handler);
    assert.equal(stoppedStatus.status.state, 'stopped');
    assert.equal(stoppedStatus.counters.marksEmitted, 2);
    assert.equal(modules.pluginHost.calls.close, 1);
    assert.deepEqual(
      modules.nf.calls.event.map((event) => event.name),
      ['openclaw.session_start', 'openclaw.session_end'],
    );
  });

  it('does not lazily initialize during gateway shutdown but permits explicit service start', async () => {
    const modules = createModules();
    const api = createApi();
    registerPlugin(api, async () => modules);
    const gatewayStop = api.calls.hooks.find((hook) => hook.hookName === 'gateway_stop');
    const sessionStart = api.calls.hooks.find((hook) => hook.hookName === 'session_start');
    const service = api.calls.services[0];
    assert.ok(gatewayStop);
    assert.ok(sessionStart);
    assert.ok(service);

    await gatewayStop.handler({ reason: 'shutdown' }, {});
    await sessionStart.handler({ sessionId: 'late-session' }, { sessionId: 'late-session' });
    const status = await callGatewayStatus(api.calls.gatewayMethods[0]?.handler);
    assert.equal(status.status.state, 'not_initialized');
    assert.equal(modules.pluginHost.calls.initialize.length, 0);

    await service.start({ stateDir: '/tmp/openclaw-state', config: {} as never, logger: api.logger });
    await sessionStart.handler({ sessionId: 'new-session' }, { sessionId: 'new-session' });
    assert.equal(modules.pluginHost.calls.initialize.length, 1);
    assert.deepEqual(modules.nf.calls.event.map((event) => event.name), ['openclaw.session_start']);
    await service.stop?.({ stateDir: '/tmp/openclaw-state', config: {} as never, logger: api.logger });
  });

  it('keeps the runtime running for scoped lifecycle cleanup', async () => {
    const modules = createModules();
    const api = createApi();

    registerPlugin(api, async () => modules);
    const service = api.calls.services[0];
    const lifecycle = api.calls.lifecycle[0];
    assert.ok(service);
    assert.ok(lifecycle?.cleanup);
    await service.start({ stateDir: '/tmp/openclaw-state', config: {} as never, logger: api.logger });

    const sessionStart = api.calls.hooks.find((hook) => hook.hookName === 'session_start');
    assert.ok(sessionStart);
    await sessionStart.handler(
      { sessionId: 'session-1', sessionKey: 'agent:main:session-1' },
      {
        sessionId: 'session-1',
        sessionKey: 'agent:main:session-1',
      },
    );

    await lifecycle.cleanup({ reason: 'restart', sessionKey: 'agent:main:session-1' });

    const statusAfterScopedCleanup = await callGatewayStatus(api.calls.gatewayMethods[0]?.handler);
    assert.equal(statusAfterScopedCleanup.status.state, 'ready');
    assert.equal(statusAfterScopedCleanup.counters.marksEmitted, 2);

    await sessionStart.handler({ sessionId: 'session-2' }, { sessionId: 'session-2' });

    const statusAfterNextHook = await callGatewayStatus(api.calls.gatewayMethods[0]?.handler);
    assert.equal(statusAfterNextHook.status.state, 'ready');
    assert.equal(statusAfterNextHook.counters.marksEmitted, 3);
    assert.deepEqual(
      modules.nf.calls.event.map((event) => event.name),
      ['openclaw.session_start', 'openclaw.session_end', 'openclaw.session_start'],
    );

    await service.stop?.({ stateDir: '/tmp/openclaw-state', config: {} as never, logger: api.logger });
  });

  it('restarts hook replay after unscoped runtime restart cleanup', async () => {
    const modules = createModules();
    const api = createApi();

    registerPlugin(api, async () => modules);
    const service = api.calls.services[0];
    const lifecycle = api.calls.lifecycle[0];
    assert.ok(service);
    assert.ok(lifecycle?.cleanup);
    await service.start({ stateDir: '/tmp/openclaw-state', config: {} as never, logger: api.logger });

    const gatewayStop = api.calls.hooks.find((hook) => hook.hookName === 'gateway_stop');
    assert.ok(gatewayStop);
    await gatewayStop.handler({ reason: 'restart' }, {});
    await lifecycle.cleanup({ reason: 'restart' });
    const statusAfterRestart = await callGatewayStatus(api.calls.gatewayMethods[0]?.handler);
    assert.equal(statusAfterRestart.status.state, 'not_initialized');
    assert.equal(statusAfterRestart.status.reason, 'restart');

    const sessionStart = api.calls.hooks.find((hook) => hook.hookName === 'session_start');
    assert.ok(sessionStart);
    await sessionStart.handler({ sessionId: 'session-1' }, { sessionId: 'session-1' });

    const statusAfterNextHook = await callGatewayStatus(api.calls.gatewayMethods[0]?.handler);
    assert.equal(statusAfterNextHook.status.state, 'ready');
    assert.equal(statusAfterNextHook.counters.marksEmitted, 1);
    assert.deepEqual(
      modules.nf.calls.event.map((event) => event.name),
      ['openclaw.session_start'],
    );

    await service.stop?.({ stateDir: '/tmp/openclaw-state', config: {} as never, logger: api.logger });
  });

  it('starts hook replay from the OpenClaw runtime when service start has not run', async () => {
    const modules = createModules();
    const api = createApi();

    registerPlugin(api, async () => modules);
    const sessionStart = api.calls.hooks.find((hook) => hook.hookName === 'session_start');
    assert.ok(sessionStart);

    await sessionStart.handler({ sessionId: 'session-1' }, { sessionId: 'session-1' });

    const statusAfterHook = await callGatewayStatus(api.calls.gatewayMethods[0]?.handler);
    assert.equal(statusAfterHook.status.state, 'ready');
    assert.equal(statusAfterHook.counters.marksEmitted, 1);
    assert.deepEqual(
      modules.nf.calls.event.map((event) => event.name),
      ['openclaw.session_start'],
    );

    const service = api.calls.services[0];
    assert.ok(service);
    await service.stop?.({ stateDir: '/tmp/openclaw-state', config: {} as never, logger: api.logger });
  });

  it('does not replay a queued session start on a detached backend', async () => {
    const modules = createModules();
    const api = createApi();
    registerPlugin(api, async () => modules);
    const service = api.calls.services[0]!;
    const ctx = { stateDir: '/tmp', config: {}, logger: api.logger };
    await service.start(ctx);
    const start = api.calls.hooks.find(h => h.hookName === 'session_start')!.handler;
    const pending = start({ sessionId: 'late' }, {});
    await Promise.all([pending, service.stop(ctx)]);
    assert.equal(modules.nf.calls.event.length, 0);
    const status = await callGatewayStatus(api.calls.gatewayMethods[0]?.handler);
    assert.equal(status.state, 'stopped');
    assert.equal(status.lastError, undefined);
    Object.assign(status.status, { state: 'ready' });
    assert.equal((await callGatewayStatus(api.calls.gatewayMethods[0]?.handler)).state, 'stopped');
  });

  it('removes beforeExit listener during normal stop', async () => {
    const modules = createModules();
    const api = createApi();
    const before = process.listenerCount('beforeExit');

    registerPlugin(api, async () => modules);
    const service = api.calls.services[0];
    assert.ok(service);
    await service.start({ stateDir: '/tmp/openclaw-state', config: {} as never, logger: api.logger });
    assert.equal(process.listenerCount('beforeExit'), before + 1);

    await service.stop?.({ stateDir: '/tmp/openclaw-state', config: {} as never, logger: api.logger });
    assert.equal(process.listenerCount('beforeExit'), before);
    assert.equal(modules.pluginHost.calls.close, 1);
  });

  for (const requireToolChecks of [false, true]) {
    it(`drains with live counters and requireToolChecks=${requireToolChecks}`, async () => {
      const modules = createModules();
      const api = createApi({ pluginConfig: { requireToolChecks } });
      registerPlugin(api, async () => modules);
      const ctx = { stateDir: '/tmp', config: {}, logger: api.logger };
      const service = api.calls.services[0]!;
      await service.start(ctx);
      await api.calls.hooks.find(h => h.hookName === 'session_start')!.handler({ sessionId: 's' }, {});
      let release!: () => void;
      const pending = new Promise<void>((resolve) => { release = resolve; });
      let draining!: () => void;
      const started = new Promise<void>((resolve) => { draining = resolve; });
      modules.nf.flushSubscribers = async () => { draining(); await pending; };
      const stopping = service.stop(ctx);
      await started;
      try {
        const status = await callGatewayStatus(api.calls.gatewayMethods[0]?.handler);
        assert.equal(status.state, 'stopping');
        assert.equal(status.counters.marksEmitted, 2);
        const check = api.calls.hooks.find(h => h.hookName === 'before_tool_call')!.handler;
        assert.deepEqual(await check({ toolName: 'read', params: {} }, {}), {
          block: true, blockReason: 'NeMo Relay guardrails unavailable',
        });
        assert.equal(status.toolChecks.ready, false);
      } finally {
        release();
        await stopping;
      }
    });
  }

  it('keeps lazy hooks stopped when service stop joins restart cleanup', async () => {
    const modules = createModules();
    const api = createApi();
    registerPlugin(api, async () => modules);
    const service = api.calls.services[0]!;
    const ctx = { stateDir: '/tmp', config: {}, logger: api.logger };
    await service.start(ctx);
    await Promise.all([api.calls.lifecycle[0]!.cleanup!({ reason: 'restart' }), service.stop(ctx)]);
    await api.calls.hooks.find(h => h.hookName === 'session_start')!.handler({ sessionId: 'late' }, {});
    assert.equal(modules.pluginHost.calls.initialize.length, 1);
    assert.equal((await callGatewayStatus(api.calls.gatewayMethods[0]?.handler)).state, 'stopped');
    await service.start(ctx);
    assert.equal(modules.pluginHost.calls.initialize.length, 2);
    await service.stop(ctx);
  });

  it('cancels only starts that precede the last explicit stop during drain', async () => {
    const modules = createModules({
      resolvedConfig: { components: [{ kind: 'observability', config: { atof: { enabled: true } } }] },
    });
    const api = createApi();
    registerPlugin(api, async () => modules);
    const service = api.calls.services[0]!;
    const ctx = { stateDir: '/tmp', config: {}, logger: api.logger };
    await service.start(ctx);
    await api.calls.hooks.find(h => h.hookName === 'session_start')!.handler({ sessionId: 's' }, {});
    let release!: () => void;
    const flush = modules.nf.flushSubscribers;
    modules.nf.flushSubscribers = () => new Promise<void>(resolve => { release = resolve; });
    const requests = [service.stop(ctx), service.start(ctx), service.stop(ctx)];
    if (flush) modules.nf.flushSubscribers = flush;
    else delete modules.nf.flushSubscribers;
    release();
    await Promise.all(requests);
    const stopped = await callGatewayStatus(api.calls.gatewayMethods[0]?.handler);
    assert.equal(stopped.state, 'stopped');
    assert.equal(stopped.outputs.atof, 'enabled');
    assert.equal(modules.pluginHost.calls.initialize.length, 1);
    await service.start(ctx);
    assert.equal(modules.pluginHost.calls.initialize.length, 2);
    await service.stop(ctx);
  });

  it('joins overlapping shutdowns during startup and restarts only after teardown', async () => {
    const modules = createModules();
    const api = createApi();
    registerPlugin(api, async () => modules);
    const service = api.calls.services[0]!;
    const ctx = { stateDir: '/tmp/openclaw-state', config: {}, logger: api.logger };
    await Promise.all([service.start(ctx), service.stop(ctx), service.stop(ctx), service.start(ctx)]);
    assert.equal(modules.pluginHost.calls.close, 1);
    assert.equal(modules.pluginHost.calls.initialize.length, 2);
    assert.equal((await callGatewayStatus(api.calls.gatewayMethods[0]?.handler)).state, 'ready');
    await service.stop(ctx);
    assert.equal(modules.pluginHost.calls.close, 2);
  });

  it('retries a transient root close on lifecycle restart before the next lazy hook', async () => {
    const modules = createModules();
    const api = createApi();
    registerPlugin(api, async () => modules);
    const ctx = { stateDir: '/tmp', config: {}, logger: api.logger };
    const service = api.calls.services[0]!;
    await service.start(ctx);
    const start = api.calls.hooks.find(h => h.hookName === 'session_start')!.handler;
    await start({ sessionId: 'first' }, {});
    let attempts = 0;
    modules.nf.popScope = () => {
      if (++attempts === 1) throw new Error('transient failure');
    };
    await api.calls.lifecycle[0]!.cleanup!({ reason: 'restart' });
    assert.equal(attempts, 2);
    assert.equal(modules.nf.calls.event.filter(e => e.name === 'openclaw.session_end').length, 1);
    await start({ sessionId: 'next' }, {});
    assert.equal((await callGatewayStatus(api.calls.gatewayMethods[0]?.handler)).state, 'ready');
    await service.stop(ctx);
  });

  it('resumes a failed lifecycle restart on demand and never permits unchecked tools during recovery', async () => {
    const modules = createModules();
    const api = createApi();
    registerPlugin(api, async () => modules);
    const ctx = { stateDir: '/tmp', config: {}, logger: api.logger };
    const service = api.calls.services[0]!;
    await service.start(ctx);
    const start = api.calls.hooks.find(h => h.hookName === 'session_start')!.handler;
    await start({ sessionId: 'first' }, {});
    const pop = modules.nf.popScope;
    modules.nf.popScope = () => { throw new Error('pop failed'); };
    await api.calls.lifecycle[0]!.cleanup!({ reason: 'restart' });
    await assert.rejects(async () => service.start(ctx), /teardown is incomplete/);
    const check = api.calls.hooks.find(h => h.hookName === 'before_tool_call')!.handler;
    assert.deepEqual(await check({ toolName: 'read', params: {} }, {}), {
      block: true, blockReason: 'NeMo Relay guardrails unavailable',
    });
    assert.equal(modules.pluginHost.calls.close, 0);
    modules.nf.popScope = pop;
    await start({ sessionId: 'second' }, {});
    assert.equal((await callGatewayStatus(api.calls.gatewayMethods[0]?.handler)).state, 'ready');
    assert.equal(modules.pluginHost.calls.close, 1);
    assert.equal(modules.nf.calls.event.filter(e => e.name === 'openclaw.session_end').length, 1);
    await service.stop(ctx);
  });

  it('blocks optional checks throughout an explicit failed-cleanup retry', async () => {
    const modules = createModules();
    const api = createApi();
    registerPlugin(api, async () => modules);
    const ctx = { stateDir: '/tmp', config: {}, logger: api.logger };
    const service = api.calls.services[0]!;
    await service.start(ctx);
    await api.calls.hooks.find(h => h.hookName === 'session_start')!.handler({ sessionId: 'first' }, {});
    const pop = modules.nf.popScope;
    modules.nf.popScope = () => { throw new Error('pop failed'); };
    await service.stop(ctx);
    modules.nf.popScope = pop;
    let release!: () => void;
    const pending = new Promise<void>(resolve => { release = resolve; });
    modules.nf.flushSubscribers = () => pending;
    const retry = service.start(ctx);
    try {
      const check = api.calls.hooks.find(h => h.hookName === 'before_tool_call')!.handler;
      assert.deepEqual(await check({ toolName: 'read', params: {} }, {}), {
        block: true, blockReason: 'NeMo Relay guardrails unavailable',
      });
    } finally {
      release();
      await retry;
      await service.stop(ctx);
    }
  });

  it('preserves a failed session close and retries without duplicating the end mark', async () => {
    const modules = createModules();
    const api = createApi();
    registerPlugin(api, async () => modules);
    const ctx = { stateDir: '/tmp', config: {}, logger: api.logger };
    const service = api.calls.services[0]!;
    await service.start(ctx);
    const start = api.calls.hooks.find(h => h.hookName === 'session_start')!.handler;
    await start({ sessionId: 'session' }, {});
    let attempts = 0;
    modules.nf.popScope = () => {
      if (++attempts === 1) throw new Error('private failure');
    };
    await service.stop(ctx);
    const status = () => callGatewayStatus(api.calls.gatewayMethods[0]?.handler);
    const failed = await status();
    assert.equal(failed.state, 'degraded');
    assert.equal(failed.toolChecks.ready, false);
    assert.equal(modules.pluginHost.calls.close, 0);
    assert.doesNotMatch(JSON.stringify([failed, api.messages]), /private failure/);
    await service.start(ctx);
    assert.equal((await status()).state, 'ready');
    assert.equal(attempts, 2);
    assert.equal(modules.pluginHost.calls.close, 1);
    assert.equal(modules.nf.calls.event.filter(e => e.name === 'openclaw.session_end').length, 1);
    await service.stop(ctx);
  });

  it('preserves failed plugin host teardown state so shutdown can retry', async () => {
    const modules = createModules({ closeFailures: [new Error('close failed')] });
    const api = createApi();

    registerPlugin(api, async () => modules);
    const service = api.calls.services[0];
    assert.ok(service);
    await service.start({ stateDir: '/tmp/openclaw-state', config: {} as never, logger: api.logger });

    await assert.doesNotReject(async () => {
      await service.stop?.({ stateDir: '/tmp/openclaw-state', config: {} as never, logger: api.logger });
    });
    const status = await callGatewayStatus(api.calls.gatewayMethods[0]?.handler);
    assert.equal(status.status.state, 'degraded');
    assert.equal(status.initializedPluginHost, true);
    assert.equal(modules.pluginHost.calls.close, 1);
    assert.ok(
      api.messages.warn.some((message) => message.includes('failed to close NeMo Relay plugin host')),
    );

    await service.stop?.({ stateDir: '/tmp/openclaw-state', config: {} as never, logger: api.logger });
    const retriedStatus = await callGatewayStatus(api.calls.gatewayMethods[0]?.handler);
    assert.equal(retriedStatus.status.state, 'stopped');
    assert.equal(retriedStatus.initializedPluginHost, false);
    assert.equal(modules.pluginHost.calls.close, 2);
  });

  it('does not statically import nemo-relay-node or OpenClaw private src paths', () => {
    const files = readBuiltJavaScriptFiles(new URL('../../', import.meta.url));

    assert.doesNotMatch(files, /from ["']nemo-relay-node/);
    assert.doesNotMatch(files, /from ["']nemo-relay-node\/plugin/);
    assert.doesNotMatch(files, /openclaw\/src\//);
  });
});

function readBuiltJavaScriptFiles(directory: URL): string {
  const chunks: string[] = [];
  for (const entry of readdirSync(directory, { withFileTypes: true })) {
    const child = new URL(`${entry.name}${entry.isDirectory() ? '/' : ''}`, directory);
    if (entry.isDirectory()) {
      chunks.push(readBuiltJavaScriptFiles(child));
    } else if (entry.isFile() && entry.name.endsWith('.js')) {
      chunks.push(readFileSync(child, 'utf8'));
    }
  }
  return chunks.join('\n');
}

type HookHandler = (event: unknown, ctx: unknown) => void | Promise<void>;
type TestApi = {
  id: string;
  version?: string;
  registrationMode: OpenClawPluginApi['registrationMode'];
  pluginConfig?: Record<string, unknown>;
  logger: PluginLogger;
  runtime: OpenClawPluginApi['runtime'];
  resolvePath: OpenClawPluginApi['resolvePath'];
  registerService: (service: Parameters<OpenClawPluginApi['registerService']>[0]) => void;
  registerRuntimeLifecycle: (lifecycle: Parameters<OpenClawPluginApi['registerRuntimeLifecycle']>[0]) => void;
  on: OpenClawPluginApi['on'];
  registerGatewayMethod: (method: string, handler: TestGatewayMethodHandler, opts?: { scope?: string }) => void;
  calls: {
    services: Parameters<OpenClawPluginApi['registerService']>[0][];
    lifecycle: Parameters<OpenClawPluginApi['registerRuntimeLifecycle']>[0][];
    gatewayMethods: Array<{
      method: string;
      handler: TestGatewayMethodHandler;
    }>;
    hooks: Array<{ hookName: string; handler: HookHandler }>;
  };
  messages: {
    info: string[];
    warn: string[];
  };
};

function createApi(
  params: {
    registrationMode?: OpenClawPluginApi['registrationMode'];
    pluginConfig?: Record<string, unknown>;
  } = {},
): TestApi {
  const messages: TestApi['messages'] = { info: [], warn: [] };
  const calls: TestApi['calls'] = {
    services: [],
    lifecycle: [],
    gatewayMethods: [],
    hooks: [],
  };
  const logger: PluginLogger = {
    info: (message) => messages.info.push(message),
    warn: (message) => messages.warn.push(message),
    error: () => {},
  };

  const api: TestApi = {
    id: 'nemo-relay',
    version: '1.2.3',
    registrationMode: params.registrationMode ?? 'full',
    logger,
    runtime: {
      state: {
        resolveStateDir: () => '/tmp/openclaw-state',
      },
    },
    resolvePath: (input) => input,
    registerService: (service) => calls.services.push(service),
    registerRuntimeLifecycle: (lifecycle) => calls.lifecycle.push(lifecycle),
    on: (hookName, handler) => calls.hooks.push({ hookName, handler: handler as HookHandler }),
    registerGatewayMethod: (method, handler) => calls.gatewayMethods.push({ method, handler }),
    calls,
    messages,
  };

  if (params.pluginConfig !== undefined) {
    api.pluginConfig = params.pluginConfig;
  }

  return api;
}

function registerPlugin(api: TestApi, moduleLoader?: NemoRelayModuleLoader): void {
  registerNemoRelayPlugin(api, moduleLoader);
}

type TestPluginHost = NemoRelayModules['pluginHost'] & {
  calls: {
    validate: unknown[];
    initialize: unknown[];
    close: number;
  };
};

type TestNemoRelayRuntime = NemoRelayModules['nf'] & {
  calls: {
    event: Array<{ name: string; handle: unknown; data: unknown }>;
    toolConditionalExecution: Array<{ name: string; args: unknown }>;
  };
};

type TestModules = NemoRelayModules & {
  nf: TestNemoRelayRuntime;
  pluginHost: TestPluginHost;
};

function createModules(
  params: {
    validateDiagnostics?: Array<{ level: 'warning' | 'error'; code: string; message: string }>;
    validateThrows?: Error;
    resolvedConfig?: { components: { kind: string; config: JsonValue }[] };
    initializeDiagnostics?: Array<{ level: 'warning' | 'error'; code: string; message: string }>;
    closeThrows?: Error;
    closeFailures?: Error[];
  } = {},
): TestModules {
  const nf = createNemoRelayRuntime();
  const calls: TestPluginHost['calls'] = { validate: [], initialize: [], close: 0 };
  const closeFailures = [...(params.closeFailures ?? (params.closeThrows ? [params.closeThrows] : []))];
  const adaptive: TestModules['adaptive'] = {
    ADAPTIVE_PLUGIN_KIND: 'adaptive',
    ComponentSpec: (
      config: Parameters<NemoRelayModules['adaptive']['ComponentSpec']>[0],
      options?: Parameters<NemoRelayModules['adaptive']['ComponentSpec']>[1],
    ) => ({
      kind: adaptive.ADAPTIVE_PLUGIN_KIND,
      enabled: options?.enabled ?? true,
      config,
    }),
  };
  return {
    nf,
    adaptive,
    pluginHost: {
      calls,
      defaultConfig: () => ({ version: 1, components: [] }),
      validate: (config) => {
        calls.validate.push(config);
        if (params.validateThrows) {
          throw params.validateThrows;
        }
        return {
          config: { diagnostics: params.validateDiagnostics ?? [] },
          dynamic_plugins: [],
          config_paths: [],
          resolved_config: {},
        };
      },
      initialize: async (config) => {
        calls.initialize.push(config);
        const activation = {
          report: {
            config: { diagnostics: params.initializeDiagnostics ?? [] },
            dynamic_plugins: [],
            config_paths: [],
            resolved_config: params.resolvedConfig ?? {},
          },
          isActive: true,
          close: async () => {
            calls.close += 1;
            const failure = closeFailures.shift();
            if (failure) {
              throw failure;
            }
          },
          [Symbol.asyncDispose]: async () => {
            await activation.close();
          },
        };
        return activation;
      },
    },
  };
}

function createNemoRelayRuntime(): TestNemoRelayRuntime {
  const calls: TestNemoRelayRuntime['calls'] = {
    event: [],
    toolConditionalExecution: [],
  };

  return {
    ScopeType: { Agent: 0 } as NemoRelayRuntimeModule['ScopeType'],
    calls,
    createScopeStack: () => ({ type: 'stack' }) as unknown as ReturnType<NemoRelayRuntimeModule['createScopeStack']>,
    currentScopeStack: () =>
      ({ type: 'previous-stack' }) as unknown as ReturnType<NemoRelayRuntimeModule['currentScopeStack']>,
    withScopeStack: (_stack, run) => run(),
    setThreadScopeStack: () => {},
    pushScope: () => ({ type: 'scope' }) as unknown as ReturnType<NemoRelayRuntimeModule['pushScope']>,
    popScope: () => {},
    event: (name, handle, data) => calls.event.push({ name, handle, data }),
    llmCall: () => ({}) as unknown as ReturnType<NemoRelayRuntimeModule['llmCall']>,
    llmCallEnd: () => {},
    toolCall: () => ({}) as unknown as ReturnType<NemoRelayRuntimeModule['toolCall']>,
    toolCallEnd: () => {},
    llmConditionalExecution: async () => {},
    toolConditionalExecution: async (name, args) => {
      calls.toolConditionalExecution.push({ name, args });
    },
  };
}
