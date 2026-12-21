// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Opt-in live smoke test for exercising the real OpenClaw plugin runtime.
 */
import assert from 'node:assert/strict';
import * as fs from 'node:fs/promises';
import * as os from 'node:os';
import * as path from 'node:path';
import { it } from 'node:test';

import { registerNemoRelayPlugin } from '../src/runtime-state.js';
import { defaultNemoRelayModuleLoader, type NemoRelayModuleLoader, type NemoRelayModules } from '../src/modules.js';
import type { OpenClawPluginApi, PluginLogger } from '../src/openclaw-api.js';
import { callGatewayStatus, type TestGatewayMethodHandler } from './gateway-status.js';

const liveSmokeEnabled = process.env.NEMO_RELAY_OPENCLAW_LIVE_SMOKE === '1';

async function waitForExportFile(outputDir: string, prefix: string, timeoutMs = 2_000): Promise<string | undefined> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const files = await fs.readdir(outputDir);
    const exportedPath = files.find((file) => file.startsWith(prefix) && file.endsWith('.json'));
    if (exportedPath) return exportedPath;
    await new Promise((resolve) => setTimeout(resolve, 10));
  }
  return undefined;
}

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
                version: 4,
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

      const atifFile = await waitForExportFile(outputDir, 'openclaw-e2e-');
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

it(
  'preserves live ATIF and overwrite-mode ATOF exports after shutdown and late hooks',
  { skip: !liveSmokeEnabled },
  async () => {
    const outputDir = await fs.mkdtemp(path.join(os.tmpdir(), 'nemo-relay-openclaw-live-'));
    const modules = await loadRealNemoRelayModules();
    const api = createApi({
      pluginConfig: {
        plugins: {
          version: 1,
          components: [
            {
              kind: 'observability',
              enabled: true,
              config: {
                version: 4,
                atof: {
                  enabled: true,
                  sinks: [
                    {
                      type: 'file',
                      output_directory: outputDir,
                      filename: 'events.jsonl',
                      mode: 'overwrite',
                    },
                  ],
                },
                atif: {
                  enabled: true,
                  agent_name: 'openclaw',
                  output_directory: outputDir,
                  filename_template: 'live-{session_id}.json',
                },
              },
            },
            {
              kind: 'adaptive',
              enabled: true,
              config: {
                version: 1,
                agent_id: 'openclaw-live',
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
        },
      },
    });
    const previousXdgConfigHome = process.env.XDG_CONFIG_HOME;
    process.env.XDG_CONFIG_HOME = outputDir;
    let serviceStarted = false;

    try {
      registerPlugin(api, async () => modules);

      const service = api.calls.services[0];
      assert.ok(service, 'expected OpenClaw service registration');
      await service.start({
        stateDir: outputDir,
        config: {} as never,
        logger: api.logger,
      });
      serviceStarted = true;

      const sessionStart = api.calls.hooks.find((hook) => hook.hookName === 'session_start');
      const llmInput = api.calls.hooks.find((hook) => hook.hookName === 'llm_input');
      const llmOutput = api.calls.hooks.find((hook) => hook.hookName === 'llm_output');
      const afterToolCall = api.calls.hooks.find((hook) => hook.hookName === 'after_tool_call');
      const sessionEnd = api.calls.hooks.find((hook) => hook.hookName === 'session_end');
      assert.ok(sessionStart, 'expected session_start hook registration');
      assert.ok(llmInput, 'expected llm_input hook registration');
      assert.ok(llmOutput, 'expected llm_output hook registration');
      assert.ok(afterToolCall, 'expected after_tool_call hook registration');
      assert.ok(sessionEnd, 'expected session_end hook registration');

      await sessionStart.handler({ sessionId: '../live-session:1' }, { sessionId: '../live-session:1' });
      await llmInput.handler(
        {
          runId: 'live-run-1',
          sessionId: '../live-session:1',
          provider: 'openai',
          model: 'gpt-live',
          systemPrompt: 'be concise',
          prompt: 'hello',
          historyMessages: [],
          imagesCount: 0,
        },
        { runId: 'live-run-1', sessionId: '../live-session:1', agentId: 'agent-live' },
      );
      // Gateway shutdown starts before OpenClaw delivers its final completion hooks.
      const gatewayStop = api.calls.hooks.find((hook) => hook.hookName === 'gateway_stop');
      assert.ok(gatewayStop);
      await gatewayStop.handler({ reason: 'shutdown' }, {});
      const drainingStatus = await callGatewayStatus(api.calls.gatewayMethods[0]?.handler);
      assert.equal(drainingStatus.status.state, 'ready');

      await llmOutput.handler(
        {
          runId: 'live-run-1',
          sessionId: '../live-session:1',
          provider: 'openai',
          model: 'gpt-live',
          assistantTexts: ['hi'],
          usage: { input: 1, output: 1 },
        },
        { runId: 'live-run-1', sessionId: '../live-session:1', agentId: 'agent-live' },
      );
      await afterToolCall.handler(
        {
          toolName: 'read_file',
          params: { path: 'README.md' },
          runId: 'live-run-1',
          toolCallId: 'tool-live-1',
          result: { text: 'ok' },
          durationMs: 2,
        },
        {
          runId: 'live-run-1',
          sessionId: '../live-session:1',
          toolName: 'read_file',
          toolCallId: 'tool-live-1',
        },
      );
      await sessionEnd.handler(
        { sessionId: '../live-session:1', messageCount: 1, reason: 'shutdown' },
        { sessionId: '../live-session:1' },
      );
      const completedStatus = await callGatewayStatus(api.calls.gatewayMethods[0]?.handler);
      assert.equal(completedStatus.status.state, 'ready');
      assert.equal(completedStatus.counters.llmSpansReplayed, 1);
      assert.equal(completedStatus.counters.toolSpansReplayed, 1);

      // Service stop also drains sessions that never received a final session_end.
      await sessionStart.handler({ sessionId: 'undrained-session' }, { sessionId: 'undrained-session' });
      await service.stop?.({ stateDir: outputDir, config: {} as never, logger: api.logger });
      const stoppedStatus = await callGatewayStatus(api.calls.gatewayMethods[0]?.handler);
      assert.equal(stoppedStatus.status.state, 'stopped');
      const eventFile = path.join(outputDir, 'events.jsonl');
      const eventsBeforeLateHooks = await fs.readFile(eventFile, 'utf8');
      const records = eventsBeforeLateHooks.trim().split('\n').map((line) => JSON.parse(line));
      for (const category of ['agent', 'tool', 'llm']) {
        const starts = records.filter((record) =>
          record.kind === 'scope' && record.category === category && record.scope_category === 'start',
        );
        const ends = records.filter((record) =>
          record.kind === 'scope' && record.category === category && record.scope_category === 'end',
        );
        assert.equal(starts.length, category === 'agent' ? 2 : 1, `expected paired ${category} scopes`);
        assert.deepEqual(ends.map((record) => record.uuid), starts.map((record) => record.uuid));
      }

      await sessionEnd.handler(
        { sessionId: '../live-session:1', messageCount: 1, reason: 'idle' },
        { sessionId: '../live-session:1' },
      );

      await sessionStart.handler({ sessionId: 'late-session' }, { sessionId: 'late-session' });
      await llmOutput.handler(
        { runId: 'late-run', sessionId: 'late-session', assistantTexts: ['late'] },
        { runId: 'late-run', sessionId: 'late-session' },
      );
      await afterToolCall.handler(
        { toolName: 'late_tool', params: {}, result: 'late', durationMs: 1 },
        { sessionId: 'late-session', toolName: 'late_tool' },
      );
      assert.equal(await fs.readFile(eventFile, 'utf8'), eventsBeforeLateHooks);

      const exportedPath = await waitForExportFile(outputDir, 'live-');
      assert.ok(exportedPath, 'expected generic observability ATIF export');
      const exported = JSON.parse(await fs.readFile(path.join(outputDir, exportedPath), 'utf8')) as unknown;
      assert.equal(typeof exported, 'object');

      const status = await callGatewayStatus(api.calls.gatewayMethods[0]?.handler);
      assert.equal(status.status.state, 'stopped');
      assert.deepEqual(status.counters, stoppedStatus.counters);
      assert.equal(status.outputs.atif, 'enabled');
      assert.equal(status.counters.llmSpansReplayed, 1);
      assert.equal(status.counters.toolSpansReplayed, 1);

      // An explicit service start still creates a fresh runtime after shutdown.
      await service.start({ stateDir: outputDir, config: {} as never, logger: api.logger });
      await sessionStart.handler({ sessionId: 'restarted-session' }, { sessionId: 'restarted-session' });
      const restartedStatus = await callGatewayStatus(api.calls.gatewayMethods[0]?.handler);
      assert.equal(restartedStatus.status.state, 'ready');
      assert.equal(restartedStatus.counters.marksEmitted, 1);
    } finally {
      if (serviceStarted) {
        await api.calls.services[0]?.stop?.({
          stateDir: outputDir,
          config: {} as never,
          logger: api.logger,
        });
      }
      if (previousXdgConfigHome === undefined) {
        delete process.env.XDG_CONFIG_HOME;
      } else {
        process.env.XDG_CONFIG_HOME = previousXdgConfigHome;
      }
      await fs.rm(outputDir, { recursive: true, force: true });
    }
  },
);

it(
  'joins session_end and service stop while native subscriber delivery is pending',
  { skip: !liveSmokeEnabled },
  async () => {
    const outputDir = await fs.mkdtemp(path.join(os.tmpdir(), 'nemo-relay-openclaw-overlap-'));
    const real = await loadRealNemoRelayModules();
    let enterFlush!: () => void;
    let releaseFlush!: () => void;
    const entered = new Promise<void>((resolve) => {
      enterFlush = resolve;
    });
    const released = new Promise<void>((resolve) => {
      releaseFlush = resolve;
    });
    let flushCount = 0;
    const modules: NemoRelayModules = {
      ...real,
      nf: {
        ...real.nf,
        flushSubscribers: async () => {
          if (++flushCount === 1) {
            enterFlush();
            await released;
          }
          await real.nf.flushSubscribers?.();
        },
      },
    };
    const api = createApi({
      pluginConfig: {
        plugins: {
          version: 1,
          components: [
            {
              kind: 'observability',
              enabled: true,
              config: {
                version: 4,
                atof: {
                  enabled: true,
                  sinks: [
                    {
                      type: 'file',
                      output_directory: outputDir,
                      filename: 'events.jsonl',
                      mode: 'overwrite',
                    },
                  ],
                },
                atif: {
                  enabled: true,
                  agent_name: 'openclaw',
                  output_directory: outputDir,
                  filename_template: 'overlap-{session_id}.json',
                },
              },
            },
          ],
        },
      },
    });
    registerPlugin(api, async () => modules);
    const service = api.calls.services[0];
    assert.ok(service);
    const ctx = { stateDir: outputDir, config: {} as never, logger: api.logger };
    let ending: Promise<void> | undefined;
    let repeatedEnd: Promise<void> | undefined;
    let stopping: Promise<void> | undefined;
    try {
      await service.start(ctx);
      const sessionStart = api.calls.hooks.find((hook) => hook.hookName === 'session_start');
      const sessionEnd = api.calls.hooks.find((hook) => hook.hookName === 'session_end');
      const gatewayStop = api.calls.hooks.find((hook) => hook.hookName === 'gateway_stop');
      assert.ok(sessionStart);
      assert.ok(sessionEnd);
      assert.ok(gatewayStop);
      await sessionStart.handler({ sessionId: 'single-session' }, { sessionId: 'single-session' });
      await gatewayStop.handler({ reason: 'shutdown' }, {});
      const endEvent = { sessionId: 'single-session', messageCount: 1, reason: 'shutdown' };
      const endContext = { sessionId: 'single-session' };
      ending = Promise.resolve(sessionEnd.handler(endEvent, endContext));
      await entered;
      repeatedEnd = Promise.resolve(sessionEnd.handler(endEvent, endContext));
      let stopCompleted = false;
      stopping = Promise.resolve(service.stop?.(ctx)).then(() => {
        stopCompleted = true;
      });
      await new Promise<void>((resolve) => setImmediate(resolve));
      assert.equal(stopCompleted, false, 'service stop must wait for the pending session close');
      const pendingStatus = await callGatewayStatus(api.calls.gatewayMethods[0]?.handler);
      assert.equal(pendingStatus.status.state, 'stopping');
      assert.equal(pendingStatus.initializedPluginHost, true);

      releaseFlush();
      await Promise.all([ending, repeatedEnd, stopping]);
      assert.equal(flushCount, 1, 'overlapping closes must share subscriber delivery');
      const records = (await fs.readFile(path.join(outputDir, 'events.jsonl'), 'utf8'))
        .trim()
        .split('\n')
        .map((line) => JSON.parse(line));
      const starts = records.filter(
        (record) =>
          record.kind === 'scope' && record.category === 'agent' && record.scope_category === 'start',
      );
      const ends = records.filter(
        (record) => record.kind === 'scope' && record.category === 'agent' && record.scope_category === 'end',
      );
      assert.equal(starts.length, 1);
      assert.equal(ends.length, 1);
      assert.equal(ends[0].uuid, starts[0].uuid);
      assert.equal((await fs.readdir(outputDir)).filter((name) => name.endsWith('.json')).length, 1);
      const status = await callGatewayStatus(api.calls.gatewayMethods[0]?.handler);
      assert.equal(status.status.state, 'stopped');
      assert.equal(status.counters.marksEmitted, 2);
    } finally {
      releaseFlush();
      await Promise.all([ending, repeatedEnd, stopping]);
      await service.stop?.(ctx);
      await fs.rm(outputDir, { recursive: true, force: true });
    }
  },
);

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
};

function createApi(params: { pluginConfig: Record<string, unknown> }): TestApi {
  const calls: TestApi['calls'] = {
    services: [],
    lifecycle: [],
    gatewayMethods: [],
    hooks: [],
  };
  const logger: PluginLogger = {
    info: () => {},
    warn: () => {},
    error: () => {},
  };

  return {
    id: 'nemo-relay',
    version: 'live-smoke',
    registrationMode: 'full',
    pluginConfig: params.pluginConfig,
    logger,
    runtime: { state: { resolveStateDir: () => os.tmpdir() } },
    resolvePath: (input) => input,
    registerService: (service) => calls.services.push(service),
    registerRuntimeLifecycle: (lifecycle) => calls.lifecycle.push(lifecycle),
    on: (hookName, handler) => calls.hooks.push({ hookName, handler: handler as HookHandler }),
    registerGatewayMethod: (method, handler) => calls.gatewayMethods.push({ method, handler }),
    calls,
  };
}

function registerPlugin(api: TestApi, moduleLoader: NemoRelayModuleLoader): void {
  registerNemoRelayPlugin(api, moduleLoader);
}

async function loadRealNemoRelayModules(): Promise<NemoRelayModules> {
  try {
    return await defaultNemoRelayModuleLoader();
  } catch (error) {
    if (isMissingLocalNemoRelayNode(error)) {
      throw new Error(
        'Live smoke requires the nemo-relay-node native package for this platform. Install workspace dependencies, or build local bindings when testing an unpublished version, then rerun `npm run test:live --workspace=nemo-relay-openclaw`.',
      );
    }
    throw error;
  }
}

function isMissingLocalNemoRelayNode(error: unknown): boolean {
  return (
    error instanceof Error &&
    'code' in error &&
    error.code === 'ERR_MODULE_NOT_FOUND' &&
    error.message.includes('nemo-relay-node')
  );
}

it('redacts a two-turn trajectory across message writes and llm_output', { skip: !liveSmokeEnabled }, async () => {
  const outputDir = await fs.mkdtemp(path.join(os.tmpdir(), 'relay-openclaw-redaction-'));
  const api = createApi({
    pluginConfig: {
      capture: { stripToolArgs: false, stripToolResults: false },
      plugins: {
        version: 1,
        components: [
          {
            kind: 'observability',
            enabled: true,
            config: {
              version: 4,
              atof: { enabled: true, sinks: [{ type: 'file', output_directory: outputDir, filename: 'events.jsonl' }] },
              atif: {
                enabled: true, agent_name: 'openclaw', output_directory: outputDir,
                filename_template: 'trajectory-{session_id}.json',
              },
            },
          },
          {
            kind: 'pii_redaction',
            enabled: true,
            config: {
              version: 1,
              codec: 'openai_chat',
              profiles: [{
                enabled: true, mode: 'builtin', priority: 90,
                builtin: {
                  action: 'redact', detector: 'email', replacement: '[REDACTED]',
                  target_paths: ['/content', '/path'],
                  target_path_globs: [
                    '/messages/*/content', '/choices/*/message/content',
                    '/messages/*/tool_calls/*/function/arguments',
                    '/choices/*/message/tool_calls/*/function/arguments',
                  ],
                },
              }],
            },
          },
        ],
      },
    },
  });
  registerPlugin(api, defaultNemoRelayModuleLoader);
  const service = api.calls.services[0]!;
  const serviceContext = { stateDir: outputDir, config: {} as never, logger: api.logger };
  const sessionId = 'redaction';
  const model = { provider: 'openai', model: 'test', sessionId };
  const ctx = { sessionId, sessionKey: sessionId, runId: 'first' };
  async function send(name: string, event: Record<string, unknown>) {
    const hook = api.calls.hooks.find((hook) => hook.hookName === name);
    assert.ok(hook, name);
    await hook.handler({ ...model, runId: ctx.runId, ...event }, ctx);
  }
  try {
    await service.start(serviceContext);
    await send('session_start', {});
    const params = { path: 'argument@example.org' };
    const call = { type: 'toolCall', name: 'read', id: 'call-1', arguments: params };
    const assistant = { ...model, role: 'assistant', content: [call] };
    const result = { role: 'toolResult', toolCallId: call.id, content: 'file contents' };
    const reply = { ...model, role: 'assistant', content: 'Found prose@example.org' };
    const history = [{ role: 'user', content: 'Read it' }, assistant, result, reply];
    await send('llm_input', { prompt: 'Read it', historyMessages: [], imagesCount: 0 });
    await send('model_call_ended', { callId: 'model-1', durationMs: 0, outcome: 'completed' });
    await send('before_message_write', { message: assistant });
    await send('after_tool_call', { toolName: 'read', toolCallId: call.id, params, result: result.content });
    await send('before_message_write', { message: result });
    await send('model_call_ended', { callId: 'model-2', durationMs: 0, outcome: 'completed' });
    await send('before_message_write', { message: reply });
    await send('agent_end', { messages: history, success: true });
    ctx.runId = 'second';
    await send('llm_input', { prompt: 'Again?', historyMessages: history, imagesCount: 0 });
    await send('llm_output', { assistantTexts: ['Done prose@example.org'] });
    await send('session_end', { reason: 'idle', messageCount: 6 });
    const raw = await fs.readFile(path.join(outputDir, 'events.jsonl'), 'utf8');
    const file = await waitForExportFile(outputDir, 'trajectory-');
    assert.ok(file);
    const atif = await fs.readFile(path.join(outputDir, file), 'utf8');
    for (const data of [raw, atif]) {
      assert.doesNotMatch(data, /(?:argument|prose)@example\.org/);
    }
    const ends = raw.trim().split('\n').map((line) => JSON.parse(line))
      .filter((event) => event.category === 'llm' && event.scope_category === 'end');
    assert.equal(ends.length, 3);
    assert.deepEqual(ends.map((event) => event.metadata.source), [
      'openclaw.before_message_write', 'openclaw.before_message_write', 'openclaw.llm_output',
    ]);
    assert.equal(ends[0].metadata.callId, 'model-1');
    assert.equal(ends[0].metadata.durationMs, 0);
    assert.equal(ends[0].metadata.outcome, 'completed');
    const messages = ends.map((event) => event.data.choices[0].message);
    assert.deepEqual(messages.map((message) => message.content), [null, 'Found [REDACTED]', 'Done [REDACTED]']);
    assert.deepEqual(JSON.parse(messages[0].tool_calls[0].function.arguments), { path: '[REDACTED]' });
    const steps = JSON.parse(atif).steps as Array<{
      source: string; message: string; tool_calls?: Array<{ function_name: string; tool_call_id: string }>;
      observation?: { results: Array<{ source_call_id: string; content: unknown }> };
    }>;
    assert.deepEqual(steps.filter((s) => s.source === 'user').map((s) => s.message), ['Read it', 'Again?']);
    const agents = steps.filter((s) => s.source === 'agent');
    assert.equal(agents.length, 3);
    assert.deepEqual(agents.slice(1).map((s) => s.message), ['Found [REDACTED]', 'Done [REDACTED]']);
    const calls = agents.flatMap((s) => s.tool_calls ?? []);
    assert.deepEqual(calls.map((c) => [c.function_name, c.tool_call_id]), [['read', 'call-1']]);
    const observation = agents[0]?.observation?.results[0];
    assert.equal(observation?.source_call_id, 'call-1');
    assert.match(JSON.stringify(observation.content), /file contents/);
  } finally {
    await service.stop?.(serviceContext);
    await fs.rm(outputDir, { recursive: true, force: true });
  }
});

it('isolates overlapping async tool checks', { skip: !liveSmokeEnabled }, async () => {
  const { currentScopeStackSnapshot } = await import('nemo-relay-node');
  const { ExecutionPolicy } = await import('../src/execution-policy.js');
  const { nf } = await loadRealNemoRelayModules();
  const releases: Array<() => void> = [];
  const active: Array<ReturnType<typeof currentScopeStackSnapshot>> = [];
  const policy = new ExecutionPolicy({
    ...nf,
    toolConditionalExecution: async () => {
      const scope = nf.pushScope('check-' + releases.length, nf.ScopeType!.Agent!);
      try {
        const inside = currentScopeStackSnapshot();
        active.push(inside);
        assert.equal(inside?.scopes.at(-1)?.scopeId, scope.uuid);
        await new Promise<void>((resolve) => releases.push(resolve));
        assert.deepEqual(currentScopeStackSnapshot(), inside);
      } finally {
        nf.popScope(scope);
      }
    },
  });
  const outside = currentScopeStackSnapshot();
  const first = policy.tool({ toolName: 'read', params: {} });
  const second = policy.tool({ toolName: 'read', params: {} });
  assert.deepEqual(currentScopeStackSnapshot(), outside);
  assert.equal(active.length, 2);
  assert.notDeepEqual(active[0], outside);
  assert.notDeepEqual(active[1], outside);
  assert.notDeepEqual(active[0], active[1]);
  releases[0]!();
  await first;
  releases[1]!();
  await second;
  assert.deepEqual(currentScopeStackSnapshot(), outside);
});

it('checks model dispatch without capturing or replacing the request', { skip: !liveSmokeEnabled }, async () => {
  const { registerLlmConditionalExecutionGuardrail, deregisterLlmConditionalExecutionGuardrail } =
    await import('nemo-relay-node');
  const api = createApi({ pluginConfig: { capture: { includePrompts: false } } });
  const hooks = { allowModelRequest: true, allowConversationAccess: true };
  registerNemoRelayPlugin({ ...api, config: { plugins: { entries: { 'nemo-relay': { hooks } } } } });
  const service = api.calls.services[0]!;
  const ctx = { stateDir: os.tmpdir(), config: {}, logger: api.logger };
  const check = api.calls.hooks.find(({ hookName }) => hookName === 'before_model_request')!.handler;
  const name = 'openclaw-model-test';
  await service.start(ctx);
  try {
    const seen: unknown[] = [];
    registerLlmConditionalExecutionGuardrail(name, 10, (request) => {
      seen.push(request.content);
      return seen.length === 1 ? null : 'sensitive policy details';
    });
    const payload = { messages: [{ role: 'user', content: 'synthetic prompt' }] };
    assert.equal(await check({ payload }, {}), undefined);
    await assert.rejects(async () => check({ payload }, {}), {
      message: 'NeMo Relay model check unavailable or denied execution',
    });
    assert.deepEqual(seen, [payload, payload]);
    const status = await callGatewayStatus(api.calls.gatewayMethods[0]!.handler);
    assert.deepEqual(status.modelChecks, {
      permission: 'granted', registered: true, ready: true, checks: 2, blocked: 1,
    });
    assert.equal(status.counters.llmSpansReplayed, 0);
    assert.equal(status.counters.marksEmitted, 0);
    assert.doesNotMatch(JSON.stringify(status), /sensitive|synthetic/);
  } finally {
    deregisterLlmConditionalExecutionGuardrail(name);
    await service.stop(ctx);
  }
});

it('prices cache reads and writes through Chat and OpenInference without a provider cost', { skip: !liveSmokeEnabled }, async (t) => {
  const support = new URL('../../../../scripts/test-support/otel_test_utils.mjs', import.meta.url);
  const { startCollector } = await import(support.href);
  const collector = await startCollector();
  t.after(() => collector.close());
  const model = 'cache-pricing-test';
  const api = createApi({ pluginConfig: { plugins: { version: 1, components: [
    { kind: 'pricing', enabled: true, config: { sources: [{ type: 'inline', catalog: {
      version: 1, entries: [{
        provider: 'openai', model_id: model, pricing_as_of: '2026-06-05', pricing_source: 'test',
        rates: { input_per_million: 2, output_per_million: 4, cache_read_per_million: 0.5,
          cache_write_rates: [{ per_million: 2.5 }] },
        prompt_cache: { read_accounting: 'included_in_prompt_tokens' },
      }],
    } }] } },
    { kind: 'observability', enabled: true, config: {
      version: 4, opentelemetry: { enabled: true, endpoints: [
        { type: 'openinference', transport: 'http_binary', endpoint: collector.endpoint, service_name: 'pricing' },
      ] },
    } },
  ] } } });
  registerPlugin(api, defaultNemoRelayModuleLoader);
  const service = api.calls.services[0]!;
  const context = { stateDir: os.tmpdir(), config: {} as never, logger: api.logger };
  const ctx = { sessionId: 'pricing', runId: 'run' };
  const send = async (name: string, event: Record<string, unknown>) => {
    const hook = api.calls.hooks.find(h => h.hookName === name)!;
    await hook.handler({ ...ctx, provider: 'openai', model, ...event }, ctx);
  };
  try {
    await service.start(context);
    await send('llm_input', { prompt: 'hello', historyMessages: [], imagesCount: 0 });
    await send('llm_output', {
      assistantTexts: ['reply'], usage: { input: 500_000, cacheRead: 500_000, cacheWrite: 500_000, output: 0 },
    });
    await send('session_end', { messageCount: 2 });
  } finally {
    await service.stop(context);
  }
  const { body } = await collector.nextRequest();
  assert.ok(body.includes('llm.token_count.prompt_details.cache_read'));
  // OTLP KeyValue.value is an AnyValue containing a fixed64 double.
  const prefix = Buffer.concat([Buffer.from('llm.cost.total'), Buffer.from([0x12, 9, 0x21])]);
  const offset = body.indexOf(prefix);
  assert.ok(offset >= 0, 'expected an exported model cost');
  // 500k each of ordinary input ($2/M), cache reads ($0.50/M) and writes ($2.50/M).
  assert.equal(body.readDoubleLE(offset + prefix.length), 2.5);
});
