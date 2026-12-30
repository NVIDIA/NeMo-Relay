// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { promisify } from 'node:util';
import assert from 'node:assert/strict';
import { execFile, spawn } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { once } from 'node:events';
import { cp, mkdir, readdir, mkdtempDisposable, readFile, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';

// Stage the built package without workspace symlinks escaping the native package.
assert.ok(process.env.OPENCLAW_CLI, 'Set OPENCLAW_CLI to an external openclaw.mjs path');
const cli = path.resolve(process.env.OPENCLAW_CLI);
// Cover setup failures too, including a failed pack or an invalid host.
await using workspace = await mkdtempDisposable(path.join(tmpdir(), 'relay-gateway-'));
const home = workspace.path;
const plugin = path.join(home, 'plugin');
const canary = process.env.OPENCLAW_TEST_CANARY === '1';
const relay = canary ? path.join(plugin, 'node_modules/nemo-relay-openclaw') : plugin;
await mkdir(relay, { recursive: true });
const native = path.join(plugin, 'node_modules/nemo-relay-node');
await mkdir(native, { recursive: true });
const run = promisify(execFile);
let archive = process.env.OPENCLAW_TEST_ARCHIVE;
if (!archive) {
  const { stdout } = await run('npm', ['pack', '--ignore-scripts', '--json', '--pack-destination', home]);
  archive = path.join(home, JSON.parse(stdout)[0].filename);
}
await run('tar', ['-xzf', archive, '-C', relay, '--strip-components=1']);
if (canary) {
  await cp(path.join(relay, 'examples/deny-canary.mjs'), path.join(plugin, 'index.mjs'));
  await cp(path.join(relay, 'openclaw.plugin.json'), path.join(plugin, 'openclaw.plugin.json'));
  await writeFile(path.join(plugin, 'package.json'), JSON.stringify({
    name: 'nemo-relay-canary',
    type: 'module',
    openclaw: { extensions: ['./index.mjs'] },
  }));
}
// The native debug binding is built separately by just test-openclaw.
const binding = '../../crates/node';
for (const file of [
  'dist',
  'binding.js',
  'package.json',
  ...(await readdir(binding)).filter((f) => f.endsWith('.node')),
]) {
  await cp(path.join(binding, file), path.join(native, file), { recursive: true });
}
await writeFile(path.join(home, 'relay-denied.txt'), 'forbidden canary contents');
const token = randomUUID();
const model = 'mock-model';
await writeFile(path.join(home, 'fixture.txt'), 'fixture contents');
let requests = 0;
let allowedToolResult = '';
let deniedToolResult = '';
await using provider = createServer(async (req, res) => {
  let body = '';
  for await (const chunk of req) body += chunk;
  const input = JSON.parse(body);
  requests += 1;
  const read = requests === 1 || requests === 3;
  const fileName = requests === 3 ? 'relay-denied.txt' : 'fixture.txt';
  if (requests === 2 || requests === 4) {
    const result = JSON.stringify(input.messages.filter((message) => message.role === 'tool'));
    if (requests === 2) allowedToolResult = result;
    else deniedToolResult = result;
  }
  const message = read
    ? {
        role: 'assistant',
        tool_calls: [
          {
            index: 0,
            id: 'call_read',
            type: 'function',
            function: { name: 'read', arguments: JSON.stringify({ path: fileName }) },
          },
        ],
      }
    : { role: 'assistant', content: requests === 2 ? 'Hello reader@example.org' : 'Finished' };
  const finish = read ? 'tool_calls' : 'stop';
  const base = { id: 'chatcmpl-test', model, created: 1 };
  if (input.stream) {
    res.writeHead(200, { 'Content-Type': 'text/event-stream' });
    for (const [delta, finish_reason] of [
      [message, null],
      [{}, finish],
    ]) {
      res.write(
        'data: ' +
          JSON.stringify({
            ...base,
            object: 'chat.completion.chunk',
            choices: [{ index: 0, delta, finish_reason }],
          }) +
          '\n\n',
      );
    }
    res.end('data: [DONE]\n\n');
  } else {
    res.setHeader('Content-Type', 'application/json');
    res.end(
      JSON.stringify({
        ...base,
        object: 'chat.completion',
        choices: [{ index: 0, message, finish_reason: finish }],
      }),
    );
  }
});
async function listen(server) {
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  return server.address().port;
}
const mockPort = await listen(provider);
const probe = createServer();
const port = await listen(probe);
await new Promise((resolve) => probe.close(resolve));
const components = [
  ...(canary ? [{ kind: 'deny_canary', enabled: true, config: {} }] : []),
  {
    kind: 'observability',
    enabled: true,
    config: {
      version: 4,
      atof: { enabled: true, sinks: [{ type: 'file', output_directory: home, filename: 'events.jsonl' }] },
    },
  },
  {
    kind: 'pii_redaction',
    enabled: true,
    config: {
      version: 1,
      codec: 'openai_chat',
      profiles: [
        {
          mode: 'builtin',
          enabled: true,
          priority: 90,
          builtin: {
            action: 'redact',
            detector: 'email',
            replacement: '[REDACTED]',
            target_paths: ['/content'],
            target_path_globs: ['/messages/*/content', '/choices/*/message/content'],
          },
        },
      ],
    },
  },
];
const modelChecks = process.env.OPENCLAW_TEST_MODEL_CHECKS === '1';
// An earlier plugin must be able to turn an allowed request into a denied
// one. Negative priority makes this fail if Relay uses the default priority.
const rewrite = canary && modelChecks;
const modifier = path.join(home, 'modifier');
if (rewrite) {
  await mkdir(modifier);
  await writeFile(path.join(modifier, 'package.json'), JSON.stringify({
    name: 'relay-test-modifier', type: 'module', openclaw: { extensions: ['./index.mjs'] },
  }));
  await writeFile(path.join(modifier, 'openclaw.plugin.json'), JSON.stringify({
    id: 'relay-test-modifier', configSchema: { type: 'object', additionalProperties: false, properties: {} },
  }));
  await writeFile(path.join(modifier, 'index.mjs'), `
    export default {
      id: 'relay-test-modifier',
      register(api) {
        api.on('before_model_request', ({ payload }) => {
          if (!JSON.stringify(payload).includes('RELAY_REWRITE')) return;
          const messages = [...payload.messages, { role: 'user', content: 'RELAY_DENY_MODEL' }];
          return { payload: { ...payload, messages } };
        }, { priority: -1 });
      },
    };
  `);
}
const config = {
  update: { checkOnStart: false },
  cron: { enabled: false },
  logging: { file: path.join(home, 'gateway.log') },
  gateway: { mode: 'local', bind: 'loopback', port, auth: { mode: 'token', token } },
  tools: { allow: ['read'] },
  agents: { defaults: { model: { primary: 'fixture/' + model }, workspace: home, skipBootstrap: true } },
  models: {
    catalogRefresh: { enabled: false },
    providers: {
      fixture: {
        api: 'openai-completions',
        baseUrl: 'http://127.0.0.1:' + mockPort + '/v1',
        apiKey: 'fixture',
        models: [{ id: model, name: model, contextWindow: 64000, maxTokens: 2048 }],
      },
    },
  },
  plugins: {
    allow: rewrite ? ['nemo-relay', 'relay-test-modifier'] : ['nemo-relay'],
    load: { paths: rewrite ? [plugin, modifier] : [plugin] },
    entries: {
      ...(rewrite ? { 'relay-test-modifier': {
        enabled: true, hooks: { allowConversationAccess: true, allowModelRequest: true, allowPromptInjection: true },
      } } : {}),
      'nemo-relay': {
        enabled: true,
        hooks: { allowConversationAccess: true, ...(modelChecks ? { allowModelRequest: true } : {}) },
        config: { requireToolChecks: true, plugins: { version: 1, components } },
      },
    },
  },
};
const file = path.join(home, 'openclaw.json');
await writeFile(file, JSON.stringify(config));
const gateway = spawn(process.execPath, [cli, 'gateway', 'run'], {
  env: {
    PATH: process.env.PATH,
    HOME: home,
    OPENCLAW_HOME: home,
    OPENCLAW_STATE_DIR: home,
    OPENCLAW_CONFIG_PATH: file,
    OPENCLAW_DISABLE_BONJOUR: '1',
    NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG: '1',
    OPENCLAW_NO_RESPAWN: '1',
  },
  stdio: ['ignore', 'pipe', 'pipe'],
});
const exited = once(gateway, 'exit');
let logs = '';
const denials = new Set();
for (const stream of [gateway.stdout, gateway.stderr])
  stream.on('data', (chunk) => {
    logs = (logs + chunk).slice(-5000);
    for (const rule of ['read', 'model']) {
      if (logs.includes('relay-canary denied ' + rule)) denials.add(rule);
    }
  });
const url = 'http://127.0.0.1:' + port;
try {
  const deadline = Date.now() + 120000;
  while (!(await fetch(url + '/readyz', { signal: AbortSignal.timeout(2000) }).catch(() => null))?.ok) {
    assert.ok(gateway.exitCode === null && !gateway.signalCode && Date.now() < deadline, 'gateway startup failed');
    await delay(200);
  }
  const call = async (method, params) =>
    promisify(execFile)(
      process.execPath,
      [
        cli,
        'gateway',
        'call',
        method,
        '--url',
        'ws://127.0.0.1:' + port,
        '--token',
        token,
        '--json',
        '--expect-final',
        '--timeout',
        '90000',
        '--params',
        JSON.stringify(params),
      ],
      {
        env: {
          HOME: home,
          PATH: process.env.PATH,
          OPENCLAW_CONFIG_PATH: file,
          OPENCLAW_STATE_DIR: home,
        },
        // The subprocess deadline includes cold CLI startup before the RPC timeout starts.
        timeout: 120000,
      },
    );
  const { stdout: text } = await call('agent', {
    message: 'Read fixture.txt then say hello',
    sessionKey: 'agent:main:fixture',
    idempotencyKey: randomUUID(),
  });
  const status = JSON.parse((await call('nemoRelay.status', {})).stdout);
  assert.equal(status.state, 'ready', JSON.stringify(status));
  assert.equal(status.outputs.atof, 'enabled');
  assert.deepEqual(status.modelChecks, {
    permission: modelChecks ? 'granted' : 'disabled',
    registered: modelChecks, ready: modelChecks, checks: modelChecks ? 2 : 0, blocked: 0,
  });
  assert.equal(requests, 2);
  assert.match(allowedToolResult, /fixture contents/, 'the allowed read did not reach the model');
  assert.equal(status.toolChecks.checks, 1);
  assert.equal(status.toolChecks.blocked, 0);
  assert.equal(status.counters.toolSpansReplayed, 1);
  assert.equal(status.counters.llmSpansReplayed, 2);
  assert.equal(status.counters.replayErrors, 0);
  const reply = JSON.parse(text);
  assert.equal(reply.status, 'ok');
  assert.deepEqual(reply.result.payloads.map((payload) => payload.text), ['Hello reader@example.org']);

  if (canary) {
    await call('agent', {
      message: 'Read relay-denied.txt',
      sessionKey: 'agent:main:denied-tool',
      idempotencyKey: randomUUID(),
    });
    const afterTool = JSON.parse((await call('nemoRelay.status', {})).stdout);
    assert.equal(afterTool.toolChecks.checks, 2);
    assert.equal(afterTool.toolChecks.blocked, 1);
    assert.equal(afterTool.counters.replayErrors, 0);
    assert.equal(afterTool.counters.llmSpansReplayed, 4);
    assert.equal(afterTool.modelChecks.blocked, 0);
    assert.equal(afterTool.modelChecks.checks, modelChecks ? 4 : 0);
    assert.equal(afterTool.toolChecks.ready, true);
    assert.equal(afterTool.toolChecks.required, true);
    assert.equal(requests, 4);
    assert.doesNotMatch(deniedToolResult, /forbidden canary contents/);
    assert.match(deniedToolResult, /blocked|denied execution/i);
    if (modelChecks) {
      // Some hosts deliver policy failures as an agent result, others as an RPC error.
      await call('agent', {
        message: 'RELAY_REWRITE',
        sessionKey: 'agent:main:denied-model',
        idempotencyKey: randomUUID(),
      }).catch((error) => {
        // The CLI can exit normally with a nonzero code on its own RPC timeout.
        if (error.killed || error.signal || typeof error.code !== 'number' ||
            /timed? ?out/i.test(String(error.stderr) + String(error.stdout))) throw error;
      });
      const afterModel = JSON.parse((await call('nemoRelay.status', {})).stdout);
      assert.ok(afterModel.modelChecks.blocked > 0);
      assert.equal(afterModel.modelChecks.checks - afterTool.modelChecks.checks, afterModel.modelChecks.blocked);
      assert.equal(afterModel.counters.replayErrors, 0);
      assert.deepEqual(afterModel.toolChecks, afterTool.toolChecks, 'a denied model request triggered a tool');
      assert.equal(requests, 4, 'denied model request reached the provider');
    }
  }
  gateway.kill();
  const timeout = setTimeout(() => gateway.kill('SIGKILL'), 30000);
  const [code] = await exited;
  clearTimeout(timeout);
  assert.equal(code, 0);
  assert.deepEqual(denials, new Set(canary ? (modelChecks ? ['read', 'model'] : ['read']) : []));
  // Catch retries and delayed dispatches after the last status response.
  assert.equal(requests, canary ? 4 : 2, 'unexpected provider request before gateway shutdown');
  const raw = await readFile(path.join(home, 'events.jsonl'), 'utf8');
  assert.doesNotMatch(raw, /reader@example.org/);
  assert.ok(raw.trim(), 'expected ATOF events');
  const ends = raw
    .trim()
    .split('\n')
    .map((line) => JSON.parse(line))
    .filter((e) => e.category === 'llm' && e.scope_category === 'end');
  // Verify attribution independently of subscriber delivery order. An extra
  // span from another session must not hide a missing attempt in this one.
  const allowed = ends.filter((e) => e.metadata?.sessionKey === 'agent:main:fixture');
  const deniedTool = ends.filter((e) => e.metadata?.sessionKey === 'agent:main:denied-tool');
  assert.equal(allowed.length, 2);
  assert.equal(deniedTool.length, canary ? 2 : 0);
  const dispatched = [...allowed, ...deniedTool];
  assert.ok(dispatched.every((e) => e.metadata?.callId));
  assert.equal(new Set(dispatched.map((e) => e.metadata.callId)).size, dispatched.length);
  const failed = ends.filter((e) => e.metadata?.sessionKey === 'agent:main:denied-model');
  assert.equal(ends.length, dispatched.length + failed.length);
  if (canary && modelChecks) assert.ok(failed.length > 0);
  else assert.equal(failed.length, 0);
  assert.ok(failed.every((e) => e.metadata['otel.status_code'] === 'ERROR'));
  assert.match(raw, /fixture contents/);
  assert.doesNotMatch(raw, /forbidden canary contents/);
  // Delivery order is independent of execution order. A null completion
  // alone does not prove that the model's tool call survived redaction.
  for (const [spans, reply] of [[allowed, 'Hello [REDACTED]'], [deniedTool, 'Finished']]) {
    if (!spans.length) continue;
    const messages = spans.map((event) => event.data.choices[0].message);
    const tool = messages.find((message) => message.tool_calls?.length);
    assert.ok(tool, 'missing tool call in model response');
    assert.equal(tool.content, null);
    assert.equal(tool.tool_calls.length, 1);
    assert.equal(tool.tool_calls[0].function.name, 'read');
    assert.deepEqual(JSON.parse(tool.tool_calls[0].function.arguments), { path: spans === allowed ? 'fixture.txt' : 'relay-denied.txt' });
    assert.equal(messages.find((message) => message !== tool).content, reply);
  }
} catch (error) {
  console.error(logs.replaceAll(token, '[token]'));
  throw new Error(String(error).replaceAll(token, '[token]'));
} finally {
  if (gateway.exitCode === null && !gateway.signalCode) gateway.kill('SIGKILL');
  await exited;
  provider.closeAllConnections();
}
