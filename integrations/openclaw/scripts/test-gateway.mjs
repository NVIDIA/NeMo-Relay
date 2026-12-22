// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { promisify } from 'node:util';
import assert from 'node:assert/strict';
import { execFile, spawn } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { once } from 'node:events';
import { cp, mkdir, readdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';

// Stage the built package without workspace symlinks escaping the native package.
assert.ok(process.env.OPENCLAW_CLI, 'Set OPENCLAW_CLI to an external openclaw.mjs path');
const cli = path.resolve(process.env.OPENCLAW_CLI);
const home = await mkdtemp(path.join(tmpdir(), 'relay-gateway-'));
const plugin = path.join(home, 'plugin');
const native = path.join(plugin, 'node_modules/nemo-relay-node');
await mkdir(native, { recursive: true });
for (const file of ['package.json', 'openclaw.plugin.json', 'dist', 'index.ts', 'src']) {
  await cp(file, path.join(plugin, file), { recursive: true });
}
const binding = '../../crates/node';
for (const file of [
  'dist',
  'binding.js',
  'package.json',
  ...(await readdir(binding)).filter((f) => f.endsWith('.node')),
]) {
  await cp(path.join(binding, file), path.join(native, file), { recursive: true });
}
const token = randomUUID();
const model = 'mock-model';
await writeFile(path.join(home, 'fixture.txt'), 'fixture contents');
let requests = 0;
const provider = createServer(async (req, res) => {
  let body = '';
  for await (const chunk of req) body += chunk;
  const input = JSON.parse(body);
  const read = requests++ === 0;
  const message = read
    ? {
        role: 'assistant',
        tool_calls: [
          {
            index: 0,
            id: 'call_read',
            type: 'function',
            function: { name: 'read', arguments: JSON.stringify({ path: 'fixture.txt' }) },
          },
        ],
      }
    : { role: 'assistant', content: 'Hello reader@example.org' };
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
    allow: ['nemo-relay'],
    load: { paths: [plugin] },
    entries: {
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
for (const stream of [gateway.stdout, gateway.stderr])
  stream.on('data', (chunk) => {
    logs = (logs + chunk).slice(-5000);
  });
const url = 'http://127.0.0.1:' + port;
try {
  const deadline = Date.now() + 120000;
  while (!(await fetch(url + '/readyz', { signal: AbortSignal.timeout(2000) }).catch(() => null))?.ok) {
    assert.ok(gateway.exitCode === null && Date.now() < deadline, 'gateway startup failed');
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
        '30000',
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
        timeout: 40000,
      },
    );
  const { stdout: text } = await call('agent', {
    message: 'Read fixture.txt then say hello',
    sessionKey: 'agent:main:fixture',
    idempotencyKey: randomUUID(),
  });
  const status = JSON.parse((await call('nemoRelay.status', {})).stdout);
  assert.equal(status.state, 'ready');
  assert.equal(status.outputs.atof, 'enabled');
  assert.deepEqual(status.modelChecks, {
    permission: modelChecks ? 'granted' : 'disabled',
    registered: modelChecks, ready: modelChecks, checks: modelChecks ? 2 : 0, blocked: 0,
  });
  assert.equal(status.toolChecks.checks, 1);
  assert.equal(status.toolChecks.blocked, 0);
  assert.equal(status.counters.toolSpansReplayed, 1);
  assert.equal(status.counters.llmSpansReplayed, 2);
  assert.equal(status.counters.replayErrors, 0);
  assert.match(text, /reader@example.org/);

  gateway.kill();
  const timeout = setTimeout(() => gateway.kill('SIGKILL'), 30000);
  const [code] = await exited;
  clearTimeout(timeout);
  assert.equal(code, 0);
  const raw = await readFile(path.join(home, 'events.jsonl'), 'utf8');
  assert.doesNotMatch(raw, /reader@example.org/);
  assert.ok(raw.trim(), 'expected ATOF events');
  const ends = raw
    .trim()
    .split('\n')
    .map((line) => JSON.parse(line))
    .filter((e) => e.category === 'llm' && e.scope_category === 'end');
  assert.ok(ends.every((event) => event.metadata?.callId));
  assert.equal(new Set(ends.map((event) => event.metadata.callId)).size, 2);
  assert.doesNotMatch(raw, /fixture contents/);
  assert.deepEqual(
    ends.map((e) => e.data?.choices[0].message.content),
    [null, 'Hello [REDACTED]'],
  );
} catch (error) {
  console.error(logs.replaceAll(token, '[token]'));
  throw new Error(String(error).replaceAll(token, '[token]'));
} finally {
  if (gateway.exitCode === null && !gateway.signalCode) gateway.kill('SIGKILL');
  await exited;
  provider.close();
  await rm(home, { recursive: true, force: true });
}
