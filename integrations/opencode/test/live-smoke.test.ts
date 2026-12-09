// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Opt-in live smoke test: the plugin inside a real OpenCode, against a scripted model.
 *
 * Set `OPENCODE_BIN` to an OpenCode 2.4.4 or later binary. Each run uses its own home directory, so
 * the user's OpenCode configuration and sessions are neither read nor changed.
 */
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { createServer, type IncomingMessage, type ServerResponse } from 'node:http';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, it } from 'node:test';

import { fixture } from './harness.js';

const packageRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const enabled = process.env.NEMO_RELAY_OPENCODE_LIVE_SMOKE === '1';
const opencode = process.env.OPENCODE_BIN;
const skip = !enabled ? 'set NEMO_RELAY_OPENCODE_LIVE_SMOKE=1' : !opencode ? 'set OPENCODE_BIN to run it' : false;

const SECRET = 'sk-live-smoke';
const STEPS = [
  { tool: 'read', args: { path: 'notes.md' } },
  { tool: 'shell', args: { command: 'rm -rf build', description: 'Clear the build directory' } },
];

type Message = { role: string; content?: unknown };
type Body = { model?: string; messages?: Message[]; tools?: unknown[] };

describe('nemo-relay OpenCode plugin in a real OpenCode', { skip }, () => {
  it('records a turn and blocks a tool call', { timeout: 180_000 }, async () => {
    const run = await session(`Read notes.md, then clear the build directory.`);
    const scopes = run.events.filter((event) => event.kind === 'scope' && event.scope_category === 'end');
    const ended = (category: string) => scopes.filter((event) => event.category === category);
    assert.deepEqual(
      ended('agent').map((event) => event.metadata?.outcome),
      ['succeeded'],
    );
    assert.ok(ended('llm').length >= 3, 'the steps and the answer are LLM calls');
    assert.ok(ended('llm').every((event) => event.metadata?.outcome === 'success'));
    assert.deepEqual(
      ended('tool').map((event) => [event.name, event.metadata?.status]),
      [['read', 'completed']],
    );
    assert.ok(run.events.some((event) => event.name === 'opencode.tool_blocked'));
    assert.ok(existsSync(path.join(run.project, 'build', 'app.js')), 'the blocked command did not run');
    assert.match(run.log, /NeMo Relay is active/);
  });

  it('answers a blocked model request with a policy refusal', { timeout: 180_000 }, async () => {
    const run = await session(`Use the key ${SECRET}-123 to deploy.`);
    assert.ok(run.events.some((event) => event.name === 'opencode.llm_blocked'));
    assert.ok(
      run.requests.every((body) => !JSON.stringify(body).includes(SECRET)),
      'no request with the secret left',
    );
    assert.match(run.output, /provider\.content-filter/, 'OpenCode reports the refusal as a content-policy error');
  });
});

/** One `opencode run` in a fresh project and home, with the scripted model and the test policy. */
async function session(prompt: string) {
  const requests: Body[] = [];
  const server = createServer((request, response) => void serve(request, response, requests));
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address() as AddressInfo;
  try {
    const project = mkdtempSync(path.join(tmpdir(), 'nemo-relay-opencode-live-'));
    const home = path.join(project, '.home');
    mkdirSync(path.join(project, 'build'), { recursive: true });
    writeFileSync(path.join(project, 'build', 'app.js'), 'console.log("built");\n');
    writeFileSync(path.join(project, 'notes.md'), '# Notes\n\nClear build/ before the release.\n');
    writeFileSync(
      path.join(project, 'plugins.toml'),
      `version = 1

[[components]]
kind = "observability"
enabled = true

[components.config]
version = 4

[components.config.atof]
enabled = true

[[components.config.atof.sinks]]
type = "file"
output_directory = ${JSON.stringify(project)}
filename = "events.jsonl"
mode = "overwrite"

[[components]]
kind = "test.policy"
enabled = true

[components.config]
command = "rm -rf"
secret = "${SECRET}"
`,
    );
    const model = { name: 'Scripted model', limit: { context: 128000, output: 8192 } };
    writeFileSync(
      path.join(project, 'opencode.json'),
      JSON.stringify({
        providers: {
          scripted: {
            name: 'Scripted',
            package: '@opencode/ai/providers/openai-compatible',
            settings: { baseURL: `http://127.0.0.1:${port}/v1`, apiKey: 'unused' },
            models: { m: model },
          },
        },
        plugins: [
          {
            package: packageRoot,
            options: { pluginsToml: 'plugins.toml', relayPlugins: [fixture('policy')] },
          },
        ],
      }),
    );
    const output = await runOpenCode(project, home, prompt);
    const events = existsSync(path.join(project, 'events.jsonl'))
      ? readFileSync(path.join(project, 'events.jsonl'), 'utf8')
          .split('\n')
          .filter(Boolean)
          .map((line) => JSON.parse(line) as AtofEvent)
      : [];
    const logFile = path.join(home, '.local', 'share', 'opencode', 'log', 'opencode.log');
    const log = existsSync(logFile) ? readFileSync(logFile, 'utf8') : '';
    return { project, output, events, log, requests };
  } finally {
    server.close();
  }
}

type AtofEvent = {
  kind: string;
  name: string;
  scope_category?: string;
  category?: string;
  metadata?: Record<string, unknown>;
};

function runOpenCode(project: string, home: string, prompt: string): Promise<string> {
  const env = {
    PATH: process.env.PATH ?? '',
    HOME: home,
    XDG_CONFIG_HOME: path.join(home, '.config'),
    XDG_DATA_HOME: path.join(home, '.local', 'share'),
    XDG_STATE_HOME: path.join(home, '.local', 'state'),
    XDG_CACHE_HOME: path.join(home, '.cache'),
    OPENCODE_DISABLE_AUTOUPDATE: '1',
    OPENCODE_DISABLE_MODELS_FETCH: '1',
  };
  const args = ['run', '--standalone', '--auto', '--model', 'scripted/m', '--format', 'json', prompt];
  return new Promise((resolve, reject) => {
    const child = spawn(opencode!, args, { cwd: project, env, stdio: ['ignore', 'pipe', 'pipe'] });
    let output = '';
    child.stdout.on('data', (chunk: Buffer) => (output += chunk.toString()));
    child.stderr.on('data', (chunk: Buffer) => (output += chunk.toString()));
    const timer = setTimeout(() => child.kill('SIGKILL'), 150_000);
    child.on('error', reject);
    child.on('close', () => {
      clearTimeout(timer);
      resolve(output);
    });
  });
}

/** The scripted model: each step picked by how many tool results the conversation holds, then an answer. */
async function serve(request: IncomingMessage, response: ServerResponse, requests: Body[]) {
  let raw = '';
  for await (const chunk of request) raw += String(chunk);
  if (!request.url?.endsWith('/chat/completions')) {
    response.writeHead(404).end();
    return;
  }
  const body = JSON.parse(raw) as Body;
  requests.push(body);
  const messages = body.messages ?? [];
  const step = body.tools?.length ? STEPS[messages.filter((message) => message.role === 'tool').length] : undefined;
  const id = `chatcmpl-${requests.length}`;
  const chunk = (delta: object, finish: string | null = null) => ({
    id,
    object: 'chat.completion.chunk',
    model: body.model,
    choices: [{ index: 0, delta, finish_reason: finish }],
  });
  const chunks = step
    ? [
        chunk({
          role: 'assistant',
          content: null,
          tool_calls: [
            {
              index: 0,
              id: `call_${id}`,
              type: 'function',
              function: { name: step.tool, arguments: JSON.stringify(step.args) },
            },
          ],
        }),
        chunk({}, 'tool_calls'),
      ]
    : [chunk({ role: 'assistant', content: body.tools?.length ? 'Done.' : 'Live smoke' }), chunk({}, 'stop')];
  const usage = {
    id,
    object: 'chat.completion.chunk',
    model: body.model,
    choices: [],
    usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
  };
  response.writeHead(200, { 'content-type': 'text/event-stream' });
  response.end([...chunks, usage].map((event) => `data: ${JSON.stringify(event)}\n\n`).join('') + 'data: [DONE]\n\n');
}
