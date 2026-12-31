// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { createRequire } from 'node:module';
import { connect as connectHttp2 } from 'node:http2';
import { connect } from 'node:net';
import { once } from 'node:events';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';

const require = createRequire(import.meta.url);
const relay = require('../dist/index.js');

test('embedded OpenShell middleware restarts with the registered callback', { timeout: 15_000 }, async () => {
  const name = `node-openshell-${randomUUID()}`;
  const config = { http_request: name };
  relay.openshell.registerCheck(name, async () => ({ decision: { action: 'allow' } }));

  try {
    let address = '127.0.0.1:0';
    for (let cycle = 0; cycle < 3; cycle += 1) {
      const service = await relay.openshell.start(address, config);
      try {
        address = service.address;
        const [host, port] = address.split(':');
        assert.equal(host, '127.0.0.1');
        assert.ok(Number(port) > 0);
        const socket = connect({ host, port: Number(port) });
        try {
          await once(socket, 'connect');
        } finally {
          socket.destroy();
        }
      } finally {
        await service.close();
      }
      await service.close();
    }

    assert.equal(relay.openshell.deregisterCheck(name), true);
    await assert.rejects(relay.openshell.start(address, config), new RegExp(name));
  } finally {
    relay.openshell.deregisterCheck(name);
  }
});

test('concurrent OpenShell closes receive the same timeout', { timeout: 12_000 }, async () => {
  const name = `node-openshell-close-${randomUUID()}`;
  relay.openshell.registerCheck(name, () => ({ decision: { action: 'allow' } }));

  try {
    const service = await relay.openshell.start('127.0.0.1:0', { http_request: name });
    const session = connectHttp2(`http://${service.address}`);
    try {
      // Keep the request side open while Relay waits for the first hook event.
      const stream = session.request({
        ':method': 'POST',
        ':path': '/openshell.middleware.v1.HttpHooks/EvaluateHttpRequestHook',
        'content-type': 'application/grpc',
        te: 'trailers',
      });
      const [headers] = await once(stream, 'response');
      assert.equal(headers[':status'], 200);
      stream.on('error', () => {}); // The timeout closes the underlying connection.
      stream.resume();

      const outcomes = await Promise.allSettled([service.close(), service.close()]);
      const [first, second] = outcomes;
      assert.equal(first.status, 'rejected');
      assert.equal(second.status, 'rejected');
      assert.match(first.reason.message, /OpenShell middleware shutdown timed out/);
      assert.equal(second.reason.message, first.reason.message);
    } finally {
      session.destroy();
      await Promise.allSettled([service.close()]);
    }
  } finally {
    relay.openshell.deregisterCheck(name);
  }
});

const executeFile = promisify(execFile);

async function runHookExchange(service, scenario) {
  const executable =
    process.env.NEMO_RELAY_TEST_OPENSHELL_HOOK_CLIENT ??
    fileURLToPath(new URL('../../../target/debug/nemo-relay-openshell-hook-client', import.meta.url));
  const { stdout } = await executeFile(
    executable,
    ['--endpoint', `http://${service.address}`, '--scenario', scenario],
    {
      timeout: 15_000,
    },
  );
  const result = JSON.parse(stdout);
  assert.equal(result.scenario, scenario);
  return result;
}

function hookCallback(scenario, observed) {
  return (input) => {
    observed.push(input);
    assert.equal(input.context.hook, 'http_request');
    const exchangeToken = [...Buffer.from(input.context.request_id)];
    switch (input.event.phase) {
      case 'http_head':
        assert.deepEqual(input.state, []);
        if (input.context.path === '/relay-fixture/error') throw new Error('application hook failed');
        if (input.context.path === '/relay-fixture/invalid') {
          return { decision: { action: 'replace_text', text: 'invalid at HTTP head' } };
        }
        assert.equal(input.context.path, '/v1/responses');
        return { decision: { action: 'inspect_body' }, state: [...exchangeToken, 1] };
      case 'http_begin':
        assert.deepEqual(input.state, [...exchangeToken, 1]);
        return { decision: { action: 'allow' }, state: [...exchangeToken, 2] };
      case 'http_body': {
        assert.deepEqual(input.state, [...exchangeToken, 2]);
        const body = JSON.parse(Buffer.from(input.event.data).toString('utf8'));
        assert.deepEqual(body, {
          model: 'fixture-model',
          input: 'fixture input',
          metadata: { relay_smoke_marker: 'original' },
        });
        if (scenario === 'rewrite') {
          body.metadata.relay_smoke_marker = 'raw-request-rewritten';
          return {
            decision: { action: 'replace_bytes', data: [...Buffer.from(JSON.stringify(body))] },
            state: [...exchangeToken, 3],
          };
        }
        return { decision: { action: scenario === 'deny' ? 'deny' : 'allow' }, state: [...exchangeToken, 3] };
      }
      default:
        assert.equal(input.event.phase, 'session_end');
        return { decision: { action: 'allow' } };
    }
  };
}

for (const asynchronous of [false, true]) {
  for (const scenario of ['allow', 'rewrite', 'deny', 'callback-error', 'invalid-decision']) {
    test(`OpenShell ${asynchronous ? 'promise' : 'sync'} callback ${scenario}`, { timeout: 30_000 }, async () => {
      const name = `node-openshell-exchange-${randomUUID()}`;
      const observed = [];
      const check = hookCallback(scenario, observed);
      relay.openshell.registerCheck(
        name,
        asynchronous
          ? async (input) => {
              await Promise.resolve();
              return check(input);
            }
          : check,
      );
      try {
        const service = await relay.openshell.start('127.0.0.1:0', { http_request: name });
        try {
          assert.ok(service instanceof relay.openshell.Service);
          const result = await runHookExchange(service, scenario);
          const expectedAction =
            { rewrite: 'replace', 'callback-error': 'error', 'invalid-decision': 'error' }[scenario] ?? scenario;
          assert.equal(result.action, expectedAction);
          if (scenario === 'rewrite') {
            assert.equal(JSON.parse(result.replacement).metadata.relay_smoke_marker, 'raw-request-rewritten');
          } else {
            assert.equal(result.replacement, null);
          }
          if (scenario === 'callback-error' || scenario === 'invalid-decision') {
            assert.equal(result.grpc_code, 'FailedPrecondition');
            assert.ok(!observed.some((input) => input.event.phase === 'http_body'));
            assert.equal((await runHookExchange(service, 'allow')).action, 'allow');
          } else {
            assert.equal(result.grpc_code, null);
            const results = await Promise.all([runHookExchange(service, scenario), runHookExchange(service, scenario)]);
            assert.ok(results.every((result) => result.action === expectedAction));
          }
          const phases = observed.map((input) => input.event.phase);
          assert.ok(phases.includes('http_head'));
          assert.ok(phases.includes('http_begin'));
          assert.ok(phases.includes('http_body'));
          const requestIds = observed
            .filter((input) => input.event.phase === 'http_head')
            .map((input) => input.context.request_id);
          assert.equal(new Set(requestIds).size, requestIds.length);
        } finally {
          await service.close();
        }
      } finally {
        relay.openshell.deregisterCheck(name);
      }
    });
  }
}

test('OpenShell listener retains its selected callback after deregistration', { timeout: 30_000 }, async () => {
  const name = `node-openshell-selection-${randomUUID()}`;
  const originalEvents = [];
  const replacementEvents = [];
  relay.openshell.registerCheck(name, hookCallback('allow', originalEvents));
  try {
    const originalService = await relay.openshell.start('127.0.0.1:0', { http_request: name });
    try {
      assert.equal(relay.openshell.deregisterCheck(name), true);
      assert.equal(relay.openshell.deregisterCheck(name), false);
      await assert.rejects(relay.openshell.start('127.0.0.1:0', { http_request: name }), new RegExp(name));
      assert.equal((await runHookExchange(originalService, 'allow')).action, 'allow');
      relay.openshell.registerCheck(name, hookCallback('rewrite', replacementEvents));
      const replacementService = await relay.openshell.start('127.0.0.1:0', { http_request: name });
      try {
        assert.equal((await runHookExchange(replacementService, 'rewrite')).action, 'replace');
        const originalCount = originalEvents.length;
        const replacementCount = replacementEvents.length;
        assert.equal((await runHookExchange(originalService, 'allow')).action, 'allow');
        assert.ok(originalEvents.length > originalCount);
        assert.equal(replacementEvents.length, replacementCount);
      } finally {
        await replacementService.close();
      }
    } finally {
      await originalService.close();
    }
  } finally {
    relay.openshell.deregisterCheck(name);
  }
  await assert.rejects(relay.openshell.start('127.0.0.1:0', { http_request: name }), new RegExp(name));
});

test('OpenShell namespace declarations support downstream TypeScript callers', { timeout: 30_000 }, async () => {
  const compiler = fileURLToPath(new URL('../../../node_modules/typescript/bin/tsc', import.meta.url));
  await executeFile(
    process.execPath,
    [
      compiler,
      '--noEmit',
      '--strict',
      '--target',
      'ES2022',
      '--module',
      'NodeNext',
      '--moduleResolution',
      'NodeNext',
      fileURLToPath(new URL('openshell_types.ts', import.meta.url)),
    ],
    { timeout: 25_000 },
  );
});
