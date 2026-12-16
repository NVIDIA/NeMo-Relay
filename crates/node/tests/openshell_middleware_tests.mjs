// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { createRequire } from 'node:module';
import { connect as connectHttp2 } from 'node:http2';
import { connect } from 'node:net';
import { once } from 'node:events';
import { test } from 'node:test';

const require = createRequire(import.meta.url);
const relay = require('../dist/index.js');

test('embedded OpenShell middleware restarts with the registered callback', { timeout: 15_000 }, async () => {
  const name = `node-openshell-${randomUUID()}`;
  const config = { http_request: name };
  relay.registerTrafficCheck(name, async () => ({ decision: { action: 'allow' } }));

  try {
    let address = '127.0.0.1:0';
    for (let cycle = 0; cycle < 3; cycle += 1) {
      const service = await relay.startOpenShellMiddleware(address, config);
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

    assert.equal(relay.deregisterTrafficCheck(name), true);
    await assert.rejects(relay.startOpenShellMiddleware(address, config), new RegExp(name));
  } finally {
    relay.deregisterTrafficCheck(name);
  }
});

test('concurrent OpenShell closes receive the same timeout', { timeout: 12_000 }, async () => {
  const name = `node-openshell-close-${randomUUID()}`;
  relay.registerTrafficCheck(name, () => ({ decision: { action: 'allow' } }));

  try {
    const service = await relay.startOpenShellMiddleware('127.0.0.1:0', { http_request: name });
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
    relay.deregisterTrafficCheck(name);
  }
});
