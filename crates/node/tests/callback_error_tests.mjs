// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const lib = require('../dist/index.js');

const {
  __testClosedCollectorCallback,
  __testClosedFinalizerCallback,
  __testClosedPromiseAwareCall,
  clearLastCallbackError,
  deregisterLlmSanitizeRequestGuardrail,
  flushSubscribers,
  getLastCallbackError,
  llmCallExecute,
  registerLlmSanitizeRequestGuardrail,
} = lib;

function makeNative() {
  return {
    headers: {},
    content: {
      messages: [],
      model: 'test-model',
    },
  };
}

describe('callback error helpers', () => {
  it('getLastCallbackError and clearLastCallbackError expose malformed sanitize-request failures', async () => {
    clearLastCallbackError();
    registerLlmSanitizeRequestGuardrail('node_llm_san_req_public_error', 10, () => ({ broken: true }));
    try {
      const result = await llmCallExecute(
        'san_req_public_error_llm',
        makeNative(),
        (request) => ({
          model: request.content.model,
          headers: request.headers,
        }),
        null,
        null,
        null,
        null,
        null,
      );

      const { traceparent, ...headers } = result.headers;
      assert.deepEqual({ ...result, headers }, { model: 'test-model', headers: {} });
      assert.match(traceparent, /^00-[0-9a-f]{32}-[0-9a-f]{16}-01$/);
      await flushSubscribers();
      assert.match(
        getLastCallbackError() ?? '',
        /JS LLM sanitize request callback failed: failed to deserialize LlmRequest/i,
      );
      clearLastCallbackError();
      assert.equal(getLastCallbackError(), null);
    } finally {
      deregisterLlmSanitizeRequestGuardrail('node_llm_san_req_public_error');
      clearLastCallbackError();
    }
  });

  it('closed collector callbacks report the environment shutdown without recording it', () => {
    clearLastCallbackError();
    assert.throws(
      () =>
        __testClosedCollectorCallback(() => undefined, {
          token: 'x',
        }),
      /JS collector callback skipped: Node environment is shutting down/,
    );
    assert.equal(getLastCallbackError(), null);
  });

  it('closed finalizer callbacks yield null without recording the shutdown', () => {
    clearLastCallbackError();
    const result = __testClosedFinalizerCallback(() => ({
      done: true,
    }));
    assert.equal(result, null);
    assert.equal(getLastCallbackError(), null);
  });

  it('closed PromiseAwareFn calls reject with the queue failure', async () => {
    await assert.rejects(
      () =>
        __testClosedPromiseAwareCall(() => ({
          ok: true,
        })),
      /failed to queue threadsafe function call: Closing/,
    );
  });

  it('PromiseAwareFn argument conversion failures reject without invoking the callback', async () => {
    let invoked = false;
    await assert.rejects(
      () =>
        __testClosedPromiseAwareCall(() => {
          invoked = true;
          return null;
        }, true),
      /forced PromiseAwareFn conversion failure/i,
    );
    assert.equal(invoked, false);
  });
});

describe('application error trace parity', () => {
  for (const asynchronous of [false, true]) {
    for (const operation of ['tool', 'llm', 'scope']) {
      for (const message of ['ticket lookup failed', '']) {
        it(`records a plain ${asynchronous ? 'async' : 'sync'} ${operation} failure (${JSON.stringify(message)}) and preserves its identity`, async () => {
          const events = [];
          const name = `application_error_${operation}_${asynchronous}`;
          const failure = new TypeError(message);
          failure.code = 'TICKET_LOOKUP';
          const fail = () => {
            throw failure;
          };
          const callback = asynchronous ? async () => fail() : fail;
          lib.registerSubscriber(name, (event) => events.push(event));
          try {
            await assert.rejects(
              async () => {
                if (operation === 'tool') {
                  const execute = asynchronous ? lib.toolCallExecuteAsync : lib.toolCallExecute;
                  return execute(name, {}, callback);
                }
                if (operation === 'llm') {
                  const execute = asynchronous ? lib.llmCallExecuteAsync : lib.llmCallExecute;
                  return execute(name, makeNative(), callback);
                }
                return lib.withScope(name, lib.ScopeType.Agent, callback);
              },
              (error) => error === failure && error.code === 'TICKET_LOOKUP',
            );
            await lib.flushSubscribers();
            const end = events.find((event) => event.name === name && event.scope_category === 'end');
            assert.ok(end);
            assert.equal(end.metadata['otel.status_code'], 'ERROR');
            assert.equal(end.metadata['otel.status_description'], message);
            if (operation !== 'scope') {
              assert.equal(end.metadata['error.type'], 'application_error');
              assert.equal(end.metadata['exception.type'], 'TypeError');
            }
          } finally {
            lib.deregisterSubscriber(name);
          }
        });
      }
    }
  }
});
