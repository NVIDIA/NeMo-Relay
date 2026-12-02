// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import { createRequire } from 'node:module';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const lib = require('../dist/index.js');
const nodeDir = fileURLToPath(new URL('..', import.meta.url));

const {
  __testForceStreamForwarding,
  pushScope,
  popScope,
  llmCall,
  llmCallEnd,
  llmCallExecute,
  llmCallExecuteAsync,
  llmStreamCallExecute,
  llmRequestIntercepts,
  llmConditionalExecution,
  registerLlmSanitizeRequestGuardrail,
  deregisterLlmSanitizeRequestGuardrail,
  registerLlmSanitizeResponseGuardrail,
  deregisterLlmSanitizeResponseGuardrail,
  registerLlmConditionalExecutionGuardrail,
  deregisterLlmConditionalExecutionGuardrail,
  registerLlmRequestIntercept,
  deregisterLlmRequestIntercept,
  registerLlmExecutionIntercept,
  deregisterLlmExecutionIntercept,
  registerLlmStreamExecutionIntercept,
  deregisterLlmStreamExecutionIntercept,
  registerSubscriber,
  deregisterSubscriber,
  flushSubscribers,
  clearLastCallbackError,
  getLastCallbackError,
  ScopeType,
} = lib;

const LLM_ATTR_STATELESS = 0b01;
const LLM_ATTR_STREAMING = 0b10;

function rejectWith(value) {
  return Promise.reject(value);
}

async function flushSubscriberCallbacks() {
  await flushSubscribers();
  for (let i = 0; i < 10; i += 1) {
    await new Promise((resolve) => setImmediate(resolve));
  }
}

async function assertCompletesWithin(promise, message) {
  let timeout;
  try {
    return await Promise.race([
      promise,
      new Promise((_, reject) => {
        timeout = setTimeout(() => reject(new assert.AssertionError({ message })), 2000);
      }),
    ]);
  } finally {
    clearTimeout(timeout);
  }
}

function makeNative() {
  return {
    headers: {},
    content: {
      messages: [],
      model: 'test-model',
    },
  };
}

function sparseArray() {
  const values = new Array(2);
  values[1] = 1;
  return values;
}

function unprintableError() {
  const error = new Error('sanitize request guardrail failed');
  Object.defineProperties(error, {
    name: {
      value: 'GetterError',
    },
    message: {
      get() {
        throw new Error('message getter boom');
      },
    },
    toString: {
      value() {
        throw new Error('string conversion boom');
      },
    },
  });
  return error;
}

// ===========================================================================
// LLM lifecycle
// ===========================================================================

describe('LLM lifecycle', () => {
  it('manual llm end preserves ERROR and UNSET and defaults to OK', async () => {
    const events = [];
    registerSubscriber('manual_llm_status', (event) => events.push(event));
    try {
      for (const status of ['OK', 'ERROR', 'UNSET']) {
        const failed = status === 'ERROR';
        const name = `manual_llm_${status}`;
        const metadata = { request_id: 'request-123' };
        if (status === 'UNSET') {
          metadata['otel.status_code'] = 'UNSET';
        }
        if (failed) {
          Object.assign(metadata, {
            'otel.status_code': 'ERROR',
            'otel.status_description': 'provider timed out',
            'error.type': 'TimeoutError',
          });
        }
        const handle = llmCall(name, makeNative(), null, null, null, {
          'otel.status_description': 'stale at call start',
        });
        llmCallEnd(handle, failed ? null : { text: 'hello' }, null, metadata);
        await flushSubscriberCallbacks();
        const end = events.find((event) => event.name === name && event.scope_category === 'end');
        assert.ok(end);
        assert.deepEqual(end.metadata, { ...metadata, 'otel.status_code': status });
      }
    } finally {
      deregisterSubscriber('manual_llm_status');
    }
  });

  it('llm call and end', () => {
    const native = makeNative();
    const handle = llmCall('test_llm', native, null, null, null, null, null);
    assert.equal(handle.name, 'test_llm');
    assert.ok(handle.uuid.length > 0);
    llmCallEnd(
      handle,
      {
        choices: [
          {
            text: 'hello',
          },
        ],
      },
      null,
      null,
    );
  });

  it('llm call with attributes', () => {
    const native = makeNative();
    const handle = llmCall('attr_llm', native, null, LLM_ATTR_STATELESS | LLM_ATTR_STREAMING, null, null, null);
    assert.equal(handle.attributes, LLM_ATTR_STATELESS | LLM_ATTR_STREAMING);
    llmCallEnd(handle, {}, null, null);
  });

  it('llm call with parent', () => {
    const scope = pushScope('llm_parent', ScopeType.Agent, null, null);
    const native = makeNative();
    const handle = llmCall('parented_llm', native, scope, null, null, null, null);
    assert.equal(handle.parentUuid, scope.uuid);
    llmCallEnd(handle, {}, null, null);
    popScope(scope);
  });

  it('llm call with data/metadata', () => {
    const native = makeNative();
    const handle = llmCall(
      'data_llm',
      native,
      null,
      null,
      {
        info: 'llm_test',
      },
      {
        version: '2.0',
      },
      null,
    );
    llmCallEnd(
      handle,
      {},
      {
        tokens: 100,
      },
      null,
    );
  });

  it('llm call generates events', async () => {
    const events = [];
    registerSubscriber('node_llm_evt_sub', (e) => events.push(e));
    try {
      const native = makeNative();
      const handle = llmCall('evt_llm', native, null, null, null, null, null);
      llmCallEnd(handle, {}, null, null);
      await flushSubscribers();
      assert.ok(events.length >= 2, 'Expected at least 2 events');
    } finally {
      deregisterSubscriber('node_llm_evt_sub');
    }
  });
});

// ===========================================================================
// LLM execute
// ===========================================================================

describe('LLM execute', () => {
  it('runs LLM entry points on a small worker stack', () => {
    // Isolate native stack overflows from the test runner. V8 needs more
    // startup stack than Python, so use a 512 KiB worker stack here. This limits
    // bridge construction on the JavaScript thread; native polling runs on Tokio
    // threads and has separate coverage in api/llm_stack_tests.rs.
    const workerSource = String.raw`
      const { writeSync } = require('node:fs');
      const stage = value => writeSync(2, 'small-stack worker: ' + value + '\n');
      stage('JavaScript startup');
      const assert = require('node:assert/strict');
      const { parentPort } = require('node:worker_threads');
      const lib = require(${JSON.stringify(path.join(nodeDir, 'dist', 'index.js'))});
      stage('addon loaded');
      const request = () => ({ headers: {}, content: { messages: [], model: 'test-model' } });

      async function main() {
        stage('register request intercept');
        lib.registerLlmRequestIntercept('small-stack-intercept', 1, false, ({ request, annotated }) => {
          request.content.intercepted = true;
          return { request, annotated, pendingMarks: [{ name: 'small-stack-mark' }] };
        });
        try {
          stage('request interception');
          const intercepted = await lib.llmRequestIntercepts('small-stack-request', request());
          assert.equal(intercepted.request.content.intercepted, true);
          assert.equal(intercepted.pendingMarks[0].name, 'small-stack-mark');
          stage('synchronous execution');
          assert.deepEqual(
            await lib.llmCallExecute('small-stack-sync', request(), value => ({ ok: value.content.intercepted })),
            { ok: true },
          );
          stage('asynchronous execution');
          assert.deepEqual(
            await lib.llmCallExecuteAsync('small-stack-async', request(), async value => {
              await Promise.resolve();
              return { ok: value.content.intercepted };
            }),
            { ok: true },
          );
          stage('stream execution');
          const stream = await lib.llmStreamCallExecute('small-stack-stream', request(), async function* (intercepted) {
            assert.equal(intercepted.content.intercepted, true);
            yield { token: 'hello' };
            yield { token: 'world' };
          });
          stage('stream polling');
          assert.deepEqual(await stream.next(), { token: 'hello' });
          assert.deepEqual(await stream.next(), { token: 'world' });
          assert.equal(await stream.next(), null);
          stage('stream close');
          await stream.close();
        } finally {
          stage('deregister request intercept');
          lib.deregisterLlmRequestIntercept('small-stack-intercept');
        }
      }
      main().then(
        () => { stage('completed'); parentPort.postMessage('done'); },
        error => { console.error(error); process.exitCode = 1; },
      );
    `;
    const script = `
      const assert = require('node:assert/strict');
      const { Worker } = require('node:worker_threads');
      const worker = new Worker(${JSON.stringify(workerSource)}, {
        eval: true,
        resourceLimits: { stackSizeMb: 0.5 },
      });
      let result;
      worker.once('message', value => { result = value; });
      worker.once('error', error => { throw error; });
      worker.once('exit', code => {
        assert.equal(code, 0);
        assert.equal(result, 'done');
      });
    `;
    // Exercise startup and teardown repeatedly: native lifetime races can pass
    // one isolated invocation even when the worker lifecycle is unsafe.
    for (let iteration = 0; iteration < 20; iteration += 1) {
      execFileSync(process.execPath, ['--eval', script], { timeout: 30_000, stdio: 'pipe' });
    }
  });

  it('basic execute', async () => {
    const native = makeNative();
    const result = await llmCallExecute(
      'exec_llm',
      native,
      (n) => ({
        response: 'hello from llm',
      }),
      null,
      null,
      null,
      null,
      null,
    );
    assert.deepEqual(result, {
      response: 'hello from llm',
    });
  });

  it('treats implicit undefined llm results as null', async () => {
    const result = await llmCallExecute(
      'exec_llm_undefined',
      makeNative(),
      () => undefined,
      null,
      null,
      null,
      null,
      null,
    );
    assert.equal(result, null);
  });

  it('sync execute rejects thrown callbacks without terminating Node', async () => {
    await assert.rejects(
      () =>
        llmCallExecute('exec_llm_throw', makeNative(), () => {
          throw new Error('sync llm callback failed');
        }),
      /sync llm callback failed/,
    );

    const result = await llmCallExecute('exec_llm_after_throw', makeNative(), () => ({
      ok: true,
    }));
    assert.deepEqual(result, {
      ok: true,
    });
  });

  it('sync and async execute reject invalid JSON results without terminating Node', async () => {
    const cases = [
      ['sync_bigint', () => llmCallExecute('exec_llm_bigint', makeNative(), () => ({ value: 1n }))],
      ['async_bigint', () => llmCallExecuteAsync('exec_async_llm_bigint', makeNative(), async () => 1n)],
      ['sync_sparse_array', () => llmCallExecute('exec_llm_sparse_array', makeNative(), sparseArray)],
      [
        'async_sparse_array',
        () => llmCallExecuteAsync('exec_async_llm_sparse_array', makeNative(), async () => sparseArray()),
      ],
    ];

    for (const [kind, execute] of cases) {
      await assert.rejects(execute, /bigint|undefined|json/i);
      const result = await llmCallExecute(`exec_llm_after_${kind}`, makeNative(), () => ({
        ok: true,
      }));
      assert.deepEqual(result, {
        ok: true,
      });
    }
  });

  it('execute records OTEL status metadata on end events', async () => {
    const events = [];
    registerSubscriber('node_llm_status_metadata_sub', (e) => events.push(e));
    try {
      const result = await llmCallExecute(
        'exec_status_ok_llm',
        makeNative(),
        () => ({
          response: 'ok',
        }),
        null,
        null,
        null,
        {
          caller: 'node-llm',
        },
        null,
      );
      assert.deepEqual(result, {
        response: 'ok',
      });

      const unprintable = unprintableError();
      await assert.rejects(
        () =>
          llmCallExecute(
            'exec_status_error_llm',
            makeNative(),
            () => {
              throw unprintable;
            },
            null,
            null,
            null,
            {
              caller: 'node-llm-error',
            },
            null,
          ),
        (error) => error === unprintable,
      );

      await flushSubscribers();
      const okEnd = events.find(
        (e) =>
          e.name === 'exec_status_ok_llm' && e.kind === 'scope' && e.category === 'llm' && e.scope_category === 'end',
      );
      const errorEnd = events.find(
        (e) =>
          e.name === 'exec_status_error_llm' &&
          e.kind === 'scope' &&
          e.category === 'llm' &&
          e.scope_category === 'end',
      );
      assert.ok(okEnd, 'expected successful llm end event');
      assert.equal(okEnd.metadata.caller, 'node-llm');
      assert.equal(okEnd.metadata['otel.status_code'], 'OK');
      assert.ok(errorEnd, 'expected failed llm end event');
      assert.equal(errorEnd.metadata.caller, 'node-llm-error');
      assert.equal(errorEnd.metadata['otel.status_code'], 'ERROR');
      assert.equal(errorEnd.metadata['otel.status_description'], 'GetterError');
      assert.equal(errorEnd.metadata['error.type'], 'application_error');
      assert.equal(errorEnd.metadata['exception.type'], 'GetterError');
    } finally {
      deregisterSubscriber('node_llm_status_metadata_sub');
    }
  });

  it('async execute awaits Promise-returning callbacks', async () => {
    const result = await llmCallExecuteAsync(
      'exec_async_llm',
      makeNative(),
      async (request) => ({
        response: request.content.model,
      }),
      null,
      LLM_ATTR_STATELESS,
      {
        data: true,
      },
      {
        meta: true,
      },
      'async-model',
    );
    assert.deepEqual(result, {
      response: 'test-model',
    });
  });

  it('async execute surfaces plain string rejections', async () => {
    await assert.rejects(
      () =>
        llmCallExecuteAsync(
          'exec_async_llm_reject',
          makeNative(),
          async () => rejectWith('string llm error'),
          null,
          null,
          null,
          null,
          null,
        ),
      /string llm error/,
    );
  });
});

// ===========================================================================
// LLM codec callback failures
// ===========================================================================

describe('LLM codec callback failures', () => {
  function makeCodecRequest() {
    return {
      headers: {},
      content: { model: 'gpt-4', messages: [{ role: 'user', content: 'hi' }] },
    };
  }

  function passthroughEncode({ original }) {
    return original;
  }

  const decodeFailures = [
    [
      'throws',
      () => {
        throw new Error('decode boom');
      },
      /^decode boom$/,
    ],
    [
      'returns an unsupported value',
      () => ({ messages: [], model: 1n }),
      /unsupported bigint value/,
    ],
    [
      'returns an invalid annotation',
      () => 'not an annotation',
      /JS codec decode callback failed: expected AnnotatedLlmRequest/,
    ],
  ];

  for (const [label, decode, pattern] of decodeFailures) {
    it(`manual llmCall isolates a codecDecode that ${label}`, async () => {
      const events = [];
      const request = makeCodecRequest();
      const original = structuredClone(request);
      clearLastCallbackError();
      registerSubscriber('manual_codec_failure_sub', (event) => events.push(event));
      try {
        const handle = llmCall(
          'manual_codec_failure',
          request,
          null,
          null,
          null,
          null,
          'gpt-4',
          null,
          decode,
          passthroughEncode,
        );
        llmCallEnd(handle, {});
        await flushSubscribers();
        assert.match(getLastCallbackError() ?? '', pattern);
        const start = events.find((event) => event.name === 'manual_codec_failure' && event.scope_category === 'start');
        assert.deepEqual(start.data, original);
        assert.equal(start.category_profile.annotated_request, undefined);
        const end = events.find((event) => event.name === 'manual_codec_failure' && event.scope_category === 'end');
        assert.notEqual(end, undefined);
        assert.deepEqual(request, original);
      } finally {
        deregisterSubscriber('manual_codec_failure_sub');
      }
    });
  }

  it('llmCallExecute rejects a throwing codecDecode without terminating Node', async () => {
    const thrown = new Error('execute decode boom');
    await assert.rejects(
      () =>
        llmCallExecute(
          'exec_codec_decode_throw',
          makeCodecRequest(),
          () => ({ ok: true }),
          null,
          null,
          null,
          null,
          null,
          () => {
            throw thrown;
          },
          passthroughEncode,
        ),
      (error) => error === thrown,
    );
    const result = await llmCallExecute('exec_codec_after_decode_throw', makeCodecRequest(), () => ({
      ok: true,
    }));
    assert.deepEqual(result, { ok: true });
  });

  it('llmCallExecute rejects a throwing codecEncode without terminating Node', async () => {
    const codec = new lib.OpenAIChatCodec();
    const thrown = new Error('execute encode boom');
    await assert.rejects(
      () =>
        llmCallExecute(
          'exec_codec_encode_throw',
          makeCodecRequest(),
          () => ({ ok: true }),
          null,
          null,
          null,
          null,
          null,
          codec.decode.bind(codec),
          () => {
            throw thrown;
          },
        ),
      (error) => error === thrown,
    );
  });

  it('llmCallExecute isolates a throwing responseCodecDecode', async () => {
    const events = [];
    clearLastCallbackError();
    registerSubscriber('exec_response_codec_throw_sub', (event) => events.push(event));
    try {
      const result = await llmCallExecute(
        'exec_response_codec_throw',
        makeCodecRequest(),
        () => ({ ok: true }),
        null,
        null,
        null,
        null,
        null,
        null,
        null,
        () => {
          throw new Error('response decode boom');
        },
      );
      assert.deepEqual(result, { ok: true });
      await flushSubscribers();
      assert.match(getLastCallbackError() ?? '', /^response decode boom$/);
      const end = events.find((event) => event.name === 'exec_response_codec_throw' && event.scope_category === 'end');
      assert.equal(end.category_profile.annotated_response, undefined);
    } finally {
      deregisterSubscriber('exec_response_codec_throw_sub');
    }
  });
});

// ===========================================================================
// LLM guardrails
// ===========================================================================

describe('LLM guardrails', () => {
  for (const sanitize of [false, true]) {
    it(`manual request codecs annotate telemetry with sanitization ${sanitize ? 'enabled' : 'disabled'}`, async () => {
      const events = [];
      const codec = new lib.OpenAIChatCodec();
      const request = {
        headers: { Authorization: 'Bearer secret' },
        content: { model: 'test-model', messages: [{ role: 'user', content: 'private' }] },
      };
      const original = structuredClone(request);
      registerSubscriber('manual_codec_subscriber', (event) => events.push(event));
      registerLlmRequestIntercept('manual_codec_intercept', 1, false, () => {
        assert.fail('Manual calls must not run request intercepts');
      });
      if (sanitize) {
        registerLlmSanitizeRequestGuardrail('manual_codec_sanitizer', 1, (request, context) => {
          assert.deepEqual(context.codec, { kind: 'opaque' });
          const resolved = context.resolveCodec();
          assert.notEqual(resolved, null);
          const annotated = resolved.decode(request);
          annotated.messages = [{ role: 'user', content: 'redacted' }];
          return resolved.encode(annotated, request);
        });
      }
      try {
        const handle = llmCall(
          'manual_codec',
          request,
          null,
          null,
          null,
          null,
          null,
          null,
          codec.decode.bind(codec),
          ({ annotated, original }) => codec.encode(annotated, original),
        );
        llmCallEnd(handle, {});
        await flushSubscribers();
        const start = events.find((event) => event.name === 'manual_codec' && event.scope_category === 'start');
        const expected = sanitize ? 'redacted' : 'private';
        assert.equal(start.data.content.messages[0].content, expected);
        assert.deepEqual(start.data.headers, {});
        assert.equal(start.category_profile.annotated_request.messages[0].content, expected);
        assert.deepEqual(request, original);
      } finally {
        if (sanitize) deregisterLlmSanitizeRequestGuardrail('manual_codec_sanitizer');
        deregisterLlmRequestIntercept('manual_codec_intercept');
        deregisterSubscriber('manual_codec_subscriber');
      }
    });
  }

  it('contextual sanitizers receive payload first and codec context second', async () => {
    const events = [];
    let requestContextChecked = false;
    let responseContextChecked = false;
    registerSubscriber('node_contextual_llm_sanitize_events', (event) => events.push(event));
    registerLlmSanitizeRequestGuardrail('node_contextual_llm_sanitize_request', 10, (request, context) => {
      assert.deepEqual(context.codec, { kind: 'none' });
      assert.equal(context.resolveCodec(), null);
      requestContextChecked = true;
      return {
        ...request,
        headers: { ...request.headers, 'X-Contextual-Sanitized': 'request' },
      };
    });
    registerLlmSanitizeResponseGuardrail('node_contextual_llm_sanitize_response', 10, (response, context) => {
      assert.deepEqual(context.codec, { kind: 'none' });
      assert.equal(context.resolveCodec(), null);
      responseContextChecked = true;
      return { ...response, contextualSanitized: true };
    });

    try {
      const result = await llmCallExecute('contextual_sanitize_llm', makeNative(), () => ({ ok: true }));
      assert.deepEqual(result, { ok: true });
      await flushSubscribers();
      assert.equal(requestContextChecked, true);
      assert.equal(responseContextChecked, true);
      const start = events.find(
        (event) => event.name === 'contextual_sanitize_llm' && event.scope_category === 'start',
      );
      const end = events.find((event) => event.name === 'contextual_sanitize_llm' && event.scope_category === 'end');
      assert.equal(start.data.headers['X-Contextual-Sanitized'], 'request');
      assert.equal(end.data.contextualSanitized, true);
    } finally {
      deregisterLlmSanitizeRequestGuardrail('node_contextual_llm_sanitize_request');
      deregisterLlmSanitizeResponseGuardrail('node_contextual_llm_sanitize_response');
      deregisterSubscriber('node_contextual_llm_sanitize_events');
    }
  });

  it('rejects incomplete request codec callback pairs', () => {
    const decode = (request) => request;
    const encode = ({ annotated }) => annotated;

    for (const callbacks of [
      [decode, null],
      [null, encode],
    ]) {
      assert.throws(
        () => llmCall('partial_codec_manual', makeNative(), null, null, null, null, null, null, ...callbacks),
        /codecDecode and codecEncode must be provided together/,
      );
    }

    assert.throws(
      () => llmCallExecute('partial_codec_execute', makeNative(), () => ({}), null, null, null, null, null, decode),
      /codecDecode and codecEncode must be provided together/,
    );
    assert.throws(
      () =>
        llmCallExecuteAsync(
          'partial_codec_execute_async',
          makeNative(),
          async () => ({}),
          null,
          null,
          null,
          null,
          null,
          null,
          encode,
        ),
      /codecDecode and codecEncode must be provided together/,
    );
    assert.throws(
      () =>
        llmStreamCallExecute(
          'partial_codec_stream',
          makeNative(),
          () => {},
          null,
          null,
          null,
          null,
          null,
          null,
          null,
          decode,
        ),
      /codecDecode and codecEncode must be provided together/,
    );
  });

  it('resolved sanitizer codecs expose directional operations', async () => {
    const codec = new lib.OpenAIChatCodec();
    let requestDecoded = false;
    let responseDecoded = false;
    registerLlmSanitizeRequestGuardrail('node_resolved_llm_request_codec', 10, (request, context) => {
      assert.deepEqual(context.codec, { kind: 'opaque' });
      const resolved = context.resolveCodec();
      assert.notEqual(resolved, null);
      const annotated = resolved.decode(request);
      requestDecoded = annotated.model === 'test-model';
      return resolved.encode(annotated, request);
    });
    registerLlmSanitizeResponseGuardrail('node_resolved_llm_response_codec', 10, (response, context) => {
      assert.deepEqual(context.codec, { kind: 'opaque' });
      const resolved = context.resolveCodec();
      assert.notEqual(resolved, null);
      const annotated = resolved.decodeResponse(response);
      responseDecoded = annotated.model === 'test-model';
      return response;
    });

    try {
      const response = {
        id: 'chatcmpl-test',
        model: 'test-model',
        choices: [
          {
            index: 0,
            message: { role: 'assistant', content: 'ok' },
            finish_reason: 'stop',
          },
        ],
      };
      const result = await llmCallExecute(
        'resolved_sanitizer_codec_llm',
        makeNative(),
        () => response,
        null,
        null,
        null,
        null,
        null,
        codec.decode.bind(codec),
        ({ annotated, original }) => codec.encode(annotated, original),
        codec.decodeResponse.bind(codec),
      );
      await flushSubscribers();
      assert.deepEqual(result, response);
      assert.equal(requestDecoded, true);
      assert.equal(responseDecoded, true);
    } finally {
      deregisterLlmSanitizeRequestGuardrail('node_resolved_llm_request_codec');
      deregisterLlmSanitizeResponseGuardrail('node_resolved_llm_response_codec');
    }
  });

  it('resolved sanitizer codecs reject BigInt responses with a TypeError', async () => {
    const codec = new lib.OpenAIChatCodec();
    let rejection;
    registerLlmSanitizeResponseGuardrail('node_resolved_llm_response_codec_bigint', 10, (response, context) => {
      const resolved = context.resolveCodec();
      assert.notEqual(resolved, null);
      try {
        resolved.decodeResponse({ ...response, usage: { prompt_tokens: 1n } });
      } catch (error) {
        rejection = error;
      }
      return response;
    });

    try {
      const response = {
        id: 'chatcmpl-test',
        model: 'test-model',
        choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }],
      };
      await llmCallExecute(
        'resolved_sanitizer_codec_bigint_llm',
        makeNative(),
        () => response,
        null,
        null,
        null,
        null,
        null,
        codec.decode.bind(codec),
        ({ annotated, original }) => codec.encode(annotated, original),
        codec.decodeResponse.bind(codec),
      );
      await flushSubscribers();
      assert.ok(rejection instanceof TypeError, `expected a TypeError, got ${rejection}`);
      assert.match(rejection.message, /BigInt cannot be represented as JSON/);
    } finally {
      deregisterLlmSanitizeResponseGuardrail('node_resolved_llm_response_codec_bigint');
    }
  });

  it('streaming sanitizers resolve codecs only during callbacks and can omit the final payload', async () => {
    const codec = new lib.OpenAIChatCodec();
    const events = [];
    let requestCodecUsed = false;
    let responseCodecUsed = false;
    registerSubscriber('node_streaming_codec_sanitize_events', (event) => events.push(event));
    registerLlmSanitizeRequestGuardrail('node_streaming_request_codec', 10, (request, context) => {
      const resolved = context.resolveCodec();
      assert.notEqual(resolved, null);
      const annotated = resolved.decode(request);
      requestCodecUsed = true;
      return resolved.encode(annotated, request);
    });
    registerLlmSanitizeResponseGuardrail('node_streaming_response_codec', 10, (response, context) => {
      const resolved = context.resolveCodec();
      assert.notEqual(resolved, null);
      resolved.decodeResponse(response);
      responseCodecUsed = true;
      return null;
    });

    const response = {
      id: 'chatcmpl-stream',
      model: 'test-model',
      choices: [{ index: 0, message: { role: 'assistant', content: 'secret' }, finish_reason: 'stop' }],
    };
    try {
      const stream = await llmStreamCallExecute(
        'streaming_resolved_sanitizer_codec',
        makeNative(),
        async function* () {
          yield { delta: 'secret' };
        },
        null,
        () => response,
        null,
        null,
        null,
        null,
        null,
        codec.decode.bind(codec),
        ({ annotated, original }) => codec.encode(annotated, original),
        codec.decodeResponse.bind(codec),
      );
      assert.deepEqual(await stream.next(), { delta: 'secret' });
      assert.equal(await stream.next(), null);
      await flushSubscriberCallbacks();
      assert.equal(requestCodecUsed, true);
      assert.equal(responseCodecUsed, true);
      const end = events.find(
        (event) => event.name === 'streaming_resolved_sanitizer_codec' && event.scope_category === 'end',
      );
      assert.equal(end.data, null);
      assert.equal(end.category_profile.annotated_response, undefined);
    } finally {
      deregisterLlmSanitizeRequestGuardrail('node_streaming_request_codec');
      deregisterLlmSanitizeResponseGuardrail('node_streaming_response_codec');
      deregisterSubscriber('node_streaming_codec_sanitize_events');
    }
  });

  it('stream response sanitizers preserve the invocation scope across await', async () => {
    const originalStack = lib.currentScopeStack();
    const invocationStack = lib.createScopeStack();
    const unrelatedStack = lib.createScopeStack();
    const observed = [];
    let invocationScope;

    registerLlmSanitizeResponseGuardrail('node_stream_response_scope', 10, async (response) => {
      observed.push(lib.getHandle().uuid);
      await new Promise((resolve) => setImmediate(resolve));
      observed.push(lib.getHandle().uuid);
      return response;
    });
    try {
      const execution = lib.withScopeStack(invocationStack, () => {
        invocationScope = lib.pushScope('stream-response-scope', lib.ScopeType.Agent);
        return llmStreamCallExecute(
          'stream_response_scope',
          makeNative(),
          async function* () {
            yield { token: 'done' };
          },
          null,
          () => ({ done: true }),
          null,
          null,
          null,
          null,
          null,
          null,
          null,
          null,
        );
      });
      lib.setThreadScopeStack(unrelatedStack);
      const stream = await execution;
      assert.deepEqual(await stream.next(), { token: 'done' });
      assert.equal(await stream.next(), null);
      await flushSubscribers();
      assert.deepEqual(observed, [invocationScope.uuid, invocationScope.uuid]);
    } finally {
      lib.withScopeStack(invocationStack, () => lib.popScope(invocationScope));
      lib.setThreadScopeStack(originalStack);
      deregisterLlmSanitizeResponseGuardrail('node_stream_response_scope');
    }
  });

  it('stream response sanitizers can flush subscribers without deadlocking', async () => {
    let responseFlushed = false;
    registerSubscriber('node_stream_flush_subscriber', () => {});
    registerLlmSanitizeResponseGuardrail('node_stream_flush_response', 10, async (response) => {
      await flushSubscribers();
      responseFlushed = true;
      return response;
    });
    try {
      const stream = await llmStreamCallExecute(
        'node_stream_flush',
        makeNative(),
        async function* () {
          yield { delta: 'ok' };
        },
        null,
        () => ({ response: 'ok' }),
        null,
        null,
        null,
        null,
        null,
      );
      assert.deepEqual(await stream.next(), { delta: 'ok' });
      assert.equal(
        await assertCompletesWithin(stream.next(), 'stream finalization deadlocked inside an async sanitizer'),
        null,
      );
      await flushSubscribers();
    } finally {
      deregisterLlmSanitizeResponseGuardrail('node_stream_flush_response');
      deregisterSubscriber('node_stream_flush_subscriber');
    }
    assert.equal(responseFlushed, true);
  });

  it('releases custom stream codec references safely after early garbage collection', () => {
    const modulePath = path.join(nodeDir, 'dist', 'index.js');
    const script = `
      import { createRequire } from 'node:module';
      import { setImmediate, setTimeout } from 'node:timers/promises';
      const require = createRequire(${JSON.stringify(path.join(nodeDir, 'package.json'))});
      const lib = require(${JSON.stringify(modulePath)});
      const codec = new lib.OpenAIChatCodec();
      let ended = false;
      lib.registerSubscriber('early_drop_custom_codec_stream_events', (event) => {
        if (
          event.name === 'early_drop_custom_codec_stream' &&
          event.scope_category === 'end'
        ) {
          ended = true;
        }
      });
      let stream = await lib.llmStreamCallExecute(
        'early_drop_custom_codec_stream',
        {
          headers: {},
          content: { model: 'test-model', messages: [] },
        },
        async function* () {
          await setTimeout(25);
        },
        null,
        () => ({ model: 'test-model', choices: [] }),
        null,
        null,
        null,
        null,
        null,
        codec.decode.bind(codec),
        ({ annotated, original }) => codec.encode(annotated, original),
        codec.decodeResponse.bind(codec),
      );
      const weak = new WeakRef(stream);
      stream = null;
      let collected = false;
      const collectionDeadline = performance.now() + 10_000;
      while (!collected && performance.now() < collectionDeadline) {
        // A WeakRef read keeps its referent alive until the end of the turn.
        await setTimeout(10);
        global.gc();
        await setImmediate();
        collected = weak.deref() === undefined;
      }
      if (!collected) {
        throw new Error('unfinished custom-codec stream was not garbage collected');
      }
      // Native cleanup and subscriber delivery can outlive collection of the handle.
      const cleanupDeadline = performance.now() + 10_000;
      while (!ended && performance.now() < cleanupDeadline) {
        await setTimeout(10);
      }
      if (!ended) {
        throw new Error('early-dropped custom-codec stream did not finish cleanup');
      }
      lib.deregisterSubscriber('early_drop_custom_codec_stream_events');
      await setImmediate();
    `;
    execFileSync(process.execPath, ['--expose-gc', '--input-type=module', '--eval', script], {
      stdio: 'inherit',
      timeout: 30_000,
    });
  });

  it('sanitize request guardrail', () => {
    registerLlmSanitizeRequestGuardrail('node_llm_san_req', 10, (request) => {
      request.extra = 'sanitized';
      return request;
    });
    deregisterLlmSanitizeRequestGuardrail('node_llm_san_req');
  });

  it('manual async sanitizers can flush subscribers without deadlocking', async () => {
    let requestFlushed = false;
    let responseFlushed = false;
    registerSubscriber('node_manual_flush_subscriber', () => {});
    registerLlmSanitizeRequestGuardrail('node_manual_flush_request', 10, async (request) => {
      await flushSubscribers();
      requestFlushed = true;
      return request;
    });
    registerLlmSanitizeResponseGuardrail('node_manual_flush_response', 10, async (response) => {
      await flushSubscribers();
      responseFlushed = true;
      return response;
    });
    try {
      const handle = llmCall('node_manual_flush', makeNative());
      llmCallEnd(handle, { response: 'ok' });
      await assertCompletesWithin(flushSubscribers(), 'flushSubscribers deadlocked inside an async sanitizer');
    } finally {
      deregisterLlmSanitizeRequestGuardrail('node_manual_flush_request');
      deregisterLlmSanitizeResponseGuardrail('node_manual_flush_response');
      deregisterSubscriber('node_manual_flush_subscriber');
    }
    assert.equal(requestFlushed, true);
    assert.equal(responseFlushed, true);
  });

  it('sanitize request guardrail rewrites start event payload', async () => {
    const events = [];
    registerSubscriber('node_llm_san_req_evt', (e) => events.push(e));
    registerLlmSanitizeRequestGuardrail('node_llm_san_req_evt_guard', 10, (request) => {
      request.headers = {
        ...request.headers,
        'X-Sanitized': 'yes',
      };
      return request;
    });

    try {
      const result = await llmCallExecute(
        'san_req_evt_llm',
        makeNative(),
        (request) => ({
          model: request.content.model,
        }),
        null,
        null,
        null,
        null,
        null,
      );
      assert.deepEqual(result, {
        model: 'test-model',
      });
      await flushSubscribers();
      const start = events.find(
        (e) =>
          e.name === 'san_req_evt_llm' && e.kind === 'scope' && e.category === 'llm' && e.scope_category === 'start',
      );
      assert.deepEqual(start.data, {
        headers: {
          'X-Sanitized': 'yes',
        },
        content: {
          messages: [],
          model: 'test-model',
        },
      });
    } finally {
      deregisterLlmSanitizeRequestGuardrail('node_llm_san_req_evt_guard');
      deregisterSubscriber('node_llm_san_req_evt');
    }
  });

  it('sanitize request guardrail can omit the observability payload', async () => {
    registerLlmSanitizeRequestGuardrail('node_llm_san_req_bad', 10, () => null);
    try {
      const result = await llmCallExecute(
        'san_req_bad_llm',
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
    } finally {
      deregisterLlmSanitizeRequestGuardrail('node_llm_san_req_bad');
    }
  });

  it('sanitize request guardrail failures omit the payload and remain usable', async () => {
    const events = [];
    clearLastCallbackError();
    registerSubscriber('node_llm_san_req_throw_sub', (event) => events.push(event));
    registerLlmSanitizeRequestGuardrail('node_llm_san_req_throw', 10, () => {
      throw unprintableError();
    });
    try {
      const request = makeNative();
      await llmCallExecute('llm_san_req_throw', request, () => ({ ok: true }), null, null, null, null, null);
      await flushSubscribers();
      const start = events.find(
        (event) =>
          event.name === 'llm_san_req_throw' &&
          event.kind === 'scope' &&
          event.category === 'llm' &&
          event.scope_category === 'start',
      );
      assert.equal(start.data, null);
      assert.equal(getLastCallbackError(), 'GetterError');

      deregisterLlmSanitizeRequestGuardrail('node_llm_san_req_throw');
      const result = await llmCallExecute(
        'llm_after_san_req_throw',
        makeNative(),
        () => ({ ok: true }),
        null,
        null,
        null,
        null,
        null,
      );
      assert.deepEqual(result, { ok: true });
    } finally {
      deregisterLlmSanitizeRequestGuardrail('node_llm_san_req_throw');
      deregisterSubscriber('node_llm_san_req_throw_sub');
      clearLastCallbackError();
    }
  });

  it('conditional guardrail rejects non-string return values', async () => {
    registerLlmConditionalExecutionGuardrail('node_llm_cond_non_string', 10, () => ({
      blocked: true,
    }));
    try {
      await assert.rejects(
        () =>
          llmCallExecute(
            'llm_cond_non_string',
            makeNative(),
            () => ({
              ok: true,
            }),
            null,
            null,
            null,
            null,
            null,
          ),
        /expected string or null/i,
      );
    } finally {
      deregisterLlmConditionalExecutionGuardrail('node_llm_cond_non_string');
    }
  });

  it('sanitize response guardrail', () => {
    registerLlmSanitizeResponseGuardrail('node_llm_san_resp', 10, (response) => {
      response.sanitized = true;
      return response;
    });
    deregisterLlmSanitizeResponseGuardrail('node_llm_san_resp');
  });

  it('sanitize response guardrail rewrites end event payload', async () => {
    const events = [];
    registerSubscriber('node_llm_san_resp_evt', (e) => events.push(e));
    registerLlmSanitizeResponseGuardrail('node_llm_san_resp_evt_guard', 10, (response) => {
      response.sanitized = true;
      return response;
    });

    try {
      const result = await llmCallExecute(
        'san_resp_evt_llm',
        makeNative(),
        () => ({
          ok: true,
        }),
        null,
        null,
        null,
        null,
        null,
      );
      assert.deepEqual(result, {
        ok: true,
      });
      await flushSubscribers();
      const end = events.find(
        (e) =>
          e.name === 'san_resp_evt_llm' && e.kind === 'scope' && e.category === 'llm' && e.scope_category === 'end',
      );
      assert.deepEqual(end.data, {
        ok: true,
        sanitized: true,
      });
    } finally {
      deregisterLlmSanitizeResponseGuardrail('node_llm_san_resp_evt_guard');
      deregisterSubscriber('node_llm_san_resp_evt');
    }
  });

  it('sanitize response guardrail failures omit the payload and remain usable', async () => {
    const events = [];
    clearLastCallbackError();
    registerSubscriber('node_llm_san_resp_throw_sub', (event) => events.push(event));
    registerLlmSanitizeResponseGuardrail('node_llm_san_resp_throw', 10, () => {
      throw new Error('response sanitizer boom');
    });
    try {
      const response = { ok: true };
      await llmCallExecute('llm_san_resp_throw', makeNative(), () => response, null, null, null, null, null);
      await flushSubscribers();
      const end = events.find(
        (event) =>
          event.name === 'llm_san_resp_throw' &&
          event.kind === 'scope' &&
          event.category === 'llm' &&
          event.scope_category === 'end',
      );
      assert.equal(end.data, null);
      assert.match(getLastCallbackError() ?? '', /response sanitizer boom/i);

      deregisterLlmSanitizeResponseGuardrail('node_llm_san_resp_throw');
      const result = await llmCallExecute(
        'llm_after_san_resp_throw',
        makeNative(),
        () => ({ ok: true }),
        null,
        null,
        null,
        null,
        null,
      );
      assert.deepEqual(result, { ok: true });
    } finally {
      deregisterLlmSanitizeResponseGuardrail('node_llm_san_resp_throw');
      deregisterSubscriber('node_llm_san_resp_throw_sub');
      clearLastCallbackError();
    }
  });

  it('conditional guardrail (allow)', () => {
    registerLlmConditionalExecutionGuardrail('node_llm_cond', 10, (request) => null);
    deregisterLlmConditionalExecutionGuardrail('node_llm_cond');
  });

  it('conditional guardrail awaits a Promise result', async () => {
    registerLlmConditionalExecutionGuardrail('node_llm_cond_promise', 10, async () => {
      await new Promise((resolve) => setImmediate(resolve));
      return null;
    });
    try {
      const result = await llmCallExecute(
        'llm_cond_promise',
        makeNative(),
        () => ({ ok: true }),
        null,
        null,
        null,
        null,
        null,
      );
      assert.deepEqual(result, { ok: true });
    } finally {
      deregisterLlmConditionalExecutionGuardrail('node_llm_cond_promise');
    }
  });

  it('conditional guardrail treats implicit undefined as allow', async () => {
    registerLlmConditionalExecutionGuardrail('node_llm_cond_undefined', 10, () => undefined);
    try {
      const result = await llmCallExecute(
        'llm_cond_undefined',
        makeNative(),
        () => ({
          ok: true,
        }),
        null,
        null,
        null,
        null,
        null,
      );
      assert.deepEqual(result, {
        ok: true,
      });
    } finally {
      deregisterLlmConditionalExecutionGuardrail('node_llm_cond_undefined');
    }
  });

  it('conditional guardrail throws a catchable error without terminating Node', async () => {
    registerLlmConditionalExecutionGuardrail('node_llm_cond_throw', 10, () => {
      throw new Error('llm guardrail boom');
    });
    try {
      await assert.rejects(
        () =>
          llmCallExecute('llm_cond_throw', makeNative(), () => ({ should_not: 'run' }), null, null, null, null, null),
        /llm guardrail boom/i,
      );
      deregisterLlmConditionalExecutionGuardrail('node_llm_cond_throw');

      const result = await llmCallExecute(
        'llm_after_guardrail_throw',
        makeNative(),
        () => ({ ok: true }),
        null,
        null,
        null,
        null,
        null,
      );
      assert.deepEqual(result, { ok: true });
    } finally {
      deregisterLlmConditionalExecutionGuardrail('node_llm_cond_throw');
    }
  });

  it('conditional guardrail (block)', () => {
    registerLlmConditionalExecutionGuardrail('node_llm_block', 10, (request) => 'blocked');
    deregisterLlmConditionalExecutionGuardrail('node_llm_block');
  });

  it('duplicate guardrail fails', () => {
    registerLlmSanitizeRequestGuardrail('node_llm_dup_guard', 10, (r) => r);
    assert.throws(() => registerLlmSanitizeRequestGuardrail('node_llm_dup_guard', 20, (r) => r));
    deregisterLlmSanitizeRequestGuardrail('node_llm_dup_guard');
  });
});

// ===========================================================================
// LLM intercepts
// ===========================================================================

describe('LLM intercepts', () => {
  it('pre-event callbacks preserve exact imported W3C trace context', async () => {
    const rootUuid = '018f13f0-7c1a-7a80-8000-000000000721';
    const parentUuid = '018f13f0-7c1a-7a80-8000-000000000722';
    const traceparent = '00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-00';
    const stack = lib.createScopeStackFromPropagation({
      version: 1,
      rootUuid,
      parentUuid,
      traceparent,
      tracestate: 'vendor=value',
    });
    const observed = [];
    const capture = (label) => {
      const context = lib.capturePropagationContext();
      observed.push([
        label,
        context.parentUuid,
        context.rootUuid,
        context.traceparent,
        context.tracestate,
        lib.captureTraceparent(),
      ]);
    };
    registerLlmConditionalExecutionGuardrail('node_llm_imported_w3c_conditional', 10, () => {
      capture('conditional');
      return null;
    });
    registerLlmRequestIntercept('node_llm_imported_w3c_request', 10, false, ({ request, annotated }) => {
      capture('request');
      return { request, annotated };
    });
    try {
      await lib.withScopeStack(stack, () =>
        llmCallExecuteAsync(
          'node_llm_imported_w3c_pre_event',
          makeNative(),
          async () => ({}),
          null,
          null,
          null,
          null,
          null,
        ),
      );
    } finally {
      deregisterLlmRequestIntercept('node_llm_imported_w3c_request');
      deregisterLlmConditionalExecutionGuardrail('node_llm_imported_w3c_conditional');
    }
    assert.deepEqual(observed, [
      ['conditional', parentUuid, rootUuid, traceparent, 'vendor=value', traceparent],
      ['request', parentUuid, rootUuid, traceparent, 'vendor=value', traceparent],
    ]);
  });

  it('execution callbacks preserve the managed propagation parent across await', async () => {
    const events = [];
    const observed = [];
    const explicitRoot = '018f13f0-7c1a-7a80-8000-000000000799';
    registerSubscriber('node_llm_exec_propagation_parent', (event) => events.push(event));
    registerLlmExecutionIntercept('node_llm_exec_propagation_parent', 10, async (request, _context, next) => {
      const before = lib.capturePropagationContext();
      const rooted = lib.capturePropagationContextWithRoot(explicitRoot);
      assert.equal(rooted.rootUuid, explicitRoot);
      assert.equal(rooted.parentUuid, before.parentUuid);
      assert.equal(rooted.traceparent, undefined);
      assert.equal(rooted.tracestate, undefined);
      observed.push([
        'intercept-before',
        before.parentUuid,
        before.rootUuid,
        lib.captureTraceparent(),
        lib.captureRootlessPropagationContext().traceparent,
      ]);
      await new Promise((resolve) => setImmediate(resolve));
      const after = lib.capturePropagationContext();
      observed.push([
        'intercept-after',
        after.parentUuid,
        after.rootUuid,
        lib.captureTraceparent(),
        lib.captureRootlessPropagationContext().traceparent,
      ]);
      return next(request);
    });
    try {
      const result = await llmCallExecuteAsync(
        'propagation_parent_llm',
        makeNative(),
        async () => {
          const before = lib.capturePropagationContext();
          observed.push([
            'provider-before',
            before.parentUuid,
            before.rootUuid,
            lib.captureTraceparent(),
            lib.captureRootlessPropagationContext().traceparent,
          ]);
          await new Promise((resolve) => setImmediate(resolve));
          const after = lib.capturePropagationContext();
          observed.push([
            'provider-after',
            after.parentUuid,
            after.rootUuid,
            lib.captureTraceparent(),
            lib.captureRootlessPropagationContext().traceparent,
          ]);
          return { ok: true };
        },
        null,
        null,
        null,
        null,
        null,
      );
      assert.deepEqual(result, { ok: true });
      await flushSubscribers();
      const start = events.find(
        (event) =>
          event.name === 'propagation_parent_llm' && event.kind === 'scope' && event.scope_category === 'start',
      );
      assert.ok(start, 'expected managed LLM start event');
      const traceparent = `00-${start.uuid.replaceAll('-', '')}-${start.uuid.replaceAll('-', '').slice(-16)}-01`;
      assert.deepEqual(observed, [
        ['intercept-before', start.uuid, start.uuid, traceparent, undefined],
        ['intercept-after', start.uuid, start.uuid, traceparent, undefined],
        ['provider-before', start.uuid, start.uuid, traceparent, undefined],
        ['provider-after', start.uuid, start.uuid, traceparent, undefined],
      ]);
    } finally {
      deregisterLlmExecutionIntercept('node_llm_exec_propagation_parent');
      deregisterSubscriber('node_llm_exec_propagation_parent');
    }
  });

  it('execution callbacks preserve trace context for a popped parent in the current trace', async () => {
    const current = pushScope('node_llm_current_parent', ScopeType.Custom, null, null);
    const external = pushScope('node_llm_external_parent', ScopeType.Custom, null, null);
    popScope(external);
    const events = [];
    let providerTraceparent;
    let callbackTraceparent;
    registerSubscriber('node_llm_nonlocal_parent', (event) => events.push(event));
    try {
      await llmCallExecuteAsync(
        'node_llm_nonlocal_parent',
        makeNative(),
        async (request) => {
          providerTraceparent = request.headers.traceparent;
          callbackTraceparent = lib.captureTraceparent();
          return { ok: true };
        },
        external,
        null,
        null,
        null,
        null,
      );
      await flushSubscribers();
      const start = events.find(
        (event) =>
          event.name === 'node_llm_nonlocal_parent' && event.kind === 'scope' && event.scope_category === 'start',
      );
      assert.ok(start, 'expected managed LLM start event');
      assert.equal(start.parent_uuid, external.uuid);
      const expected = `00-${current.uuid.replaceAll('-', '')}-${start.uuid.replaceAll('-', '').slice(-16)}-01`;
      assert.equal(providerTraceparent, expected);
      assert.equal(callbackTraceparent, providerTraceparent);
    } finally {
      deregisterSubscriber('node_llm_nonlocal_parent');
      popScope(current);
    }
  });

  it('execution callbacks preserve an imported trace root', async () => {
    const rootUuid = '018f13f0-7c1a-7a80-8000-000000000701';
    const parentUuid = '018f13f0-7c1a-7a80-8000-000000000702';
    const stack = lib.createScopeStackFromPropagation({ version: 1, rootUuid, parentUuid });
    const events = [];
    const observed = [];
    registerSubscriber('node_llm_exec_propagated_trace_root', (event) => events.push(event));
    registerLlmExecutionIntercept('node_llm_exec_propagated_trace_root', 10, async (request, _context, next) => {
      observed.push(lib.captureTraceparent());
      return next(request);
    });
    try {
      await lib.withScopeStack(stack, () =>
        llmCallExecuteAsync(
          'propagated_trace_root_llm',
          makeNative(),
          async () => {
            observed.push(lib.captureTraceparent());
            return { ok: true };
          },
          null,
          null,
          null,
          null,
          null,
        ),
      );
      await flushSubscribers();
      const start = events.find(
        (event) =>
          event.name === 'propagated_trace_root_llm' && event.kind === 'scope' && event.scope_category === 'start',
      );
      assert.ok(start, 'expected managed LLM start event');
      const expected = `00-${rootUuid.replaceAll('-', '')}-${start.uuid.replaceAll('-', '').slice(-16)}-01`;
      assert.deepEqual(observed, [expected, expected]);
    } finally {
      deregisterLlmExecutionIntercept('node_llm_exec_propagated_trace_root');
      deregisterSubscriber('node_llm_exec_propagated_trace_root');
    }
  });

  it('execution callbacks preserve imported W3C trace context', async () => {
    const rootUuid = '018f13f0-7c1a-7a80-8000-000000000711';
    const parentUuid = '018f13f0-7c1a-7a80-8000-000000000712';
    const stack = lib.createScopeStackFromPropagation({
      version: 1,
      rootUuid,
      parentUuid,
      traceparent: '00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-00',
      tracestate: 'vendor=value',
    });
    const events = [];
    const observed = [];
    registerSubscriber('node_llm_exec_propagated_w3c', (event) => events.push(event));
    registerLlmExecutionIntercept('node_llm_exec_propagated_w3c', 10, async (request, _context, next) => {
      const context = lib.capturePropagationContext();
      const rootless = lib.captureRootlessPropagationContext();
      const explicitRoot = '018f13f0-7c1a-7a80-8000-000000000799';
      const rooted = lib.capturePropagationContextWithRoot(explicitRoot);
      assert.equal(rooted.rootUuid, explicitRoot);
      assert.equal(rooted.traceparent, context.traceparent);
      assert.equal(rooted.tracestate, context.tracestate);
      observed.push([
        context.parentUuid,
        context.rootUuid,
        context.traceparent,
        context.tracestate,
        lib.captureTraceparent(),
        rootless.traceparent,
        rootless.tracestate,
      ]);
      return next(request);
    });
    try {
      await lib.withScopeStack(stack, () =>
        llmCallExecuteAsync(
          'propagated_w3c_llm',
          makeNative(),
          async () => ({ ok: true }),
          null,
          null,
          null,
          null,
          null,
        ),
      );
      await flushSubscribers();
      const start = events.find(
        (event) => event.name === 'propagated_w3c_llm' && event.kind === 'scope' && event.scope_category === 'start',
      );
      assert.ok(start, 'expected managed LLM start event');
      const expected = `00-4bf92f3577b34da6a3ce929d0e0e4736-${start.uuid.replaceAll('-', '').slice(-16)}-00`;
      assert.deepEqual(observed, [
        [start.uuid, rootUuid, expected, 'vendor=value', expected, expected, 'vendor=value'],
      ]);
    } finally {
      deregisterLlmExecutionIntercept('node_llm_exec_propagated_w3c');
      deregisterSubscriber('node_llm_exec_propagated_w3c');
    }
  });

  it('synchronous execution callbacks preserve imported W3C trace context', async () => {
    const rootUuid = '018f13f0-7c1a-7a80-8000-000000000741';
    const parentUuid = '018f13f0-7c1a-7a80-8000-000000000742';
    const stack = lib.createScopeStackFromPropagation({
      version: 1,
      rootUuid,
      parentUuid,
      traceparent: '00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-00',
      tracestate: 'vendor=value',
    });
    const events = [];
    let observed;
    registerSubscriber('node_llm_sync_propagated_w3c', (event) => events.push(event));
    try {
      const result = await lib.withScopeStack(stack, () =>
        llmCallExecute('sync_propagated_w3c_llm', makeNative(), (request) => {
          observed = {
            context: lib.capturePropagationContext(),
            traceparent: lib.captureTraceparent(),
            headers: request.headers,
          };
          return { ok: true };
        }),
      );
      assert.deepEqual(result, { ok: true });
      await flushSubscribers();
      const start = events.find(
        (event) =>
          event.name === 'sync_propagated_w3c_llm' && event.kind === 'scope' && event.scope_category === 'start',
      );
      assert.ok(start, 'expected managed LLM start event');
      const expected = `00-4bf92f3577b34da6a3ce929d0e0e4736-${start.uuid.replaceAll('-', '').slice(-16)}-00`;
      assert.deepEqual(observed, {
        context: {
          version: 1,
          rootUuid,
          parentUuid: start.uuid,
          traceparent: expected,
          tracestate: 'vendor=value',
        },
        traceparent: expected,
        headers: { traceparent: expected, tracestate: 'vendor=value' },
      });
    } finally {
      deregisterSubscriber('node_llm_sync_propagated_w3c');
    }
  });

  it('withScopeStack replaces and restores managed callback propagation context', async () => {
    const rootUuid = '018f13f0-7c1a-7a80-8000-000000000731';
    const parentUuid = '018f13f0-7c1a-7a80-8000-000000000732';
    const traceparent = '00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-00';
    const stack = lib.createScopeStackFromPropagation({
      version: 1,
      rootUuid,
      parentUuid,
      traceparent,
      tracestate: 'vendor=value',
    });
    const events = [];
    const observed = {};
    registerSubscriber('node_llm_replace_callback_context', (event) => events.push(event));
    registerLlmExecutionIntercept('node_llm_replace_callback_context', 10, async (request, _context, next) => {
      observed.before = lib.capturePropagationContext();
      observed.replacement = lib.withScopeStack(stack, () => ({
        context: lib.capturePropagationContext(),
        traceparent: lib.captureTraceparent(),
      }));
      observed.after = lib.capturePropagationContext();
      return next(request);
    });
    try {
      await llmCallExecuteAsync(
        'replace_callback_context_llm',
        makeNative(),
        async () => ({ ok: true }),
        null,
        null,
        null,
        null,
        null,
      );
      await flushSubscribers();
      const start = events.find(
        (event) =>
          event.name === 'replace_callback_context_llm' && event.kind === 'scope' && event.scope_category === 'start',
      );
      assert.ok(start, 'expected managed LLM start event');
      assert.equal(observed.before.parentUuid, start.uuid);
      assert.deepEqual(observed.replacement, {
        context: {
          version: 1,
          rootUuid,
          parentUuid,
          traceparent,
          tracestate: 'vendor=value',
        },
        traceparent,
      });
      assert.equal(observed.after.parentUuid, start.uuid);
    } finally {
      deregisterLlmExecutionIntercept('node_llm_replace_callback_context');
      deregisterSubscriber('node_llm_replace_callback_context');
    }
  });

  it('request intercept', () => {
    registerLlmRequestIntercept('node_llm_req_int', 10, false, ({ name, request, annotated }) => {
      request.intercepted = true;
      return {
        request,
        annotated,
      };
    });
    deregisterLlmRequestIntercept('node_llm_req_int');
  });

  it('execution intercept', () => {
    registerLlmExecutionIntercept('node_llm_exec_int', 10, async (native, _context, next) => next(native));
    deregisterLlmExecutionIntercept('node_llm_exec_int');
  });

  it('stream execution intercept', () => {
    registerLlmStreamExecutionIntercept('node_llm_stream_exec', 10, async (native, _context, next) => next(native));
    deregisterLlmStreamExecutionIntercept('node_llm_stream_exec');
  });

  it('stream execution intercept next() rejects a payload Relay cannot convert and skips downstream', async () => {
    let providerCalls = 0;
    registerLlmStreamExecutionIntercept('node_llm_stream_deep_next', 10, async (native, _context, next) => {
      let deep = native;
      for (let depth = 0; depth < 129; depth += 1) {
        deep = [deep];
      }
      return next(deep);
    });
    try {
      await assert.rejects(
        llmStreamCallExecute('deep_next_stream', makeNative(), async function* () {
          providerCalls += 1;
          yield { delta: 'unreachable' };
        }),
        /exceeded maximum JSON nesting depth/,
      );
    } finally {
      assert.equal(deregisterLlmStreamExecutionIntercept('node_llm_stream_deep_next'), true);
    }
    assert.equal(providerCalls, 0);
  });

  it('request intercept with break_chain', () => {
    registerLlmRequestIntercept('node_llm_break', 10, true, ({ name, request, annotated }) => ({
      request,
      annotated,
    }));
    deregisterLlmRequestIntercept('node_llm_break');
  });

  it('duplicate intercept fails', () => {
    registerLlmRequestIntercept('node_llm_dup_int', 10, false, ({ request, annotated }) => ({
      request,
      annotated,
    }));
    assert.throws(() =>
      registerLlmRequestIntercept('node_llm_dup_int', 20, false, ({ request, annotated }) => ({
        request,
        annotated,
      })),
    );
    deregisterLlmRequestIntercept('node_llm_dup_int');
  });

  it('request intercept modifies request', async () => {
    registerLlmRequestIntercept('node_llm_req_mod', 10, false, ({ request, annotated }) => {
      request.content.intercepted = true;
      return {
        request,
        annotated,
      };
    });
    const native = makeNative();
    const result = await llmCallExecute(
      'mod_llm',
      native,
      (n) => ({
        saw_intercepted: n.content.intercepted || false,
      }),
      null,
      null,
      null,
      null,
      null,
    );
    assert.equal(result.saw_intercepted, true);
    deregisterLlmRequestIntercept('node_llm_req_mod');
  });

  it('request intercept awaits a Promise result', async () => {
    registerLlmRequestIntercept('node_llm_req_promise', 10, false, async ({ request, annotated }) => {
      await new Promise((resolve) => setImmediate(resolve));
      return { request: { ...request, content: { ...request.content, promised: true } }, annotated };
    });
    try {
      const result = await llmCallExecute(
        'llm_req_promise',
        makeNative(),
        (request) => ({ promised: request.content.promised }),
        null,
        null,
        null,
        null,
        null,
      );
      assert.deepEqual(result, { promised: true });
    } finally {
      deregisterLlmRequestIntercept('node_llm_req_promise');
    }
  });

  it('request intercept throws a catchable error without terminating Node', async () => {
    registerLlmRequestIntercept('node_llm_req_throw', 10, false, () => {
      throw new Error('llm request intercept boom');
    });
    try {
      await assert.rejects(
        () =>
          llmCallExecute('llm_req_throw', makeNative(), () => ({ should_not: 'run' }), null, null, null, null, null),
        /llm request intercept boom/i,
      );
      deregisterLlmRequestIntercept('node_llm_req_throw');
      const result = await llmCallExecute(
        'llm_after_request_intercept_throw',
        makeNative(),
        () => ({ ok: true }),
        null,
        null,
        null,
        null,
        null,
      );
      assert.deepEqual(result, { ok: true });
    } finally {
      deregisterLlmRequestIntercept('node_llm_req_throw');
    }
  });

  it('request intercept rejects malformed return values', async () => {
    registerLlmRequestIntercept('node_llm_req_bad', 10, false, () => null);
    try {
      await assert.rejects(
        () =>
          llmCallExecute(
            'bad_req_llm',
            makeNative(),
            (n) => ({
              model: n.content.model,
            }),
            null,
            null,
            null,
            null,
            null,
          ),
        /invalid JS LLM request intercept outcome/i,
      );
    } finally {
      deregisterLlmRequestIntercept('node_llm_req_bad');
    }
  });

  it('execution intercept composes with next', async () => {
    registerLlmExecutionIntercept('node_llm_exec_repl', 10, async (native, _context, next) => {
      native.content.intercepted = true;
      const result = await next(native);
      return {
        ...result,
        wrapped: true,
      };
    });
    const native = makeNative();
    const result = await llmCallExecute(
      'repl_llm',
      native,
      (n) => ({
        original: !n.content.intercepted,
      }),
      null,
      null,
      null,
      null,
      null,
    );
    assert.equal(result.original, false);
    assert.equal(result.wrapped, true);
    deregisterLlmExecutionIntercept('node_llm_exec_repl');
  });

  it('execution context exposes codec states, operations, and callback lifetime', async () => {
    const codec = new lib.OpenAIChatCodec();
    const response = {
      id: 'chatcmpl-execution-context',
      model: 'test-model',
      choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }],
    };
    const observed = [];
    let retainedCodec;
    registerLlmExecutionIntercept('node_llm_execution_context', 10, async (request, context, next) => {
      observed.push(context.requestCodec.codec.kind);
      assert.notEqual(context.responseCodec, null);

      if (context.requestCodec.codec.kind === 'none') {
        assert.equal(context.requestCodec.resolveCodec(), null);
        assert.deepEqual(context.responseCodec.codec, { kind: 'none' });
        assert.equal(context.responseCodec.resolveCodec(), null);
        return next(request);
      }

      assert.deepEqual(context.requestCodec.codec, { kind: 'opaque' });
      const requestCodec = context.requestCodec.resolveCodec();
      assert.notEqual(requestCodec, null);
      assert.equal(requestCodec.decode(request).model, 'test-model');
      retainedCodec = requestCodec;

      assert.deepEqual(context.responseCodec.codec, { kind: 'opaque' });
      const result = await next(request);
      const responseCodec = context.responseCodec.resolveCodec();
      assert.notEqual(responseCodec, null);
      assert.equal(responseCodec.decodeResponse(result).model, 'test-model');
      return result;
    });
    try {
      const opaque = await llmCallExecute(
        'node_llm_execution_context',
        makeNative(),
        () => response,
        null,
        null,
        null,
        null,
        null,
        codec.decode.bind(codec),
        ({ annotated, original }) => codec.encode(annotated, original),
        codec.decodeResponse.bind(codec),
      );
      const absent = await llmCallExecute(
        'node_llm_execution_context_absent',
        makeNative(),
        () => response,
        null,
        null,
        null,
        null,
        null,
      );
      assert.deepEqual(opaque, response);
      assert.deepEqual(absent, response);
    } finally {
      deregisterLlmExecutionIntercept('node_llm_execution_context');
    }

    assert.deepEqual(observed, ['opaque', 'none']);
    assert.notEqual(retainedCodec, undefined);
    assert.throws(() => retainedCodec.decode(makeNative()), /LLM execution codec capability is no longer active/i);
  });

  it('stream execution context omits the response codec', async () => {
    const codec = new lib.OpenAIChatCodec();
    let observed = false;
    let retainedCodec;
    registerLlmStreamExecutionIntercept('node_llm_stream_execution_context', 10, async (request, context, next) => {
      assert.deepEqual(context.requestCodec.codec, { kind: 'opaque' });
      retainedCodec = context.requestCodec.resolveCodec();
      assert.notEqual(retainedCodec, null);
      assert.equal(context.responseCodec, null);
      observed = true;
      return next(request);
    });
    try {
      const stream = await llmStreamCallExecute(
        'node_llm_stream_execution_context',
        makeNative(),
        async function* () {
          yield { token: 'ok' };
        },
        null,
        () => ({}),
        null,
        null,
        null,
        null,
        null,
        codec.decode.bind(codec),
        ({ annotated, original }) => codec.encode(annotated, original),
        codec.decodeResponse.bind(codec),
      );
      assert.equal(retainedCodec.decode(makeNative()).model, 'test-model');
      assert.deepEqual(await stream.next(), { token: 'ok' });
      assert.equal(await stream.next(), null);
      assert.throws(() => retainedCodec.decode(makeNative()), /LLM execution codec capability is no longer active/i);
      assert.equal(observed, true);
    } finally {
      deregisterLlmStreamExecutionIntercept('node_llm_stream_execution_context');
    }
  });

  it('execution intercept rejects a detached next call after settlement', async () => {
    let releaseLateNext;
    const lateGate = new Promise((resolve) => {
      releaseLateNext = resolve;
    });
    let lateNext;
    let providerCalls = 0;
    registerLlmExecutionIntercept('node_llm_exec_late_next', 10, async (native, _context, next) => {
      lateNext = lateGate.then(() => next(native));
      return { source: 'intercept' };
    });
    try {
      const result = await llmCallExecute('late_next_llm', makeNative(), () => {
        providerCalls += 1;
        return { source: 'provider' };
      });
      assert.deepEqual(result, { source: 'intercept' });
      releaseLateNext();
      await assert.rejects(lateNext, /execution continuation is no longer active/i);
      assert.equal(providerCalls, 0);
    } finally {
      releaseLateNext?.();
      await lateNext?.catch(() => {});
      deregisterLlmExecutionIntercept('node_llm_exec_late_next');
    }
  });

  it('execution intercept aborts an already-started async provider after settlement', async () => {
    let releaseProvider;
    const providerGate = new Promise((resolve) => {
      releaseProvider = resolve;
    });
    let providerStarted;
    const started = new Promise((resolve) => {
      providerStarted = resolve;
    });
    let providerAborted;
    const aborted = new Promise((resolve) => {
      providerAborted = resolve;
    });
    let downstream;
    let providerSideEffects = 0;
    registerLlmExecutionIntercept('node_llm_exec_abort_started_provider', 10, async (native, _context, next) => {
      downstream = next(native);
      downstream.catch(() => undefined);
      await started;
      return { source: 'intercept' };
    });
    try {
      const result = await llmCallExecuteAsync(
        'abort_started_llm',
        makeNative(),
        async (_request, signal) => {
          providerStarted();
          await Promise.race([
            providerGate,
            new Promise((_, reject) => {
              signal.addEventListener(
                'abort',
                () => {
                  providerAborted();
                  reject(new Error('provider aborted'));
                },
                { once: true },
              );
            }),
          ]);
          providerSideEffects += 1;
          return { source: 'provider' };
        },
        null,
        null,
        null,
        null,
        null,
      );
      assert.deepEqual(result, { source: 'intercept' });
      await assert.rejects(downstream, /execution continuation is no longer active/i);
      await assertCompletesWithin(aborted, 'provider did not receive cancellation after continuation revocation');
      releaseProvider();
      assert.equal(providerSideEffects, 0);
    } finally {
      releaseProvider?.();
      await downstream?.catch(() => {});
      deregisterLlmExecutionIntercept('node_llm_exec_abort_started_provider');
    }
  });

  it('execution intercept rejects invalid next request payloads', async () => {
    registerLlmExecutionIntercept('node_llm_exec_invalid_next', 10, async (_native, _context, next) => {
      return next({
        headers: 1,
        content: {
          model: 'broken',
        },
      });
    });
    await assert.rejects(
      () =>
        llmCallExecute(
          'invalid_next_llm',
          makeNative(),
          () => ({
            ok: true,
          }),
          null,
          null,
          null,
          null,
          null,
        ),
      /invalid LlmRequest from JS next/i,
    );
    deregisterLlmExecutionIntercept('node_llm_exec_invalid_next');
  });

  it('execution intercept preserves primitive rejection values', async () => {
    registerLlmExecutionIntercept('node_llm_exec_unknown_err', 10, async () => {
      return rejectWith(42);
    });
    try {
      await assert.rejects(
        () =>
          llmCallExecute(
            'unknown_err_llm',
            makeNative(),
            () => ({
              ok: true,
            }),
            null,
            null,
            null,
            null,
            null,
          ),
        (value) => value === 42,
      );
    } finally {
      deregisterLlmExecutionIntercept('node_llm_exec_unknown_err');
    }
  });

  it('async execute preserves primitive rejection values', async () => {
    await assert.rejects(
      () =>
        llmCallExecuteAsync(
          'primitive_reject_llm',
          makeNative(),
          async () => rejectWith(42),
          null,
          null,
          null,
          null,
          null,
        ),
      (value) => value === 42,
    );
  });

  it('execution intercept rejects non-JSON next arguments without aborting Node', async () => {
    registerLlmExecutionIntercept('node_llm_exec_bigint_next', 10, async (_native, _context, next) => next(1n));
    try {
      await assert.rejects(
        () => llmCallExecute('bigint_next_llm', makeNative(), () => ({ ok: true })),
        /unsupported bigint value.*JSON/i,
      );
    } finally {
      deregisterLlmExecutionIntercept('node_llm_exec_bigint_next');
    }
  });

  it('stream execution intercept composes with next', async () => {
    registerLlmStreamExecutionIntercept('node_llm_stream_exec_repl', 10, async (native, _context, next) => {
      native.content.intercepted = true;
      const downstream = await next(native);
      return (async function* () {
        yield* downstream;
        yield { wrapped: native.content.intercepted };
      })();
    });

    const native = makeNative();
    const seen = [];
    const stream = await llmStreamCallExecute(
      'stream_llm',
      native,
      async function* (request) {
        yield { chunk: request.content.intercepted };
      },
      null,
      null,
      null,
      null,
      null,
      null,
      null,
    );

    for (;;) {
      const chunk = await stream.next();
      if (chunk === null) {
        break;
      }
      seen.push(chunk);
    }

    assert.deepEqual(seen, [{ chunk: true }, { wrapped: true }]);
    deregisterLlmStreamExecutionIntercept('node_llm_stream_exec_repl');
  });

  it('stream execution intercept rejects a detached next call after its output closes', async () => {
    let releaseLateNext;
    const lateGate = new Promise((resolve) => {
      releaseLateNext = resolve;
    });
    let lateNext;
    let providerCalls = 0;
    registerLlmStreamExecutionIntercept('node_llm_stream_late_next', 10, async (native, _context, next) => {
      lateNext = lateGate.then(() => next(native));
      return (async function* () {
        yield { source: 'intercept' };
      })();
    });
    try {
      const stream = await llmStreamCallExecute('late_next_stream_llm', makeNative(), () => {
        providerCalls += 1;
      });
      assert.deepEqual(await stream.next(), { source: 'intercept' });
      assert.equal(await stream.next(), null);
      releaseLateNext();
      await assert.rejects(lateNext, /execution continuation is no longer active/i);
      assert.equal(providerCalls, 0);
    } finally {
      releaseLateNext?.();
      await lateNext?.catch(() => {});
      deregisterLlmStreamExecutionIntercept('node_llm_stream_late_next');
    }
  });

  it('stream execution next retains the captured scope after the callback resolves', async () => {
    const invocationStack = lib.createScopeStack();
    const invocationScope = lib.withScopeStack(invocationStack, () => lib.getHandle().uuid);
    let retainedNext;
    registerLlmStreamExecutionIntercept('node_llm_stream_retained_next_scope', 10, async (native, _context, next) => {
      retainedNext = () => next(native);
      return (async function* () {
        for (let index = 0; index < 64; index += 1) {
          yield { source: 'intercept', index };
        }
      })();
    });
    try {
      const stream = await lib.withScopeStack(invocationStack, () =>
        llmStreamCallExecute('retained_next_scope_stream_llm', makeNative(), async function* () {
          yield { scope: lib.getHandle().uuid };
        }),
      );
      const downstream = await retainedNext();
      const iterator = downstream[Symbol.asyncIterator]();
      assert.deepEqual(await iterator.next(), { done: false, value: { scope: invocationScope } });
      assert.deepEqual(await stream.next(), { source: 'intercept', index: 0 });
      await stream.close();
    } finally {
      deregisterLlmStreamExecutionIntercept('node_llm_stream_retained_next_scope');
    }
  });

  it('stream execution intercept preserves first-chunk delivery before completion', async () => {
    let releaseCompletion;
    const completion = new Promise((resolve) => {
      releaseCompletion = resolve;
    });
    registerLlmStreamExecutionIntercept('node_llm_stream_incremental', 10, async (request, _context, next) =>
      next(request),
    );
    try {
      const stream = await llmStreamCallExecute('incremental_stream_llm', makeNative(), async function* () {
        yield { token: 'first' };
        await completion;
      });
      assert.deepEqual(await stream.next(), { token: 'first' });
      releaseCompletion();
      assert.equal(await stream.next(), null);
    } finally {
      releaseCompletion?.();
      deregisterLlmStreamExecutionIntercept('node_llm_stream_incremental');
    }
  });

  it('stream execution intercept applies backpressure to its async iterable', async () => {
    let pulls = 0;
    let stream;
    registerLlmStreamExecutionIntercept('node_llm_stream_backpressure', 10, async () =>
      (async function* () {
        for (let index = 0; index < 256; index += 1) {
          pulls += 1;
          yield { index };
        }
      })(),
    );
    try {
      stream = await llmStreamCallExecute('backpressure_stream_llm', makeNative(), () => {});
      await new Promise((resolve) => setTimeout(resolve, 10));
      assert.ok(pulls <= 72, `expected bounded read-ahead, observed ${pulls} pulls`);

      const chunks = [];
      for (;;) {
        const chunk = await stream.next();
        if (chunk === null) break;
        chunks.push(chunk);
      }
      assert.equal(chunks.length, 256);
      assert.equal(pulls, 256);
    } finally {
      await stream?.close();
      deregisterLlmStreamExecutionIntercept('node_llm_stream_backpressure');
    }
  });

  it('stream execution intercept closes a transformed downstream stream early', async () => {
    let providerEnded = false;
    registerLlmStreamExecutionIntercept('node_llm_stream_early_close', 10, async (request, _context, next) => {
      const downstream = await next(request);
      return (async function* () {
        yield* downstream;
      })();
    });
    try {
      const stream = await llmStreamCallExecute('early_close_stream_llm', makeNative(), async function* () {
        try {
          yield { token: 'first' };
          for (;;) {
            await new Promise((resolve) => setTimeout(resolve, 1));
            yield { token: 'later' };
          }
        } finally {
          providerEnded = true;
        }
      });
      assert.deepEqual(await stream.next(), { token: 'first' });
      await stream.close();
      await new Promise((resolve) => setTimeout(resolve, 10));
      assert.equal(providerEnded, true);
    } finally {
      deregisterLlmStreamExecutionIntercept('node_llm_stream_early_close');
    }
  });

  it('stream execution intercept closes its iterator after a chunk conversion error', async () => {
    let cleaned = false;
    let stream;
    registerLlmStreamExecutionIntercept('node_llm_stream_invalid_chunk_cleanup', 10, async () =>
      (async function* () {
        try {
          yield 1n;
        } finally {
          cleaned = true;
        }
      })(),
    );
    try {
      stream = await llmStreamCallExecute('invalid_chunk_cleanup_stream_llm', makeNative(), () => {});
      await assert.rejects(() => stream.next(), /unsupported bigint value/i);
      assert.equal(cleaned, true);
      await stream.close();
    } finally {
      await stream?.close().catch(() => {});
      deregisterLlmStreamExecutionIntercept('node_llm_stream_invalid_chunk_cleanup');
    }
  });

  it('stream execution intercept close waits for iterator cleanup', async () => {
    let cleaned = false;
    registerLlmStreamExecutionIntercept(
      'node_llm_stream_await_cleanup',
      10,
      async (_request, _context, _next, signal) =>
        (async function* () {
          try {
            yield { token: 'first' };
            if (!signal.aborted) {
              await new Promise((resolve) => signal.addEventListener('abort', resolve, { once: true }));
            }
          } finally {
            await new Promise((resolve) => setTimeout(resolve, 10));
            cleaned = true;
          }
        })(),
    );
    try {
      const stream = await llmStreamCallExecute('await_cleanup_stream_llm', makeNative(), () => {});
      assert.deepEqual(await stream.next(), { token: 'first' });
      await stream.close();
      assert.equal(cleaned, true);
    } finally {
      deregisterLlmStreamExecutionIntercept('node_llm_stream_await_cleanup');
    }
  });

  it('stream execution intercept rejects non-iterable results', async () => {
    registerLlmStreamExecutionIntercept('node_llm_stream_non_iterable', 10, async () => ({ invalid: true }));
    try {
      await assert.rejects(
        () => llmStreamCallExecute('non_iterable_stream_llm', makeNative(), () => {}),
        /must return an AsyncIterable/i,
      );
    } finally {
      deregisterLlmStreamExecutionIntercept('node_llm_stream_non_iterable');
    }
  });

  it('default lazy stream provider preserves imported W3C trace context', async () => {
    const rootUuid = '018f13f0-7c1a-7a80-8000-000000000761';
    const parentUuid = '018f13f0-7c1a-7a80-8000-000000000762';
    const stack = lib.createScopeStackFromPropagation({
      version: 1,
      rootUuid,
      parentUuid,
      traceparent: '00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-00',
      tracestate: 'vendor=value',
    });
    const events = [];
    let observed;
    registerSubscriber('node_default_lazy_stream_context', (event) => events.push(event));
    try {
      const stream = await lib.withScopeStack(stack, () =>
        llmStreamCallExecute('node_default_lazy_stream_context', makeNative(), async function* (request) {
          await new Promise((resolve) => setImmediate(resolve));
          observed = {
            context: lib.capturePropagationContext(),
            traceparent: lib.captureTraceparent(),
            headers: request.headers,
          };
          yield { token: 'done' };
        }),
      );
      assert.deepEqual(await stream.next(), { token: 'done' });
      assert.equal(await stream.next(), null);
      await flushSubscribers();
      const start = events.find(
        (event) =>
          event.name === 'node_default_lazy_stream_context' &&
          event.scope_category === 'start' &&
          event.category === 'llm',
      );
      assert.ok(start, 'expected managed LLM start event');
      const expected = `00-4bf92f3577b34da6a3ce929d0e0e4736-${start.uuid.replaceAll('-', '').slice(-16)}-00`;
      assert.deepEqual(observed, {
        context: {
          version: 1,
          rootUuid,
          parentUuid: start.uuid,
          traceparent: expected,
          tracestate: 'vendor=value',
        },
        traceparent: expected,
        headers: { traceparent: expected, tracestate: 'vendor=value' },
      });
    } finally {
      deregisterSubscriber('node_default_lazy_stream_context');
    }
  });

  it('default lazy stream expires its callback context when the provider ends', async () => {
    const baseline = {
      active: lib.scopeStackActive(),
      parentUuid: lib.capturePropagationContext().parentUuid,
    };
    let resolveLateContext;
    const lateContext = new Promise((resolve) => {
      resolveLateContext = resolve;
    });

    const stream = await llmStreamCallExecute('node_default_lazy_stream_expiry', makeNative(), async function* () {
      yield { token: 'done' };
      setImmediate(() => {
        resolveLateContext({
          active: lib.scopeStackActive(),
          parentUuid: lib.capturePropagationContext().parentUuid,
        });
      });
    });
    assert.deepEqual(await stream.next(), { token: 'done' });
    assert.equal(await stream.next(), null);
    assert.deepEqual(await lateContext, baseline);
  });

  it('default stream provider errors reject the stream call without terminating Node', async () => {
    await assert.rejects(
      () =>
        llmStreamCallExecute('provider_sync_throw_stream_llm', makeNative(), () => {
          throw new TypeError('provider boom');
        }),
      /provider boom/,
    );
    await assert.rejects(
      () =>
        llmStreamCallExecute('provider_reject_stream_llm', makeNative(), async () => {
          throw new Error('provider rejected');
        }),
      /provider rejected/,
    );
    await assert.rejects(
      () => llmStreamCallExecute('provider_non_iterable_stream_llm', makeNative(), () => ({ invalid: true })),
      /must return an AsyncIterable/i,
    );
    const empty = new Error(); // NOSONAR javascript:S7722: a provider error with no message is rejected as thrown.
    await assert.rejects(
      () =>
        llmStreamCallExecute('provider_empty_message_stream_llm', makeNative(), () => {
          throw empty;
        }),
      (error) => error === empty,
    );
  });

  it('default stream provider errors mid-stream reject next and record the exception type', async () => {
    const events = [];
    registerSubscriber('node_provider_midstream_error', (event) => events.push(event));
    let stream;
    try {
      stream = await llmStreamCallExecute('provider_midstream_error_llm', makeNative(), async function* () {
        yield { token: 'first' };
        throw new RangeError('mid-stream boom');
      });
      assert.deepEqual(await stream.next(), { token: 'first' });
      await assert.rejects(() => stream.next(), /mid-stream boom/);
      await stream.close();
      await flushSubscribers();
      const end = events.find(
        (event) => event.name === 'provider_midstream_error_llm' && event.scope_category === 'end',
      );
      assert.equal(end.metadata['otel.status_code'], 'ERROR');
      assert.equal(end.metadata['exception.type'], 'RangeError');
    } finally {
      await stream?.close().catch(() => {});
      deregisterSubscriber('node_provider_midstream_error');
    }
  });

  it('default stream provider errors are not replaced by a failing iterator return', async () => {
    let returned = false;
    const stream = await llmStreamCallExecute('provider_next_and_return_error_llm', makeNative(), () => ({
      [Symbol.asyncIterator]() {
        return this;
      },
      next() {
        return Promise.reject(new RangeError('next boom'));
      },
      return() {
        returned = true;
        return Promise.reject(new Error('return boom'));
      },
    }));
    try {
      await assert.rejects(() => stream.next(), /next boom/);
      assert.equal(returned, false);
    } finally {
      await stream.close().catch(() => {});
    }
  });

  it('default stream provider receives an abort signal when the consumer closes early', async () => {
    let aborted = false;
    let cleaned = false;
    const stream = await llmStreamCallExecute(
      'provider_abort_stream_llm',
      makeNative(),
      async function* (_request, signal) {
        try {
          yield { token: 'first' };
          if (!signal.aborted) {
            await new Promise((resolve) => signal.addEventListener('abort', resolve, { once: true }));
          }
        } finally {
          aborted = signal.aborted;
          cleaned = true;
        }
      },
    );
    assert.deepEqual(await stream.next(), { token: 'first' });
    await stream.close();
    assert.equal(aborted, true);
    assert.equal(cleaned, true);
  });

  it('close surfaces a provider error once when next has not delivered it', async () => {
    const stream = await llmStreamCallExecute('provider_error_close_first_llm', makeNative(), async function* () {
      yield { token: 'first' };
      throw new RangeError('close-first boom');
    });
    assert.deepEqual(await stream.next(), { token: 'first' });
    await assert.rejects(() => stream.close(), /close-first boom/);
    await assert.rejects(() => stream.close(), /close-first boom/);
  });

  it('stream intercepts forward close to the provider they pass through', async () => {
    let aborted = false;
    let cleaned = false;
    registerLlmStreamExecutionIntercept('node_llm_stream_passthrough_abort', 10, async (request, _context, next) =>
      next(request),
    );
    let stream;
    try {
      stream = await llmStreamCallExecute(
        'passthrough_abort_stream_llm',
        makeNative(),
        async function* (_request, signal) {
          try {
            yield { token: 'first' };
            if (!signal.aborted) {
              await new Promise((resolve) => signal.addEventListener('abort', resolve, { once: true }));
            }
          } finally {
            aborted = signal.aborted;
            cleaned = true;
          }
        },
      );
      assert.deepEqual(await stream.next(), { token: 'first' });
      let timer;
      const closed = await Promise.race([
        stream.close().then(() => 'closed'),
        new Promise((resolve) => {
          timer = setTimeout(resolve, 2_000, 'timeout');
        }),
      ]);
      clearTimeout(timer);
      assert.equal(closed, 'closed');
      assert.equal(aborted, true);
      assert.equal(cleaned, true);
    } finally {
      deregisterLlmStreamExecutionIntercept('node_llm_stream_passthrough_abort');
    }
  });

  it('close waits for cleanup of a downstream stream an intercept replaced', async () => {
    let cleaned = false;
    registerLlmStreamExecutionIntercept('node_llm_stream_replaced_downstream', 10, async (request, _context, next) => {
      await next(request);
      return (async function* () {
        yield { replacement: true };
      })();
    });
    let stream;
    try {
      stream = await llmStreamCallExecute(
        'replaced_downstream_cleanup_llm',
        makeNative(),
        async function* (_request, signal) {
          try {
            yield { provider: true };
            if (!signal.aborted) {
              await new Promise((resolve) => signal.addEventListener('abort', resolve, { once: true }));
            }
          } finally {
            await new Promise((resolve) => setTimeout(resolve, 100));
            cleaned = true;
            throw new Error('downstream cleanup failure'); // NOSONAR javascript:S1143: deliberately fail generator cleanup to test error propagation.
          }
        },
      );
      assert.deepEqual(await stream.next(), { replacement: true });
      await assert.rejects(() => stream.close(), /downstream cleanup failure/);
      assert.equal(cleaned, true);
    } finally {
      await stream?.close().catch(() => {});
      deregisterLlmStreamExecutionIntercept('node_llm_stream_replaced_downstream');
    }
  });

  it('next reports a chunk conversion error ahead of a failing iterator return', async () => {
    const events = [];
    registerSubscriber('node_conversion_then_cleanup_error', (event) => events.push(event));
    let stream;
    try {
      stream = await llmStreamCallExecute('conversion_then_cleanup_error_llm', makeNative(), async function* () {
        try {
          yield 1n;
        } finally {
          throw new Error('cleanup boom'); // NOSONAR javascript:S1143: deliberately fail generator cleanup to test error propagation.
        }
      });
      await assert.rejects(
        () => stream.next(),
        (error) => {
          assert.ok(error instanceof AggregateError);
          assert.match(error.message, /unsupported bigint value.*stream cleanup also failed: .*cleanup boom/i);
          assert.ok(error.errors[0] instanceof TypeError);
          assert.equal(error.errors[1].message, 'cleanup boom');
          return true;
        },
      );
      await stream.close();
      await flushSubscribers();
      const end = events.find(
        (event) => event.name === 'conversion_then_cleanup_error_llm' && event.scope_category === 'end',
      );
      assert.equal(end.metadata['exception.type'], 'AggregateError');
    } finally {
      await stream?.close().catch(() => {});
      deregisterSubscriber('node_conversion_then_cleanup_error');
    }
  });

  it('close surfaces producer cleanup errors after an early close', async () => {
    const stream = await llmStreamCallExecute(
      'provider_cleanup_error_llm',
      makeNative(),
      async function* (_request, signal) {
        try {
          yield { token: 'first' };
          await new Promise((resolve) => signal.addEventListener('abort', resolve, { once: true }));
        } finally {
          throw new Error('cleanup boom'); // NOSONAR javascript:S1143: deliberately fail generator cleanup to test error propagation.
        }
      },
    );
    assert.deepEqual(await stream.next(), { token: 'first' });
    await assert.rejects(() => stream.close(), /cleanup boom/);
  });

  it('close aborts the provider while an async collector is waiting, in both modes', async () => {
    for (const forwarded of [false, true]) {
      __testForceStreamForwarding(forwarded);
      try {
        let signal;
        let collectorEntered;
        const entered = new Promise((resolve) => {
          collectorEntered = resolve;
        });
        const stream = await llmStreamCallExecute(
          `collector_waits_for_abort_${forwarded ? 'forwarded' : 'pump'}_llm`,
          makeNative(),
          async function* (_request, abortSignal) {
            signal = abortSignal;
            yield { token: 'first' };
            if (!signal.aborted) {
              await new Promise((resolve) => signal.addEventListener('abort', resolve, { once: true }));
            }
          },
          async () => {
            collectorEntered();
            if (!signal.aborted) {
              await new Promise((resolve) => signal.addEventListener('abort', resolve, { once: true }));
            }
          },
        );
        const pending = stream.next();
        await entered;
        await assertCompletesWithin(stream.close(), 'close did not abort the provider while the collector waited');
        assert.equal(signal.aborted, true);
        assert.equal(await pending, null);
      } finally {
        __testForceStreamForwarding(false);
      }
    }
  });

  it('close reports a collector error ahead of a producer cleanup failure, in both modes', async () => {
    for (const forwarded of [false, true]) {
      __testForceStreamForwarding(forwarded);
      try {
        let signal;
        let collectorEntered;
        const entered = new Promise((resolve) => {
          collectorEntered = resolve;
        });
        const stream = await llmStreamCallExecute(
          `collector_then_cleanup_error_${forwarded ? 'forwarded' : 'pump'}_llm`,
          makeNative(),
          async function* (_request, abortSignal) {
            signal = abortSignal;
            try {
              yield { token: 'first' };
              if (!signal.aborted) {
                await new Promise((resolve) => signal.addEventListener('abort', resolve, { once: true }));
              }
            } finally {
              throw new Error('cleanup boom'); // NOSONAR javascript:S1143: deliberately fail generator cleanup to test error propagation.
            }
          },
          async () => {
            collectorEntered();
            if (!signal.aborted) {
              await new Promise((resolve) => signal.addEventListener('abort', resolve, { once: true }));
            }
            throw new RangeError('collector boom');
          },
          () => ({}),
        );
        const pending = stream.next();
        await entered;
        await assert.rejects(
          () => stream.close(),
          (error) => /collector boom/.test(error.message) && !/cleanup boom/.test(error.message),
        );
        assert.equal(await pending, null);
      } finally {
        __testForceStreamForwarding(false);
      }
    }
  });

  it('collector errors terminate the stream with the collector error', async () => {
    const events = [];
    registerSubscriber('node_collector_error', (event) => events.push(event));
    let stream;
    try {
      stream = await llmStreamCallExecute(
        'collector_error_stream_llm',
        makeNative(),
        async function* () {
          yield { token: 'first' };
          yield { token: 'second' };
        },
        () => {
          throw new RangeError('collector boom');
        },
        () => ({}),
      );
      await assert.rejects(() => stream.next(), /collector boom/);
      await stream.close();
      await flushSubscribers();
      const end = events.find((event) => event.name === 'collector_error_stream_llm' && event.scope_category === 'end');
      assert.equal(end.metadata['otel.status_code'], 'ERROR');
      assert.equal(end.metadata['exception.type'], 'RangeError');
    } finally {
      await stream?.close().catch(() => {});
      deregisterSubscriber('node_collector_error');
    }
  });

  it('a collector error reaches next() while the finalizer waits for producer cleanup, in both modes', async () => {
    for (const forwarded of [false, true]) {
      __testForceStreamForwarding(forwarded);
      let stream;
      try {
        let producerClosed;
        const cleanedUp = new Promise((resolve) => {
          producerClosed = resolve;
        });
        stream = await llmStreamCallExecute(
          `collector_error_finalizer_cleanup_${forwarded ? 'forwarded' : 'pump'}_llm`,
          makeNative(),
          async function* (_request, signal) {
            try {
              yield { token: 'first' };
              await new Promise((resolve) => signal.addEventListener('abort', resolve, { once: true }));
            } finally {
              producerClosed();
            }
          },
          () => {
            throw new RangeError('collector boom');
          },
          async () => {
            await cleanedUp;
            return {};
          },
        );
        const hung = new Promise((_, reject) => {
          setTimeout(() => reject(new Error('next() hung behind the finalizer')), 5000).unref();
        });
        await assert.rejects(() => Promise.race([stream.next(), hung]), /collector boom/);
        await stream.close();
      } finally {
        await stream?.close().catch(() => {});
        __testForceStreamForwarding(false);
      }
    }
  });

  it('a collector error reaches next() while the producer waits on a full buffer, in both modes', async () => {
    for (const forwarded of [false, true]) {
      __testForceStreamForwarding(forwarded);
      let stream;
      try {
        let producerClosed;
        const cleanedUp = new Promise((resolve) => {
          producerClosed = resolve;
        });
        let producerStarted;
        const started = new Promise((resolve) => {
          producerStarted = resolve;
        });
        stream = await llmStreamCallExecute(
          `collector_error_full_buffer_${forwarded ? 'forwarded' : 'pump'}_llm`,
          makeNative(),
          async function* () {
            try {
              for (let index = 0; index < 64; index += 1) {
                if (index === 1) producerStarted();
                yield { index };
              }
            } finally {
              producerClosed();
            }
          },
          async () => {
            // Let the producer run ahead until a push parks on the full buffer.
            await started;
            await new Promise((resolve) => setImmediate(resolve));
            throw new RangeError('collector boom');
          },
          async () => {
            await cleanedUp;
            return {};
          },
        );
        let hungTimer;
        const hung = new Promise((_, reject) => {
          hungTimer = setTimeout(() => reject(new Error('next() hung behind the parked producer')), 5000);
        });
        try {
          await assert.rejects(() => Promise.race([stream.next(), hung]), /collector boom/);
        } finally {
          clearTimeout(hungTimer);
        }
        await stream.close();
      } finally {
        await stream?.close().catch(() => {});
        __testForceStreamForwarding(false);
      }
    }
  });

  it('a provider that finishes on its own is not aborted, in both modes', async () => {
    for (const forwarded of [false, true]) {
      __testForceStreamForwarding(forwarded);
      let stream;
      try {
        let signal;
        stream = await llmStreamCallExecute(
          `clean_end_no_abort_${forwarded ? 'forwarded' : 'pump'}_llm`,
          makeNative(),
          async function* (_request, abortSignal) {
            signal = abortSignal;
            yield { token: 'first' };
            yield { token: 'second' };
          },
          () => {},
          () => ({}),
        );
        for (;;) {
          const chunk = await stream.next();
          if (chunk === null) break;
        }
        assert.equal(signal.aborted, false);
        await stream.close();
        assert.equal(signal.aborted, false);
      } finally {
        await stream?.close().catch(() => {});
        __testForceStreamForwarding(false);
      }
    }
  });

  it('finalizer failures skip the data fallback on the end event', async () => {
    clearLastCallbackError();
    const events = [];
    registerSubscriber('node_finalizer_failure_no_fallback', (event) => events.push(event));
    let stream;
    try {
      stream = await llmStreamCallExecute(
        'finalizer_failure_no_fallback_llm',
        makeNative(),
        async function* () {
          yield { token: 'only' };
        },
        null,
        () => {
          throw new Error('finalizer boom');
        },
        null,
        null,
        { fallback: 'not a response' },
      );
      assert.deepEqual(await stream.next(), { token: 'only' });
      assert.equal(await stream.next(), null);
      await assert.rejects(() => stream.close(), /finalizer boom/);
      await flushSubscribers();
      const end = events.find(
        (event) => event.name === 'finalizer_failure_no_fallback_llm' && event.scope_category === 'end',
      );
      assert.equal(end.data, null);
    } finally {
      await stream?.close().catch(() => {});
      clearLastCallbackError();
      deregisterSubscriber('node_finalizer_failure_no_fallback');
    }
  });

  it('finalizer errors are thrown by close and yield a null aggregated response', async () => {
    clearLastCallbackError();
    const events = [];
    registerSubscriber('node_finalizer_error', (event) => events.push(event));
    try {
      const stream = await llmStreamCallExecute(
        'finalizer_error_stream_llm',
        makeNative(),
        async function* () {
          yield { token: 'only' };
        },
        null,
        () => {
          throw new Error('finalizer boom');
        },
      );
      assert.deepEqual(await stream.next(), { token: 'only' });
      assert.equal(await stream.next(), null);
      await assert.rejects(() => stream.close(), /^Error: finalizer boom$/);
      await assert.rejects(() => stream.close(), /^Error: finalizer boom$/);
      await flushSubscribers();
      const end = events.find((event) => event.name === 'finalizer_error_stream_llm' && event.scope_category === 'end');
      assert.equal(end.data, null);
      assert.equal(end.metadata['otel.status_code'], 'ERROR');
      assert.match(getLastCallbackError() ?? '', /^finalizer boom$/);
    } finally {
      clearLastCallbackError();
      deregisterSubscriber('node_finalizer_error');
    }
  });

  it('async collector rejections terminate the stream with the collector error', async () => {
    const events = [];
    registerSubscriber('node_async_collector_error', (event) => events.push(event));
    let stream;
    try {
      stream = await llmStreamCallExecute(
        'async_collector_error_stream_llm',
        makeNative(),
        async function* () {
          yield { token: 'first' };
          yield { token: 'second' };
        },
        async () => {
          await new Promise((resolve) => setImmediate(resolve));
          throw new RangeError('async collector boom');
        },
        () => ({}),
      );
      await assert.rejects(() => stream.next(), /async collector boom/);
      await stream.close();
      await flushSubscribers();
      const end = events.find(
        (event) => event.name === 'async_collector_error_stream_llm' && event.scope_category === 'end',
      );
      assert.equal(end.metadata['otel.status_code'], 'ERROR');
      assert.equal(end.metadata['exception.type'], 'RangeError');
    } finally {
      await stream?.close().catch(() => {});
      deregisterSubscriber('node_async_collector_error');
    }
  });

  it('async collectors and finalizers settle before the stream continues', async () => {
    const events = [];
    const collected = [];
    let releaseSecond;
    const secondGate = new Promise((resolve) => {
      releaseSecond = resolve;
    });
    registerSubscriber('node_async_collector_finalizer', (event) => events.push(event));
    try {
      const stream = await llmStreamCallExecute(
        'async_collector_finalizer_stream_llm',
        makeNative(),
        async function* () {
          yield { token: 'first' };
          yield { token: 'second' };
        },
        async (chunk) => {
          await new Promise((resolve) => setImmediate(resolve));
          if (chunk.token === 'second') {
            await secondGate;
          }
          collected.push(chunk.token);
        },
        async () => {
          await new Promise((resolve) => setImmediate(resolve));
          return { text: collected.join(' ') };
        },
      );
      assert.deepEqual(await stream.next(), { token: 'first' });
      assert.deepEqual(collected, ['first']);
      releaseSecond();
      assert.deepEqual(await stream.next(), { token: 'second' });
      assert.deepEqual(collected, ['first', 'second']);
      assert.equal(await stream.next(), null);
      await stream.close();
      await flushSubscribers();
      const end = events.find(
        (event) => event.name === 'async_collector_finalizer_stream_llm' && event.scope_category === 'end',
      );
      assert.deepEqual(end.data, { text: 'first second' });
    } finally {
      deregisterSubscriber('node_async_collector_finalizer');
    }
  });

  it('async finalizer rejections are thrown by close and yield a null aggregated response', async () => {
    clearLastCallbackError();
    const events = [];
    registerSubscriber('node_async_finalizer_error', (event) => events.push(event));
    try {
      const stream = await llmStreamCallExecute(
        'async_finalizer_error_stream_llm',
        makeNative(),
        async function* () {
          yield { token: 'only' };
        },
        null,
        async () => {
          throw new Error('async finalizer boom');
        },
      );
      assert.deepEqual(await stream.next(), { token: 'only' });
      assert.equal(await stream.next(), null);
      await assert.rejects(() => stream.close(), /^Error: async finalizer boom$/);
      await assert.rejects(() => stream.close(), /^Error: async finalizer boom$/);
      await flushSubscribers();
      const end = events.find(
        (event) => event.name === 'async_finalizer_error_stream_llm' && event.scope_category === 'end',
      );
      assert.equal(end.data, null);
      assert.equal(end.metadata['otel.status_code'], 'ERROR');
      assert.match(getLastCallbackError() ?? '', /^async finalizer boom$/);
    } finally {
      clearLastCallbackError();
      deregisterSubscriber('node_async_finalizer_error');
    }
  });

  it('finalizers that await flushSubscribers resolve and record their aggregate', async () => {
    const events = [];
    registerSubscriber('node_finalizer_flush', (event) => events.push(event));
    try {
      const stream = await llmStreamCallExecute(
        'finalizer_flush_stream_llm',
        makeNative(),
        async function* () {
          yield { token: 'only' };
        },
        null,
        async () => {
          await flushSubscribers();
          return { flushed: true };
        },
      );
      assert.deepEqual(await stream.next(), { token: 'only' });
      assert.equal(await stream.next(), null);
      await stream.close();
      await flushSubscribers();
      const end = events.find((event) => event.name === 'finalizer_flush_stream_llm' && event.scope_category === 'end');
      assert.deepEqual(end.data, { flushed: true });
      assert.equal(end.metadata['otel.status_code'], 'OK');
    } finally {
      deregisterSubscriber('node_finalizer_flush');
    }
  });

  it('concurrent next() calls resolve in order', async () => {
    const stream = await llmStreamCallExecute(
      'concurrent_next_llm',
      makeNative(),
      async function* () {
        for (let index = 0; index < 5; index++) {
          await new Promise((resolve) => setImmediate(resolve));
          yield { index };
        }
      },
      null,
      () => ({}),
    );
    try {
      const chunks = await Promise.all([stream.next(), stream.next(), stream.next(), stream.next(), stream.next()]);
      assert.deepEqual(
        chunks.map((chunk) => chunk.index),
        [0, 1, 2, 3, 4],
      );
      assert.equal(await stream.next(), null);
    } finally {
      await stream.close();
    }
  });

  it('a collector may call next() on its own stream', async () => {
    let inner = Promise.resolve(null);
    const stream = await llmStreamCallExecute(
      'reentrant_next_llm',
      makeNative(),
      async function* () {
        yield { token: 'first' };
        await new Promise((resolve) => setTimeout(resolve, 20));
        yield { token: 'second' };
        await new Promise((resolve) => setTimeout(resolve, 20));
        yield { token: 'third' };
      },
      (chunk) => {
        if (chunk.token === 'first') {
          inner = stream.next();
        }
      },
      () => ({}),
    );
    try {
      assert.deepEqual(await stream.next(), { token: 'first' });
      const later = stream.next();
      assert.deepEqual(await inner, { token: 'second' });
      assert.deepEqual(await later, { token: 'third' });
      assert.equal(await stream.next(), null);
    } finally {
      await stream.close();
    }
  });

  it('streams fall back to the forwarding task without stack headroom', async () => {
    __testForceStreamForwarding(true);
    const events = [];
    registerSubscriber('node_forwarded_stream', (event) => events.push(event));
    try {
      const collected = [];
      const stream = await llmStreamCallExecute(
        'forwarded_stream_llm',
        makeNative(),
        async function* () {
          yield { token: 'first' };
          yield { token: 'second' };
        },
        async (chunk) => {
          await new Promise((resolve) => setImmediate(resolve));
          collected.push(chunk.token);
        },
        () => ({ text: collected.join(' ') }),
      );
      assert.deepEqual(await stream.next(), { token: 'first' });
      assert.deepEqual(await stream.next(), { token: 'second' });
      assert.equal(await stream.next(), null);
      await stream.close();
      await flushSubscribers();
      const end = events.find((event) => event.name === 'forwarded_stream_llm' && event.scope_category === 'end');
      assert.deepEqual(end.data, { text: 'first second' });
    } finally {
      __testForceStreamForwarding(false);
      deregisterSubscriber('node_forwarded_stream');
    }
  });

  it('overlapping close() calls settle with the same result', async () => {
    const stream = await llmStreamCallExecute(
      'overlapping_close_llm',
      makeNative(),
      async function* (_request, signal) {
        yield { token: 'first' };
        await new Promise((resolve) => signal.addEventListener('abort', resolve, { once: true }));
      },
      null,
      () => {
        throw new Error('finalizer boom');
      },
    );
    assert.deepEqual(await stream.next(), { token: 'first' });
    const first = stream.close();
    const second = stream.close();
    await assert.rejects(first, /finalizer boom/);
    await assert.rejects(second, /finalizer boom/);
  });

  it('close reports a cleanup error before a finalizer failure in both modes', async () => {
    for (const forwarded of [false, true]) {
      __testForceStreamForwarding(forwarded);
      try {
        const stream = await llmStreamCallExecute(
          `cleanup_then_finalizer_${forwarded ? 'forwarded' : 'pump'}_llm`,
          makeNative(),
          async function* (_request, signal) {
            try {
              yield { token: 'first' };
              await new Promise((resolve) => signal.addEventListener('abort', resolve, { once: true }));
            } finally {
              throw new Error('cleanup boom'); // NOSONAR javascript:S1143: deliberately fail generator cleanup to test error propagation.
            }
          },
          null,
          () => {
            throw new Error('finalizer boom');
          },
        );
        assert.deepEqual(await stream.next(), { token: 'first' });
        await assert.rejects(() => stream.close(), /cleanup boom; stream finalizer also failed: .*finalizer boom/);
      } finally {
        __testForceStreamForwarding(false);
      }
    }
  });

  it('terminating a worker with a pending next() leaves the process running', () => {
    const modulePath = JSON.stringify(path.join(nodeDir, 'dist', 'index.js'));
    const script = `
      import { Worker } from 'node:worker_threads';
      const worker = new Worker(
        \`
          import { parentPort, workerData } from 'node:worker_threads';
          import { createRequire } from 'node:module';
          const require = createRequire(import.meta.url);
          const lib = require(workerData.modulePath);
          const stream = await lib.llmStreamCallExecute(
            'worker-terminate-llm',
            { headers: {}, content: { messages: [], model: 'test-model' } },
            async function* () {
              yield { token: 'first' };
              await new Promise(() => {});
            },
            null,
            () => ({}),
          );
          await stream.next();
          const pending = stream.next();
          setInterval(() => {}, 1000);
          parentPort.postMessage('ready');
          await pending;
        \`,
        { eval: true, workerData: { modulePath: ${modulePath} } },
      );
      await new Promise((resolve) => worker.on('message', resolve));
      await worker.terminate();
      await new Promise((resolve) => setTimeout(resolve, 200));
    `;

    execFileSync(process.execPath, ['--input-type=module', '--eval', script], {
      stdio: 'inherit',
      timeout: 10_000,
    });
  });

  it('ignored next() and close() rejections stay unhandled', () => {
    const modulePath = JSON.stringify(path.join(nodeDir, 'dist', 'index.js'));
    const script = `
      import assert from 'node:assert/strict';
      import { createRequire } from 'node:module';
      const require = createRequire(import.meta.url);
      const lib = require(${modulePath});
      const request = {
        headers: {},
        content: { messages: [], model: 'test-model' },
      };
      for (const forwarded of [false, true]) {
        lib.__testForceStreamForwarding(forwarded);
        const unhandled = [];
        const rejections = Promise.withResolvers();
        const onUnhandled = (error) => {
          unhandled.push(error.message);
          if (unhandled.length === 2) rejections.resolve();
        };
        process.on('unhandledRejection', onUnhandled);
        const failing = await lib.llmStreamCallExecute(
          'unhandled-next-llm',
          request,
          async function* () {
            yield { token: 'first' };
            throw new Error('provider boom');
          },
          null,
          () => ({}),
        );
        await failing.next();
        void failing.next();
        const closing = await lib.llmStreamCallExecute(
          'unhandled-close-llm',
          request,
          async function* (_request, signal) {
            try {
              yield { token: 'first' };
              await new Promise((resolve) => signal.addEventListener('abort', resolve, { once: true }));
            } finally {
              throw new Error('cleanup boom');
            }
          },
          null,
          () => ({}),
        );
        await closing.next();
        void closing.close();
        let timer;
        try {
          await Promise.race([
            rejections.promise,
            new Promise((_, reject) => {
              timer = setTimeout(() => reject(new Error(
                'timed out waiting for unhandled rejections: ' + JSON.stringify(unhandled),
              )), 2000);
            }),
          ]);
        } finally {
          clearTimeout(timer);
          process.off('unhandledRejection', onUnhandled);
        }
        // Independent streams may reject in either order in each execution mode.
        assert.equal(unhandled.length, 2);
        for (const expected of ['provider boom', 'cleanup boom']) {
          assert.equal(unhandled.filter((message) => message.includes(expected)).length, 1,
            'forwarded=' + forwarded + ': unhandled rejections were ' + JSON.stringify(unhandled));
        }
      }
    `;

    execFileSync(process.execPath, ['--input-type=module', '--eval', script], {
      stdio: 'inherit',
      timeout: 10_000,
    });
  });

  it('a pending next() keeps a collected handle alive until it settles', () => {
    const modulePath = JSON.stringify(path.join(nodeDir, 'dist', 'index.js'));
    const script = `
      import { createRequire } from 'node:module';
      const require = createRequire(import.meta.url);
      const lib = require(${modulePath});
      const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
      const request = {
        headers: {},
        content: { messages: [], model: 'test-model' },
      };
      for (const forwarded of [false, true]) {
        lib.__testForceStreamForwarding(forwarded);
        const log = [];
        let pending;
        (() => {
          const stream = lib.llmStreamCallExecute(
            'process-exit-pinned-llm',
            request,
            async function* (_request, signal) {
              signal.addEventListener('abort', () => log.push('aborted'), { once: true });
              yield { token: 'first' };
              await sleep(200);
              yield { token: 'second' };
            },
            null,
            () => ({}),
          );
          pending = stream.then(async (handle) => {
            await handle.next();
            return handle.next();
          });
        })();
        await sleep(50);
        globalThis.gc();
        await sleep(50);
        globalThis.gc();
        const chunk = await pending;
        if (chunk === null || chunk.token !== 'second' || log.length !== 0) {
          throw new Error('pending next() settled with ' + JSON.stringify(chunk) + ' ' + JSON.stringify(log));
        }
      }
    `;

    execFileSync(process.execPath, ['--expose-gc', '--input-type=module', '--eval', script], {
      stdio: 'inherit',
      timeout: 10_000,
    });
  });

  it('collectors run only when the consumer polls, in both modes', async () => {
    for (const forwarded of [false, true]) {
      __testForceStreamForwarding(forwarded);
      try {
        let collected = 0;
        const stream = await llmStreamCallExecute(
          `lazy_collect_${forwarded ? 'forwarded' : 'pump'}_llm`,
          makeNative(),
          async function* () {
            yield { token: 'first' };
            yield { token: 'second' };
          },
          () => {
            collected++;
          },
          () => ({}),
        );
        await new Promise((resolve) => setTimeout(resolve, 50));
        assert.equal(collected, 0);
        assert.deepEqual(await stream.next(), { token: 'first' });
        assert.equal(collected, 1);
        assert.deepEqual(await stream.next(), { token: 'second' });
        assert.equal(collected, 2);
        await stream.close();
      } finally {
        __testForceStreamForwarding(false);
      }
    }
  });

  it('a collected stream handle closes its stream before END', () => {
    const modulePath = JSON.stringify(path.join(nodeDir, 'dist', 'index.js'));
    const script = `
      import { createRequire } from 'node:module';
      const require = createRequire(import.meta.url);
      const lib = require(${modulePath});
      const request = {
        headers: {},
        content: { messages: [], model: 'test-model' },
      };
      const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
      const bounded = async (promise, label) => {
        let timer;
        const deadline = new Promise((_, reject) => {
          timer = setTimeout(() => reject(new Error(label)), 5000);
        });
        try {
          return await Promise.race([promise, deadline]);
        } finally {
          clearTimeout(timer);
        }
      };
      const isEnd = (event) => event.name === 'process-exit-collected-close-llm' && event.scope_category === 'end';
      let endSeen;
      const ended = new Promise((resolve) => {
        endSeen = resolve;
      });
      lib.registerSubscriber('collected_close', (event) => {
        if (isEnd(event)) endSeen(event);
      });
      const log = [];
      let collected = false;
      const registry = new FinalizationRegistry(() => {
        collected = true;
      });
      let first;
      (() => {
        const stream = lib.llmStreamCallExecute(
          'process-exit-collected-close-llm',
          request,
          async function* (_request, signal) {
            yield { token: 'first' };
            await new Promise((resolve) => signal.addEventListener('abort', resolve, { once: true }));
            log.push('provider aborted');
          },
          async () => {
            await sleep(100);
            log.push('collector done');
          },
          () => {
            log.push('finalizer');
            return { log: [...log] };
          },
        );
        first = stream.then((handle) => {
          registry.register(handle, 'stream');
          return handle.next();
        });
      })();
      // A pending next() pins its handle. Collect once the first chunk has been delivered.
      await first;
      for (let attempt = 0; attempt < 10 && !collected; attempt += 1) {
        globalThis.gc();
        await new Promise((resolve) => setImmediate(resolve));
      }
      if (!collected) {
        throw new Error('the stream handle was not collected');
      }
      const end = await bounded(ended, 'END was not published after the handle was collected');
      const expected = ['collector done', 'provider aborted', 'finalizer'];
      if (JSON.stringify(end?.data?.log) !== JSON.stringify(expected)) {
        throw new Error('END recorded ' + JSON.stringify(end?.data) + ' instead of a closed stream');
      }
      lib.deregisterSubscriber('collected_close');
    `;

    execFileSync(process.execPath, ['--expose-gc', '--input-type=module', '--eval', script], {
      stdio: 'inherit',
      timeout: 10_000,
    });
  });

  it('a collected stream handle keeps the outcome of its pending close()', () => {
    const modulePath = JSON.stringify(path.join(nodeDir, 'dist', 'index.js'));
    const script = `
      import { createRequire } from 'node:module';
      const require = createRequire(import.meta.url);
      const lib = require(${modulePath});
      const request = {
        headers: {},
        content: { messages: [], model: 'test-model' },
      };
      const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
      let pending;
      (() => {
        const stream = lib.llmStreamCallExecute(
          'process-exit-collected-pending-close-llm',
          request,
          async function* (_request, signal) {
            try {
              yield { token: 'first' };
              await new Promise((resolve) => signal.addEventListener('abort', resolve, { once: true }));
            } finally {
              await sleep(300);
              throw new Error('cleanup boom');
            }
          },
          null,
          () => ({}),
        );
        pending = stream.then(async (handle) => {
          await handle.next();
          return handle.close();
        });
      })();
      await sleep(30);
      globalThis.gc();
      await sleep(50);
      globalThis.gc();
      let outcome = 'resolved';
      try {
        await pending;
      } catch (error) {
        outcome = error.message;
      }
      if (!/cleanup boom/.test(outcome)) {
        throw new Error('close() settled with ' + outcome + ' instead of the cleanup error');
      }
    `;

    execFileSync(process.execPath, ['--expose-gc', '--input-type=module', '--eval', script], {
      stdio: 'inherit',
      timeout: 10_000,
    });
  });

  it('stream execution next honors concurrent per-call scope-stack replacements', async () => {
    const firstStack = lib.createScopeStack();
    const secondStack = lib.createScopeStack();
    const firstScope = lib.withScopeStack(firstStack, () => lib.getHandle().uuid);
    const secondScope = lib.withScopeStack(secondStack, () => lib.getHandle().uuid);
    registerLlmStreamExecutionIntercept(
      'node_llm_stream_next_scope_replacements',
      10,
      async (native, _context, next) => {
        const [first, second] = await Promise.all([
          lib.withScopeStack(firstStack, () =>
            next({
              ...native,
              content: { ...native.content, branch: 'first' },
            }),
          ),
          lib.withScopeStack(secondStack, () =>
            next({
              ...native,
              content: { ...native.content, branch: 'second' },
            }),
          ),
        ]);
        return (async function* () {
          yield* first;
          yield* second;
        })();
      },
    );
    try {
      const stream = await llmStreamCallExecute('scoped_next_stream_llm', makeNative(), async function* (request) {
        yield { branch: request.content.branch, scope: lib.getHandle().uuid };
      });
      const chunks = [];
      for (;;) {
        const chunk = await stream.next();
        if (chunk === null) {
          break;
        }
        chunks.push(chunk);
      }
      assert.deepEqual(chunks, [
        { branch: 'first', scope: firstScope },
        { branch: 'second', scope: secondScope },
      ]);
    } finally {
      deregisterLlmStreamExecutionIntercept('node_llm_stream_next_scope_replacements');
    }
  });

  it('stream execution intercept rejects non-JSON next arguments without aborting Node', async () => {
    registerLlmStreamExecutionIntercept('node_llm_stream_bigint_next', 10, async (_native, _context, next) => next(1n));
    try {
      await assert.rejects(
        () => llmStreamCallExecute('bigint_next_stream_llm', makeNative(), async function* () {}),
        /unsupported bigint value.*JSON/i,
      );
    } finally {
      deregisterLlmStreamExecutionIntercept('node_llm_stream_bigint_next');
    }
  });

  it('snapshotted stream execution intercept survives deregistration', async () => {
    let blockerEntered;
    const entered = new Promise((resolve) => {
      blockerEntered = resolve;
    });
    let releaseBlocker;
    const release = new Promise((resolve) => {
      releaseBlocker = resolve;
    });

    registerLlmStreamExecutionIntercept('node_llm_stream_snapshot_target', 100, async (request, _context, next) => {
      const downstream = await next(request);
      return (async function* () {
        yield* downstream;
        yield { snapshotted: true };
      })();
    });
    registerLlmStreamExecutionIntercept('node_llm_stream_snapshot_blocker', -100, async (request, _context, next) => {
      blockerEntered();
      await release;
      return next(request);
    });

    try {
      const streamPromise = llmStreamCallExecute(
        'stream_snapshot_llm',
        makeNative(),
        async function* () {
          yield { downstream: true };
        },
        null,
        null,
        null,
        null,
        null,
        null,
        null,
      );
      await entered;
      assert.equal(deregisterLlmStreamExecutionIntercept('node_llm_stream_snapshot_target'), true);
      releaseBlocker();
      const stream = await streamPromise;
      const chunks = [];
      for (;;) {
        const chunk = await stream.next();
        if (chunk === null) {
          break;
        }
        chunks.push(chunk);
      }
      assert.deepEqual(chunks, [{ downstream: true }, { snapshotted: true }]);
    } finally {
      releaseBlocker();
      deregisterLlmStreamExecutionIntercept('node_llm_stream_snapshot_blocker');
      deregisterLlmStreamExecutionIntercept('node_llm_stream_snapshot_target');
    }
  });

  it('completed deregistered stream intercepts do not keep Node alive', () => {
    const modulePath = JSON.stringify(path.join(nodeDir, 'dist', 'index.js'));
    const script = `
      import { createRequire } from 'node:module';
      const require = createRequire(import.meta.url);
      const lib = require(${modulePath});
      const request = {
        headers: {},
        content: { messages: [], model: 'test-model' },
      };
      lib.registerLlmStreamExecutionIntercept('process-exit-stream', 10, async (value, _context, next) => next(value));
      const stream = await lib.llmStreamCallExecute(
        'process-exit-llm',
        request,
        async function* () {
          yield { done: true };
        },
        null,
        null,
        null,
        null,
        null,
        null,
        null,
      );
      while (await stream.next() !== null) {}
      await stream.close();
      if (!lib.deregisterLlmStreamExecutionIntercept('process-exit-stream')) {
        throw new Error('stream intercept was not deregistered');
      }
    `;

    execFileSync(process.execPath, ['--input-type=module', '--eval', script], {
      stdio: 'inherit',
      timeout: 5_000,
    });
  });

  it('awaiting collectors and finalizers do not starve the runtime', () => {
    const modulePath = JSON.stringify(path.join(nodeDir, 'dist', 'index.js'));
    const script = `
      import { availableParallelism } from 'node:os';
      import { createRequire } from 'node:module';
      const require = createRequire(import.meta.url);
      const lib = require(${modulePath});
      const request = {
        headers: {},
        content: { messages: [], model: 'test-model' },
      };
      const count = availableParallelism() * 2;
      const streams = await Promise.all(
        Array.from({ length: count }, (_, index) =>
          lib.llmStreamCallExecute(
            \`starvation-\${index}\`,
            request,
            async function* () {
              yield { token: 'first' };
              yield { token: 'second' };
            },
            async () => {
              await lib.flushSubscribers();
            },
            async () => {
              await lib.llmCallExecuteAsync(\`starvation-inner-\${index}\`, request, async () => ({}));
              return {};
            },
          ),
        ),
      );
      await Promise.all(
        streams.map(async (stream) => {
          while ((await stream.next()) !== null) {}
          await stream.close();
        }),
      );
    `;

    execFileSync(process.execPath, ['--input-type=module', '--eval', script], {
      stdio: 'inherit',
      timeout: 10_000,
    });
  });

  it('abandoned streams with a collector and finalizer do not keep Node alive', () => {
    const modulePath = JSON.stringify(path.join(nodeDir, 'dist', 'index.js'));
    const script = `
      import { createRequire } from 'node:module';
      const require = createRequire(import.meta.url);
      const lib = require(${modulePath});
      const request = {
        headers: {},
        content: { messages: [], model: 'test-model' },
      };
      const stream = await lib.llmStreamCallExecute(
        'process-exit-abandoned-llm',
        request,
        async function* () {
          yield { token: 'first' };
          await new Promise(() => {});
        },
        () => {},
        () => ({}),
      );
      globalThis.retainedStream = stream;
      const first = await stream.next();
      if (first?.token !== 'first') {
        throw new Error('expected the first chunk before abandoning the stream');
      }
    `;

    execFileSync(process.execPath, ['--input-type=module', '--eval', script], {
      stdio: 'inherit',
      timeout: 5_000,
    });
  });

  it('a producer parked on a full buffer does not keep Node alive, in both modes', () => {
    const modulePath = JSON.stringify(path.join(nodeDir, 'dist', 'index.js'));
    for (const forwarded of [false, true]) {
      const script = `
        import { createRequire } from 'node:module';
        const require = createRequire(import.meta.url);
        const lib = require(${modulePath});
        lib.__testForceStreamForwarding(${forwarded});
        const request = {
          headers: {},
          content: { messages: [], model: 'test-model' },
        };
        const stream = await lib.llmStreamCallExecute(
          'process-exit-full-buffer-llm',
          request,
          async function* () {
            for (let index = 0; index < 100; index += 1) {
              yield { index };
            }
          },
          () => {},
          () => ({}),
        );
        globalThis.retainedStream = stream;
        const first = await stream.next();
        if (first?.index !== 0) {
          throw new Error('expected the first chunk before retaining the stream');
        }
      `;

      execFileSync(process.execPath, ['--input-type=module', '--eval', script], {
        stdio: 'inherit',
        timeout: 5_000,
      });
    }
  });

  it('stream execution intercept rejects invalid next request payloads', async () => {
    registerLlmStreamExecutionIntercept('node_llm_stream_invalid_next', 10, async (_native, _context, next) => {
      return next({
        headers: 1,
        content: {
          model: 'broken',
        },
      });
    });

    await assert.rejects(
      () =>
        llmStreamCallExecute(
          'stream_invalid_next_llm',
          makeNative(),
          async function* () {
            yield { chunk: true };
          },
          null,
          null,
          null,
          null,
          null,
          null,
          null,
        ),
      /invalid LlmRequest from JS next/i,
    );

    deregisterLlmStreamExecutionIntercept('node_llm_stream_invalid_next');
  });

  it('standalone request intercepts helper applies intercept chain', async () => {
    const contributionFixture = JSON.parse(
      readFileSync(
        new URL('../../types/tests/fixtures/llm_optimization_contribution_v1.json', import.meta.url),
        'utf8',
      ),
    );
    registerLlmRequestIntercept('node_llm_req_helper', 10, false, ({ request, annotated }) => {
      request.content.helper = true;
      return {
        request,
        annotated,
        pendingMarks: [
          {
            name: 'request.first',
            categoryProfile: { subtype: 'optimizer.saved_tokens' },
            data: { order: 1 },
            dataSchema: { name: 'example.pending', version: '1' },
            severity: 'info',
          },
          { name: 'request.second', metadata: { source: 'node' } },
        ],
        optimizationContributions: [contributionFixture],
      };
    });

    const result = await llmRequestIntercepts('helper_llm', makeNative());
    assert.equal(result.request.content.helper, true);
    assert.equal(result.annotated, null);
    assert.deepEqual(result.pendingMarks, [
      {
        name: 'request.first',
        category: null,
        categoryProfile: { subtype: 'optimizer.saved_tokens' },
        data: { order: 1 },
        dataSchema: { name: 'example.pending', version: '1' },
        metadata: null,
        severity: 'info',
      },
      {
        name: 'request.second',
        category: null,
        categoryProfile: null,
        data: null,
        dataSchema: null,
        metadata: { source: 'node' },
        severity: null,
      },
    ]);
    assert.deepEqual(result.optimizationContributions, [contributionFixture]);
    deregisterLlmRequestIntercept('node_llm_req_helper');
  });

  it('generated request-intercept declarations reference the canonical open optimization type', () => {
    const declarations = readFileSync(new URL('../binding.d.ts', import.meta.url), 'utf8');
    const openKind = "kind: 'input_compression' | 'model_routing' | (string & {})";

    assert.equal(declarations.split(openKind).length - 1, 1);
    assert.match(declarations, /registerLlmRequestIntercept<[^\n]*LlmRequestInterceptOutcomeCompatible</);
    assert.match(declarations, /scopeRegisterLlmRequestIntercept<[^\n]*LlmRequestInterceptOutcomeCompatible</);
  });

  it('generated LLM sanitizer declarations expose directional codec contexts', () => {
    const declarations = readFileSync(new URL('../binding.d.ts', import.meta.url), 'utf8');

    assert.equal(
      declarations.split('context: LlmSanitizeRequestContext').length - 1,
      3,
      'global, scope-local, and plugin-context sanitizer declarations must expose the request codec context',
    );
    assert.equal(
      declarations.split('context: LlmSanitizeResponseContext').length - 1,
      3,
      'global, scope-local, and plugin-context sanitizer declarations must expose the response codec context',
    );
    assert.match(declarations, /export type EventMetadata = Record<string, EventMetadataValue>/);
    assert.doesNotMatch(declarations, /import\('\.\/plugin'\)\./);
    assert.doesNotMatch(declarations, /registerLlmSanitizeRequestGuardrail\([^\n]*\.\.\.args: any\[\]/);
  });

  it('generated streaming LLM declarations expose the producer, collector, and finalizer contracts', () => {
    const declarations = readFileSync(new URL('../binding.d.ts', import.meta.url), 'utf8');

    assert.match(
      declarations,
      /llmStreamCallExecute<[^\n]*func: \(request: LlmRequestShape, signal: AbortSignal\) => AsyncIterable<TChunk> \| Promise<AsyncIterable<TChunk>>/,
    );
    assert.match(declarations, /llmStreamCallExecute<[^\n]*collector\?: \(chunk: Json\) => void \| Promise<void>/);
    assert.match(declarations, /llmStreamCallExecute<[^\n]*finalizer\?: \(\) => TAggregate \| Promise<TAggregate>/);
  });

  it('generated middleware declarations expose Promise-aware callback types', () => {
    const declarations = readFileSync(new URL('../binding.d.ts', import.meta.url), 'utf8');
    const registrations = [
      'registerToolSanitizeRequestGuardrail',
      'registerToolSanitizeResponseGuardrail',
      'registerToolConditionalExecutionGuardrail',
      'registerToolRequestIntercept',
      'registerToolExecutionIntercept',
      'registerLlmSanitizeRequestGuardrail',
      'registerLlmSanitizeResponseGuardrail',
      'registerLlmConditionalExecutionGuardrail',
      'registerLlmRequestIntercept',
      'registerLlmExecutionIntercept',
      'registerLlmStreamExecutionIntercept',
      'scopeRegisterToolSanitizeRequestGuardrail',
      'scopeRegisterToolSanitizeResponseGuardrail',
      'scopeRegisterToolConditionalExecutionGuardrail',
      'scopeRegisterToolRequestIntercept',
      'scopeRegisterToolExecutionIntercept',
      'scopeRegisterLlmSanitizeRequestGuardrail',
      'scopeRegisterLlmSanitizeResponseGuardrail',
      'scopeRegisterLlmConditionalExecutionGuardrail',
      'scopeRegisterLlmRequestIntercept',
      'scopeRegisterLlmExecutionIntercept',
      'scopeRegisterLlmStreamExecutionIntercept',
    ];

    for (const registration of registrations) {
      const declaration = declarations.match(
        new RegExp(String.raw`export declare function ${registration}[<(][^\n]+`),
      )?.[0];
      assert.ok(declaration, `missing declaration for ${registration}`);
      assert.doesNotMatch(declaration, /\.\.\.args: any\[\]/, `${registration} must not expose an any callback`);
      assert.match(declaration, /Promise</, `${registration} must expose its Promise callback form`);
    }
    assert.equal(
      declarations.match(
        /next: <TNextRequest extends LlmRequestCompatible<TNextRequest>>\(\s*request: TNextRequest,?\s*\) => Promise<AsyncIterable<Json>>/g,
      ).length,
      3,
      'global, scope-local, and plugin-context stream intercept declarations must expose the lazy next contract',
    );
    assert.equal(
      declarations.match(
        /next: <TNextArgs extends JsonCompatible<TNextArgs>>\(\s*args: TNextArgs,?\s*\) => ToolExecutionResult \| Promise<ToolExecutionResult>/g,
      ).length,
      3,
      'global, scope-local, and plugin-context tool intercept declarations must expose canonical tool results',
    );
    assert.equal(
      declarations.split('context: ToolExecutionContext').length - 1,
      3,
      'global, scope-local, and plugin-context intercept declarations must expose the tool execution context',
    );
    assert.equal(
      declarations.split('context: LlmExecutionContext').length - 1,
      6,
      'global, scope-local, and plugin-context unary and streaming LLM intercept declarations must expose the execution codec context',
    );
    assert.match(declarations, /export type LlmRequestContext = LlmSanitizeRequestContext/);
    assert.match(declarations, /export type LlmResponseContext = LlmSanitizeResponseContext/);
    assert.match(
      declarations,
      /export interface LlmExecutionContext \{[\s\S]*?requestCodec: LlmRequestContext[\s\S]*?responseCodec: LlmResponseContext \| null/,
    );
    assert.doesNotMatch(declarations, /registerToolExecutionInterceptV2|scopeRegisterToolExecutionInterceptV2/);
  });

  it('plugin declarations expose Promise middleware and the implemented stream contract', () => {
    const declarations = readFileSync(new URL('../binding.d.ts', import.meta.url), 'utf8');
    const pluginDeclarations = readFileSync(new URL('../dist/plugin.d.ts', import.meta.url), 'utf8');
    const context = declarations.match(/export interface PluginContext \{[\s\S]*?\n\}/)?.[0];
    assert.ok(context, 'binding.d.ts must declare PluginContext');

    assert.match(pluginDeclarations, /export type \{[\s\S]*?\bPluginContext,[\s\S]*?\} from '\.\.\/binding\.js'/);
    assert.match(
      declarations,
      /registerPlugin\([^\n]*register: \(pluginConfig: JsonObject, context: PluginContext\) => void/,
    );
    assert.match(context, /registerMarkSanitizeGuardrail<[\s\S]*?Promise<TFields>/);
    assert.match(context, /registerScopeSanitizeStartGuardrail<[\s\S]*?Promise<TFields>/);
    assert.match(context, /registerScopeSanitizeEndGuardrail<[\s\S]*?Promise<TFields>/);
    assert.match(context, /registerToolSanitizeRequestGuardrail<[\s\S]*?TValue \| Promise<TValue>/);
    assert.match(context, /registerToolSanitizeResponseGuardrail<[\s\S]*?TValue \| Promise<TValue>/);
    assert.match(context, /registerLlmSanitizeRequestGuardrail<[\s\S]*?Promise<TRequest \| null>/);
    assert.match(context, /registerLlmSanitizeResponseGuardrail<[\s\S]*?Promise<TResponse \| null>/);
    assert.match(context, /registerLlmConditionalExecutionGuardrail\([\s\S]*?Promise<string \| null>/);
    assert.match(context, /registerLlmRequestIntercept<[\s\S]*?Promise<TOutcome>/);
    assert.match(
      context,
      /registerLlmStreamExecutionIntercept<[\s\S]*?next: <TNextRequest extends LlmRequestCompatible<TNextRequest>>\([\s\S]*?\) => Promise<AsyncIterable<Json>>/,
    );
  });

  it('standalone conditional execution helper throws on rejection', async () => {
    registerLlmConditionalExecutionGuardrail('node_llm_cond_helper', 10, () => 'llm blocked by helper');
    try {
      await assert.rejects(() => llmConditionalExecution(makeNative()), /guardrail rejected/i);
    } finally {
      deregisterLlmConditionalExecutionGuardrail('node_llm_cond_helper');
    }
  });

  it('standalone conditional execution helper resolves when allowed', async () => {
    registerLlmConditionalExecutionGuardrail('node_llm_cond_allow', 10, () => null);
    try {
      await assert.doesNotReject(() => llmConditionalExecution(makeNative()));
    } finally {
      deregisterLlmConditionalExecutionGuardrail('node_llm_cond_allow');
    }
  });
});

describe('LLM event fields', () => {
  it('subscriber receives modelName and payload fields', async () => {
    const events = [];
    const scope = pushScope('llm_event_parent', ScopeType.Agent, null, null);
    registerSubscriber('node_llm_field_sub', (e) => events.push(e));
    try {
      const handle = llmCall(
        'field_llm',
        makeNative(),
        scope,
        LLM_ATTR_STATELESS,
        {
          start: true,
        },
        {
          meta: true,
        },
        'gpt-field-model',
      );
      assert.equal(handle.attributes, LLM_ATTR_STATELESS);
      assert.equal(handle.parentUuid, scope.uuid);
      llmCallEnd(
        handle,
        {
          ok: true,
        },
        {
          end: true,
        },
        {
          final: true,
        },
      );

      await flushSubscribers();

      const start = events.find(
        (e) => e.name === 'field_llm' && e.kind === 'scope' && e.category === 'llm' && e.scope_category === 'start',
      );
      const end = events.find(
        (e) => e.name === 'field_llm' && e.kind === 'scope' && e.category === 'llm' && e.scope_category === 'end',
      );
      assert.equal(start.category_profile.model_name, 'gpt-field-model');
      assert.deepEqual(start.data, {
        headers: {},
        content: {
          messages: [],
          model: 'test-model',
        },
      });
      assert.deepEqual(end.data, {
        ok: true,
      });
    } finally {
      deregisterSubscriber('node_llm_field_sub');
      popScope(scope);
    }
  });
});

describe('process exit with queued codec callbacks', () => {
  it('refuses a response codec call queued during exit instead of aborting the process', () => {
    const script = `
      const {
        LlmRequest,
        llmCallExecute,
        registerLlmSanitizeResponseGuardrail,
        OpenAIChatCodec,
      } = require(${JSON.stringify(path.join(nodeDir, 'dist', 'index.js'))});
      let release;
      registerLlmSanitizeResponseGuardrail('exit_window', 10, (response) => new Promise((resolve) => {
        release = () => resolve(response);
      }));
      const codec = new OpenAIChatCodec();
      process.on('exit', () => {
        release();
        Promise.resolve().then(() => {}).then(() => {}).then(() => {}).then(() => {
          const end = Date.now() + 300;
          while (Date.now() < end) {}
        });
      });
      (async () => {
        await llmCallExecute(
          'openai-chat',
          new LlmRequest({}, { model: 'gpt-4o-mini', messages: [] }),
          () => ({ choices: [] }),
          null,
          null,
          null,
          null,
          'gpt-4o-mini',
          (request) => codec.decode(request),
          (args) => codec.encode(args.annotated, args.original),
          (response) => codec.decodeResponse(response),
        );
        while (release === undefined) {
          await new Promise((resolve) => setTimeout(resolve, 1));
        }
      })();
    `;
    const result = spawnSync(process.execPath, ['--eval', script], { encoding: 'utf8', timeout: 30_000 });
    assert.equal(result.signal, null, result.stderr);
    assert.equal(result.status, 0, result.stderr);
    assert.match(
      result.stderr,
      /JS response codec decode callback failed: could not queue the callback: Node environment is shutting down/,
    );
  });
});

describe('LLM application execution context', () => {
  const identity = { toJson: (value) => value, fromJson: (value) => value };
  const request = { headers: {}, content: { model: 'test-model' } };
  for (const streaming of [false, true]) {
    it(`preserves isolated context through ${streaming ? 'streaming' : 'unary'} intercepts`, async () => {
      const { typedLlmExecute, typedLlmStreamExecute } = require('../dist/typed.js');
      const seen = [];
      const order = [];
      const register = streaming ? registerLlmStreamExecutionIntercept : registerLlmExecutionIntercept;
      const deregister = streaming ? deregisterLlmStreamExecutionIntercept : deregisterLlmExecutionIntercept;
      register('application-context-outer', 1, async (request, context, next) => {
        order.push('outer');
        if (context.executionContext) context.executionContext.data = { changed: true };
        return next(request);
      });
      register('application-context-inner', 2, async (request, context, next) => {
        order.push('inner');
        seen.push(context.executionContext);
        return next(request);
      });
      try {
        for (const supplied of [null, {}, { data: {} }, { data: { private: 'sentinel' } }]) {
          if (streaming) {
            const stream = await typedLlmStreamExecute(
              'context',
              request,
              async function* () {
                yield { chunk: 1 };
              },
              () => {},
              () => ({}),
              identity,
              identity,
              { executionContext: supplied },
            );
            assert.deepEqual(await stream.next(), { chunk: 1 });
            assert.equal(await stream.next(), null);
          } else {
            assert.deepEqual(
              await typedLlmExecute('context', request, () => ({ ok: true }), identity, { executionContext: supplied }),
              { ok: true },
            );
          }
          assert.deepEqual(seen.at(-1), supplied);
          assert.deepEqual(order.splice(0), ['outer', 'inner']);
        }
      } finally {
        deregister('application-context-outer');
        deregister('application-context-inner');
      }
    });
  }
  it('rejects invalid contexts before middleware or the provider and ignores inherited properties', async () => {
    const { typedLlmExecute } = require('../dist/typed.js');
    const schema = 'LLM execution context does not match ApplicationExecutionContext JSON Schema';
    let deep = {};
    for (let i = 0; i < 2000; i++) deep = { child: deep };
    const cases = [
      [[], schema],
      [{ unknown: 1 }, schema],
      [{ data: {}, extra: 1 }, schema],
      [{ data: null }, schema],
      [{ data: [] }, schema],
      [{ data: { value: Number.NaN } }, schema],
      [{ data: { value: Number.POSITIVE_INFINITY } }, schema],
      [{ data: { value: undefined } }, schema],
      [{ data: { value: () => null } }, schema],
      [{ data: { value: Symbol('value') } }, schema],
      [{ data: { value: 1n } }, schema],
      [{ data: { huge: 'x'.repeat(16384) } }, 'LLM execution context exceeds 16384 serialized bytes'],
      [deep, 'LLM execution context exceeds 64 container levels (root object is level 1)'],
    ];
    let calls = 0;
    const provider = () => {
      calls++;
      return {};
    };
    const executes = [
      (context) => typedLlmExecute('invalid', request, provider, identity, { executionContext: context }),
      (context) =>
        llmCallExecute('invalid', request, provider, null, null, null, null, null, null, null, null, null, context),
      (context) =>
        llmCallExecuteAsync(
          'invalid',
          request,
          provider,
          null,
          null,
          null,
          null,
          null,
          null,
          null,
          null,
          null,
          context,
        ),
      (context) =>
        llmStreamCallExecute(
          'invalid',
          request,
          provider,
          null,
          null,
          null,
          null,
          null,
          null,
          null,
          null,
          null,
          null,
          null,
          context,
        ),
    ];
    const countCall = async (request, context, next) => {
      calls++;
      return next(request);
    };
    registerLlmExecutionIntercept('invalid-context-execution', 1, countCall);
    registerLlmStreamExecutionIntercept('invalid-context-stream', 1, countCall);
    try {
      for (const execute of executes) {
        for (const [value, message] of cases) {
          await assert.rejects(async () => execute(value), { message });
        }
      }
      assert.equal(calls, 0);
    } finally {
      deregisterLlmExecutionIntercept('invalid-context-execution');
      deregisterLlmStreamExecutionIntercept('invalid-context-stream');
    }
    registerLlmExecutionIntercept('application-own-context', 1, async (request, context, next) => {
      assert.deepEqual(context.executionContext, { data: { own: true } });
      return next(request);
    });
    try {
      await typedLlmExecute('own', request, () => ({}), identity, {
        executionContext: { data: Object.assign(Object.create({ inherited: true }), { own: true }) },
      });
    } finally {
      deregisterLlmExecutionIntercept('application-own-context');
    }
  });
});

describe('LLM context Unicode integrity', () => {
  for (const streaming of [false, true]) {
    it(`preserves literal object keys in ${streaming ? 'streaming' : 'unary'} contexts`, async () => {
      const { typedLlmExecute, typedLlmStreamExecute } = require('../dist/typed.js');
      const identity = { toJson: (value) => value, fromJson: (value) => value };
      const supplied = JSON.parse(
        '{"data":{"__proto__":{"approved":true},"nested":[{"__proto__":null,"nul\\u0000key":"value"}]}}',
      );
      const register = streaming ? registerLlmStreamExecutionIntercept : registerLlmExecutionIntercept;
      const deregister = streaming ? deregisterLlmStreamExecutionIntercept : deregisterLlmExecutionIntercept;
      let calls = 0;
      register('literal-context-keys', 1, async (request, context, next) => {
        calls++;
        assert.deepEqual(context.executionContext, supplied);
        assert.equal(Object.getPrototypeOf(context.executionContext.data), Object.prototype);
        assert.equal(Object.hasOwn(context.executionContext.data, '__proto__'), true);
        assert.equal(context.executionContext.data.approved, undefined);
        assert.equal(Object.hasOwn(context.executionContext.data.nested[0], '__proto__'), true);
        return next(request);
      });
      try {
        const request = { headers: {}, content: {} };
        if (streaming) {
          const stream = await typedLlmStreamExecute(
            'literal-keys',
            request,
            async function* () {
              yield {};
            },
            () => {},
            () => ({}),
            identity,
            identity,
            { executionContext: supplied },
          );
          assert.deepEqual(await stream.next(), {});
          assert.equal(await stream.next(), null);
        } else {
          await typedLlmExecute('literal-keys', request, () => ({}), identity, { executionContext: supplied });
        }
        assert.equal(calls, 1);
      } finally {
        deregister('literal-context-keys');
      }
    });
  }

  it('rejects unpaired surrogates without running middleware or the provider', async () => {
    const { typedLlmExecute } = require('../dist/typed.js');
    const identity = { toJson: (v) => v, fromJson: (v) => v };
    const request = { headers: {}, content: {} };
    let middlewareCalls = 0;
    registerLlmExecutionIntercept('unicode-context', 1, async (request, context, next) => {
      middlewareCalls++;
      return next(request);
    });
    try {
      for (const data of [{ ['\uD800']: 1, ['\uFFFD']: 2 }, { value: '\uD800' }, { value: '\uDC00' }]) {
        await assert.rejects(
          typedLlmExecute('invalid-unicode', request, () => assert.fail('provider ran'), identity, {
            executionContext: { data },
          }),
          { message: 'LLM execution context does not match ApplicationExecutionContext JSON Schema' },
        );
      }
      assert.equal(middlewareCalls, 0);
      const data = { ['\uD83D\uDE00']: '\uD83D\uDE00', ['\uFFFD']: '\uFFFD' };
      registerLlmExecutionIntercept('unicode-roundtrip', 2, async (request, context, next) => {
        assert.deepEqual(context.executionContext, { data });
        return next(request);
      });
      await typedLlmExecute('valid-unicode', request, () => ({}), identity, { executionContext: { data } });
      assert.equal(middlewareCalls, 1);
    } finally {
      deregisterLlmExecutionIntercept('unicode-context');
      deregisterLlmExecutionIntercept('unicode-roundtrip');
    }
  });
});
