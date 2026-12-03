// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { it } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const lib = require('../dist/index.js');
const typed = require('../dist/typed.js');

const kinds = ['tool', 'toolAsync', 'llm', 'llmAsync', 'stream', 'typedTool', 'typedLlm', 'typedStream'];

function callShape(kind) {
  const isTool = kind.toLowerCase().includes('tool');
  const isStream = kind.toLowerCase().includes('stream');
  const prefix = isTool ? 'Tool' : 'Llm';
  return { isTool, isStream, prefix, executionPrefix: isStream ? 'LlmStream' : prefix };
}

function registerStages(kind, calls) {
  const { isTool, prefix, executionPrefix } = callShape(kind);
  lib[`register${prefix}ConditionalExecutionGuardrail`]('options', 0, () => {
    calls.push('conditional');
    return null;
  });
  lib[`register${prefix}RequestIntercept`]('options', 0, false, () => {
    calls.push('request');
    return isTool ? { rewritten: true } : { request: { headers: {}, content: { rewritten: true } } };
  });
  lib[`register${executionPrefix}ExecutionIntercept`]('options', 0, async (...args) => {
    calls.push('execution');
    return isTool ? args[1](args[0].args) : args[2](args[0]);
  });
  return () => {
    lib[`deregister${prefix}ConditionalExecutionGuardrail`]('options');
    lib[`deregister${prefix}RequestIntercept`]('options');
    lib[`deregister${executionPrefix}ExecutionIntercept`]('options');
  };
}

function execute(kind, executionOptions, callback) {
  const { isTool, isStream } = callShape(kind);
  async function* stream(req) {
    yield callback(req);
  }
  const req = { headers: {}, content: { original: true } };
  const codec = new typed.JsonPassthrough();
  if (kind === 'typedTool') {
    return typed.typedToolExecute('options-call', { original: true }, callback, codec, codec, { executionOptions });
  }
  if (kind === 'typedLlm') {
    return typed.typedLlmExecute('options-call', req, callback, codec, { executionOptions });
  }
  if (kind === 'typedStream') {
    return typed.typedLlmStreamExecute(
      'options-call',
      req,
      stream,
      () => {},
      () => ({}),
      codec,
      codec,
      { executionOptions },
    );
  }
  if (isTool) {
    const run = kind === 'toolAsync' ? lib.toolCallExecuteAsync : lib.toolCallExecute;
    return run('options-call', { original: true }, callback, null, null, null, null, null, executionOptions);
  }
  if (isStream) {
    return lib.llmStreamCallExecute(
      'options-call',
      req,
      stream,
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
      executionOptions,
    );
  }
  const run = kind === 'llmAsync' ? lib.llmCallExecuteAsync : lib.llmCallExecute;
  return run('options-call', req, callback, null, null, null, null, null, null, null, null, executionOptions);
}

async function collect(stream) {
  const chunks = [];
  for (;;) {
    const chunk = await stream.next();
    if (chunk === null) break;
    chunks.push(chunk);
  }
  await stream.close();
  return chunks;
}

function toolCallback(calls) {
  return (arg) => {
    calls.push('callback');
    return { result: arg, annotation: { opaque: true } };
  };
}

for (const kind of kinds) {
  it(`per-call stage combinations: ${kind}`, async () => {
    const calls = [];
    const { isTool, isStream } = callShape(kind);
    const deregister = registerStages(kind, calls);
    try {
      for (let mask = 0; mask < 8; mask++) {
        calls.length = 0;
        const executionOptions = {
          conditionalExecution: !(mask & 1),
          requestIntercepts: !(mask & 2),
          executionIntercepts: !(mask & 4),
        };
        const expected = executionOptions.requestIntercepts ? { rewritten: true } : { original: true };
        const callback = (arg) => {
          calls.push('callback');
          assert.deepEqual(isTool ? arg : arg.content, expected);
          return isTool ? { result: arg, annotation: { opaque: true } } : arg.content;
        };
        const result = await execute(kind, executionOptions, callback);
        if (isStream) {
          assert.deepEqual(await collect(result), [expected]);
        } else if (isTool) {
          assert.deepEqual(result, { result: expected, annotation: { opaque: true } });
        } else {
          assert.deepEqual(result, expected);
        }
        assert.deepEqual(calls, [
          ...(executionOptions.conditionalExecution ? ['conditional'] : []),
          ...(executionOptions.requestIntercepts ? ['request'] : []),
          ...(executionOptions.executionIntercepts ? ['execution'] : []),
          'callback',
        ]);
      }
    } finally {
      deregister();
    }
  });
}

const invalidOptions = [
  [{ requestIntercept: false }, 'unknown execution option `requestIntercept`'],
  [{ foo: true }, 'unknown execution option `foo`'],
  [[], 'execution options must be an object, received Array'],
  [5, 'execution options must be an object, received Number'],
  ['off', 'execution options must be an object, received String'],
  [{ requestIntercepts: 'no' }, 'execution option `requestIntercepts` must be a boolean, received String'],
  [{ requestIntercepts: null }, 'execution option `requestIntercepts` must be a boolean, received Null'],
];

for (const kind of kinds) {
  it(`invalid execution options are rejected before any stage runs: ${kind}`, async () => {
    const calls = [];
    const deregister = registerStages(kind, calls);
    try {
      for (const [executionOptions, message] of invalidOptions) {
        await assert.rejects(async () => execute(kind, executionOptions, () => calls.push('callback')), {
          code: 'InvalidArg',
          message,
        });
        assert.deepEqual(calls, [], `${JSON.stringify(executionOptions)} ran a stage`);
      }
    } finally {
      deregister();
    }
  });
}

it('execution option fields set to undefined keep their stages running', async () => {
  const calls = [];
  const deregister = registerStages('tool', calls);
  try {
    await execute('tool', { conditionalExecution: undefined, requestIntercepts: false }, toolCallback(calls));
    assert.deepEqual(calls, ['conditional', 'execution', 'callback']);
  } finally {
    deregister();
  }
});

it('inherited enumerable execution options are checked like own fields', async () => {
  const calls = [];
  const deregister = registerStages('tool', calls);
  try {
    await execute('tool', Object.create({ requestIntercepts: false }), toolCallback(calls));
    assert.deepEqual(calls, ['conditional', 'execution', 'callback']);
    calls.length = 0;
    await assert.rejects(async () => execute('tool', Object.create({ foo: true }), toolCallback(calls)), {
      code: 'InvalidArg',
      message: 'unknown execution option `foo`',
    });
    assert.deepEqual(calls, []);
  } finally {
    deregister();
  }
});

it('execution options are read through getters and non-enumerable fields', async () => {
  const calls = [];
  const deregister = registerStages('tool', calls);
  try {
    class Options {
      get requestIntercepts() {
        return false;
      }
    }
    await execute('tool', new Options(), toolCallback(calls));
    assert.deepEqual(calls, ['conditional', 'execution', 'callback']);
    calls.length = 0;
    await execute('tool', Object.defineProperty({}, 'requestIntercepts', { value: false }), toolCallback(calls));
    assert.deepEqual(calls, ['conditional', 'execution', 'callback']);
  } finally {
    deregister();
  }
});

it('binding declarations keep the ExecutionOptions interface', () => {
  const declarations = readFileSync(new URL('../binding.d.ts', import.meta.url), 'utf8').replaceAll(/\r\n/g, '\n');
  assert.match(
    declarations,
    /export interface ExecutionOptions \{\n {2}conditionalExecution\?: boolean;\n {2}requestIntercepts\?: boolean;\n {2}executionIntercepts\?: boolean;\n\}/,
  );
});
