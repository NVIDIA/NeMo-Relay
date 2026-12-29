// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * LLM replay tests for hook correlation, token accounting, capture policy, and diagnostics.
 */
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import { parseConfig } from '../src/config.js';
import { HookReplayBackend } from '../src/hooks-backend.js';
import type { NemoRelayRuntimeModule } from '../src/modules.js';
import type { PluginLogger } from '../src/openclaw-api.js';

describe('LLM replay', () => {
  it('keeps assigned writes when another run only supplies a timing at capacity', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf, { maxRecordsPerKey: 1 });
    const ctx = { sessionId: 'session-1' };
    backend.onLlmInput(llmInput(), ctx);
    backend.onModelCallEnded(modelEnded('original', 1), ctx);
    backend.onBeforeMessageWrite({
      message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'assigned' },
    }, { sessionKey: ctx.sessionId });
    backend.onModelCallEnded({ ...modelEnded('other', 1), runId: 'other' }, ctx);
    backend.onAgentEnd({ runId: 'run-1', messages: [], success: true }, ctx);
    assert.equal(nf.calls.llmCallEnd.length, 1);
    assert.match(JSON.stringify(nf.calls.llmCallEnd[0]?.response), /assigned/);
  });

  it('releases a shared run only after its last owner closes', async () => {
    const backend = createBackend(createNemoRelayRuntime());
    for (const sessionId of ['unrelated', 'a', 'b', 'b']) {
      const ctx = { sessionId, runId: sessionId === 'unrelated' ? 'other' : 'shared' };
      backend.onLlmInput({ ...llmInput(), ...ctx }, ctx);
    }
    await backend.onSessionEnd({ sessionId: 'a', messageCount: 1 }, { sessionId: 'a' });
    await backend.cleanupSession({ runId: 'shared', reason: 'reset' });
    assert.ok(backend.state().sessions.has('b'));
    await backend.onSessionEnd({ sessionId: 'b', messageCount: 1 }, { sessionId: 'b' });
    assert.deepEqual([...backend.state().runOwners.keys()], ['other']);
  });

  it('keeps buffered input across a wall clock correction', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    backend.onLlmInput(llmInput(), {});
    const original = Date.now;
    try {
      Date.now = () => original() + 3_600_000;
      backend.onLlmOutput(llmOutput(), {});
    } finally {
      Date.now = original;
    }
    assert.match(JSON.stringify(nf.calls.llmCall[0]?.request), /hello/);
  });

  it('routes writes and tool results to a timed run without an input during overlap', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const ctx = { sessionId: 'session-1' };
    const write = (message: Record<string, unknown>) =>
      backend.onBeforeMessageWrite({ message }, { sessionKey: ctx.sessionId });
    backend.onLlmInput({ ...llmInput(), runId: 'other' }, ctx);
    backend.onModelCallEnded(modelEnded('first', 1), ctx);
    write({ role: 'assistant', provider: 'openai', model: 'gpt-4', toolCalls: [{ id: 'abc', name: 'read' }] });
    write({ role: 'toolResult', toolCallId: 'abc', content: 'result' });
    backend.onModelCallEnded(modelEnded('second', 1), ctx);
    write({ role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'reply' });
    backend.onAgentEnd({ runId: 'run-1', messages: [], success: true }, ctx);
    assert.deepEqual(nf.calls.llmCallEnd.map(c => (c.metadata as { callId: string }).callId), ['first', 'second']);
    assert.match(JSON.stringify(nf.calls.llmCall[1]?.request), /"tool_call_id":"abc"/);
  });

  it('never shifts the next reply onto the timing of a skipped write', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const ctx = { sessionId: 'session-1' };
    backend.onLlmInput(llmInput(), ctx);
    backend.onLlmInput({ ...llmInput(), runId: 'other' }, ctx);
    const write = (content: string) => backend.onBeforeMessageWrite({
      message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content },
    }, { sessionKey: ctx.sessionId });
    write('ambiguous');
    for (const id of ['first', 'second']) backend.onModelCallEnded(modelEnded(id, 1), ctx);
    write('second');
    backend.onAgentEnd({ runId: 'run-1', messages: [], success: true }, ctx);
    assert.equal(nf.calls.llmCallEnd.length, 0);
  });

  it('attributes an interleaved write only to the run with completed timing', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const ctx = { sessionId: 'session-1' };
    backend.onLlmInput(llmInput(), ctx);
    backend.onLlmInput({ ...llmInput(), runId: 'other' }, ctx);
    backend.onModelCallEnded(modelEnded('first', 1), ctx);
    backend.onBeforeMessageWrite({
      message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'first' },
    }, { sessionKey: ctx.sessionId });
    backend.onAgentEnd({ runId: 'run-1', messages: [], success: true }, ctx);
    assert.equal(nf.calls.llmCallEnd.length, 1);
    assert.equal((nf.calls.llmCallEnd[0]!.metadata as { callId: string }).callId, 'first');
  });

  it('replays llm output with buffered input under the session root', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);

    backend.onLlmInput(
      {
        runId: 'run-1',
        sessionId: 'session-1',
        provider: 'openai',
        model: 'gpt-4',
        systemPrompt: 'be concise',
        prompt: 'hello',
        historyMessages: [],
        imagesCount: 0,
      },
      { runId: 'run-1', sessionId: 'session-1', agentId: 'agent-1' },
    );
    backend.onLlmOutput(
      {
        runId: 'run-1',
        sessionId: 'session-1',
        provider: 'openai',
        model: 'gpt-4',
        assistantTexts: ['  hi\n '],
        resolvedRef: 'provider/model',
        harnessId: 'harness-1',
        usage: { input: 2, output: 3 },
      },
      { runId: 'run-1', sessionId: 'session-1', agentId: 'agent-1' },
    );

    assert.equal(nf.calls.llmCall.length, 1);
    assert.equal(nf.calls.llmCallEnd.length, 1);
    assert.equal(backend.state().counters.llmSpansReplayed, 1);
    assert.equal(backend.state().llmInputs.size, 0);
    const request = nf.calls.llmCall[0]?.request as ReplayRequest;
    assert.deepEqual(request.content.messages, [
      { role: 'system', content: 'be concise' },
      { role: 'user', content: 'hello' },
    ]);
    assert.equal('systemPrompt' in request.content, false);
    assert.equal('prompt' in request.content, false);
    assert.equal(nf.calls.llmCall[0]?.data, null);
    assert.deepEqual(nf.calls.llmCall[0]?.metadata, {
      source: 'openclaw.llm_output',
      runId: 'run-1',
      sessionId: 'session-1',
      agentId: 'agent-1',
      provider: 'openai',
      model: 'gpt-4',
    });
    assertNoOverclaimedReplayMetadata(nf.calls.llmCall[0]?.metadata);
    const response = nf.calls.llmCallEnd[0]?.response as ReplayResponse;
    assert.equal(response.choices[0].message.content, '  hi\n ');
    assert.equal(nf.calls.llmCallEnd[0]?.data, null);
    assert.deepEqual(nf.calls.llmCallEnd[0]?.metadata, {
      source: 'openclaw.llm_output',
      assistantTextsCount: 1,
      resolvedRef: 'provider/model',
      harnessId: 'harness-1',
      runId: 'run-1',
      sessionId: 'session-1',
      agentId: 'agent-1',
      provider: 'openai',
      model: 'gpt-4',
    });
    assertNoOverclaimedReplayMetadata(nf.calls.llmCallEnd[0]?.metadata);
    assert.deepEqual(response.usage, {
      prompt_tokens: 2,
      completion_tokens: 3,
      total_tokens: 5,
    });
    assert.equal('token_usage' in response, false);
  });

  it('ignores tool-shaped blocks from a non-assistant fallback message', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    backend.onLlmInput(llmInput(), {});
    backend.onLlmOutput({
      ...llmOutput(), lastAssistant: {
        role: 'user', content: [{ type: 'toolCall', name: 'private-user-field' }],
      },
    }, {});
    const response = nf.calls.llmCallEnd[0]?.response as ReplayResponse;
    assert.equal(response.choices[0].finish_reason, 'stop');
    assert.doesNotMatch(JSON.stringify(response), /private-user-field/);
  });

  it('does not export a named text block as a tool call', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    backend.onLlmInput(llmInput(), {});
    backend.onLlmOutput({
      ...llmOutput(), assistantTexts: [],
      lastAssistant: { role: 'assistant', content: [{ name: 'private-label', text: 'answer' }] },
    }, {});
    const response = nf.calls.llmCallEnd[0]?.response as ReplayResponse;
    assert.equal(response.choices[0].message.content, 'answer');
    assert.equal(response.choices[0].finish_reason, 'stop');
    assert.doesNotMatch(JSON.stringify(response), /private-label/);
  });

  it('recovers visible text from lastAssistant without copying private blocks or double counting cache', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    backend.onLlmInput(llmInput(), {});
    backend.onLlmOutput({
      ...llmOutput(), assistantTexts: [],
      lastAssistant: { role: 'assistant', content: [
        { type: 'thinking', name: 'private-name', text: 'private' }, { type: 'text', text: '  visible  ' },
      ] },
      usage: { input: 2, cacheRead: 3, cacheWrite: 1, output: 4 },
    }, {});
    const response = nf.calls.llmCallEnd[0]?.response as ReplayResponse;
    assert.equal(response.choices[0].message.content, '  visible  ');
    assert.doesNotMatch(JSON.stringify(response), /private/);
    assert.equal(response.choices[0].finish_reason, 'stop');
    assert.equal(response.usage?.prompt_tokens, 6);
    assert.equal(response.usage?.total_tokens, 10);
  });

  it('preserves tool calls from llm output lastAssistant for ATIF and OpenInference', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);

    backend.onLlmInput(llmInput(), { runId: 'run-1', sessionId: 'session-1' });
    backend.onLlmOutput(
      {
        ...llmOutput(),
        assistantTexts: [],
        lastAssistant: {
          role: 'assistant',
          tool_calls: [
            {
              id: 'call-search-1',
              type: 'function',
              function: {
                name: 'web_search',
                arguments: { query: 'private search' },
              },
            },
          ],
        },
      },
      { runId: 'run-1', sessionId: 'session-1' },
    );

    const response = nf.calls.llmCallEnd[0]?.response as ReplayResponse;
    assert.equal(response.choices[0].message.content, null);
    assert.deepEqual(response.choices[0].message.tool_calls, [
      {
        id: 'call-search-1',
        type: 'function',
        function: {
          name: 'web_search',
          arguments: '{"stripped":true}',
        },
      },
    ]);
    assert.equal(response.choices[0].finish_reason, 'tool_calls');
  });

  it('normalizes Anthropic messages content blocks from message-write replay', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const assistantMessage = {
      role: 'assistant',
      provider: 'anthropic',
      model: 'claude-sonnet-4',
      content: [
        { type: 'text', text: 'I will search for it.' },
        {
          type: 'tool_use',
          id: 'toolu-search-1',
          name: 'web_search',
          input: { query: 'release notes' },
        },
      ],
      usage: {
        input_tokens: 11,
        output_tokens: 7,
        cache_read_input_tokens: 3,
        cache_creation_input_tokens: 5,
        cost: { total: 0.0042 },
      },
    };

    backend.onLlmInput(
      {
        ...llmInput(),
        provider: 'anthropic',
        model: 'claude-sonnet-4',
        prompt: 'Find the release notes.',
        historyMessages: [{ role: 'user', content: [{ type: 'text', text: 'Find the release notes.' }] }],
      },
      { runId: 'run-1', sessionId: 'session-1' },
    );
    backend.onModelCallEnded(
      {
        ...modelEnded('call-1', 42),
        provider: 'anthropic',
        model: 'claude-sonnet-4',
      },
      { runId: 'run-1', sessionId: 'session-1' },
    );
    backend.onBeforeMessageWrite({ message: assistantMessage }, { sessionKey: 'session-1' });
    backend.onAgentEnd(
      {
        runId: 'run-1',
        messages: [
          { role: 'user', content: [{ type: 'text', text: 'Find the release notes.' }] },
          assistantMessage,
        ],
        success: true,
      },
      { runId: 'run-1', sessionId: 'session-1' },
    );

    assert.equal(nf.calls.llmCall.length, 1);
    assert.equal(nf.calls.llmCallEnd.length, 1);
    const request = nf.calls.llmCall[0]?.request as ReplayRequest;
    assert.deepEqual(request.content.messages, [
      { role: 'user', content: 'Find the release notes.' },
    ]);
    const response = nf.calls.llmCallEnd[0]?.response as ReplayResponse;
    assert.equal(response.choices[0].message.content, 'I will search for it.');
    assert.deepEqual(response.choices[0].message.tool_calls, [
      {
        type: 'function',
        id: 'toolu-search-1',
        function: { name: 'web_search', arguments: '{"stripped":true}' },
      },
    ]);
    assert.deepEqual(response.usage, {
      prompt_tokens: 19,
      completion_tokens: 7,
      prompt_tokens_details: { cached_tokens: 3 },
      cached_tokens: 3,
      cache_read_tokens: 3,
      cache_write_tokens: 5,
      total_tokens: 26,
      cost_usd: 0.0042,
    });
    assert.equal(response.choices[0].finish_reason, 'tool_calls');
  });

  it('normalizes OpenAI responses usage from message-write replay', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const assistantMessage = {
      role: 'assistant',
      provider: 'openai',
      model: 'gpt-4.1',
      content: [{ type: 'output_text', text: 'Done.' }],
      usage: {
        input_tokens: 75,
        output_tokens: 20,
        total_tokens: 95,
        input_tokens_details: { cached_tokens: 10 },
      },
    };

    backend.onLlmInput(
      {
        ...llmInput(),
        model: 'gpt-4.1',
        prompt: 'Use the responses endpoint.',
        historyMessages: [{ role: 'user', content: 'Use the responses endpoint.' }],
      },
      { runId: 'run-1', sessionId: 'session-1' },
    );
    backend.onModelCallEnded({ ...modelEnded('call-1', 42), model: 'gpt-4.1' }, { runId: 'run-1', sessionId: 'session-1' });
    backend.onBeforeMessageWrite({ message: assistantMessage }, { sessionKey: 'session-1' });
    backend.onAgentEnd(
      {
        runId: 'run-1',
        messages: [{ role: 'user', content: 'Use the responses endpoint.' }, assistantMessage],
        success: true,
      },
      { runId: 'run-1', sessionId: 'session-1' },
    );

    const response = nf.calls.llmCallEnd[0]?.response as ReplayResponse;
    assert.equal(response.choices[0].message.content, 'Done.');
    assert.deepEqual(response.usage, {
      prompt_tokens: 75,
      completion_tokens: 20,
      prompt_tokens_details: { cached_tokens: 10 },
      cached_tokens: 10,
      cache_read_tokens: 10,
      total_tokens: 95,
    });
  });

  it('uses the observed input time as the fallback llm span start time', () => {
    const now = Date.now;
    const performanceNow = performance.now;
    performance.now = () => Date.now() - performance.timeOrigin;
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);

    try {
      Date.now = () => 1_000;
      backend.onLlmInput(llmInput(), { runId: 'run-1', sessionId: 'session-1' });
      Date.now = () => 1_250;
      backend.onLlmOutput(llmOutput(), { runId: 'run-1', sessionId: 'session-1' });
    } finally {
      performance.now = performanceNow;
      Date.now = now;
    }

    assert.equal(nf.calls.llmCall[0]?.timestamp, 1_000_000);
    assert.equal(nf.calls.llmCallEnd[0]?.timestamp, 1_250_000);
  });

  it('folds cache read and write tokens into prompt token totals', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);

    backend.onLlmInput(llmInput(), { runId: 'run-1', sessionId: 'session-1' });
    backend.onLlmOutput(
      {
        ...llmOutput(),
        usage: {
          input: 1,
          output: 1_454,
          cacheRead: 4_869,
          cacheWrite: 544,
          total: 6_868,
        },
      },
      { runId: 'run-1', sessionId: 'session-1' },
    );

    const response = nf.calls.llmCallEnd[0]?.response as ReplayResponse;
    assert.deepEqual(response.usage, {
      prompt_tokens: 5_414,
      completion_tokens: 1_454,
      prompt_tokens_details: { cached_tokens: 4_869 },
      cached_tokens: 4_869,
      cache_read_tokens: 4_869,
      cache_write_tokens: 544,
      total_tokens: 6_868,
    });
  });

  it('rejects fractional and unsafe token counts while preserving fractional cost', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    backend.onLlmInput(llmInput(), {});
    backend.onLlmOutput({ ...llmOutput(), usage: {
      input: 1.5, output: Number.MAX_SAFE_INTEGER + 1, cost: { total: 0.002 },
    } }, {});
    assert.deepEqual((nf.calls.llmCallEnd[0]?.response as ReplayResponse).usage, { cost_usd: 0.002 });
  });

  it('omits overflowing sums and ignores invalid cache format hints', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    for (const usage of [
      { input: Number.MAX_SAFE_INTEGER, output: 1 },
      { input: Number.MAX_SAFE_INTEGER, cacheRead: 1 },
      { input: -1, prompt_tokens: 5, prompt_tokens_details: { cached_tokens: 2 } },
    ]) {
      backend.onLlmInput(llmInput(), {});
      backend.onLlmOutput({ ...llmOutput(), usage }, {});
    }
    assert.deepEqual(nf.calls.llmCallEnd.map((call) => (call.response as ReplayResponse).usage), [
      { prompt_tokens: Number.MAX_SAFE_INTEGER, completion_tokens: 1 },
      { prompt_tokens_details: { cached_tokens: 1 }, cached_tokens: 1, cache_read_tokens: 1 },
      { prompt_tokens: 5, prompt_tokens_details: { cached_tokens: 2 }, cached_tokens: 2, cache_read_tokens: 2, total_tokens: 5 },
    ]);
  });

  it('preserves explicit prompt usage when the total includes other tokens', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    backend.onLlmInput(llmInput(), {});
    backend.onLlmOutput({ ...llmOutput(), usage: { input: 3, output: 4, total: 12 } }, {});
    const response = nf.calls.llmCallEnd[0]?.response as ReplayResponse;
    assert.deepEqual(response.usage, { prompt_tokens: 3, completion_tokens: 4, total_tokens: 12 });
  });

  it('does not derive impossible prompt tokens from inconsistent usage totals', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);

    backend.onLlmInput(llmInput(), { runId: 'run-1', sessionId: 'session-1' });
    backend.onLlmOutput(
      {
        ...llmOutput(),
        usage: {
          input: 3,
          output: 10,
          total: 5,
        },
      },
      { runId: 'run-1', sessionId: 'session-1' },
    );

    const response = nf.calls.llmCallEnd[0]?.response as ReplayResponse;
    assert.deepEqual(response.usage, {
      prompt_tokens: 3,
      completion_tokens: 10,
    });
  });

  it('replays pending output when matching input arrives and cancels pending queue', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf, { llmOutputGraceMs: 10_000 });

    backend.onLlmOutput(
      {
        runId: 'run-1',
        sessionId: 'session-1',
        provider: 'openai',
        model: 'gpt-4',
        assistantTexts: ['hi'],
      },
      { runId: 'run-1', sessionId: 'session-1' },
    );
    assert.equal(backend.state().llmOutputsPendingInput.size, 1);

    backend.onLlmInput(
      {
        runId: 'run-1',
        sessionId: 'session-1',
        provider: 'openai',
        model: 'gpt-4',
        prompt: 'hello',
        historyMessages: [],
        imagesCount: 0,
      },
      { runId: 'run-1', sessionId: 'session-1' },
    );

    assert.equal(backend.state().llmOutputsPendingInput.size, 0);
    assert.equal(nf.calls.llmCall.length, 1);
    const request = nf.calls.llmCall[0]?.request as ReplayRequest;
    assert.equal(request.content.placeholderRequest, false);
    assert.deepEqual(request.content.messages, [{ role: 'user', content: 'hello' }]);
  });

  it('replays placeholder request when output grace timer expires', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf, { llmOutputGraceMs: 1 });

    backend.onLlmOutput(
      {
        runId: 'run-1',
        sessionId: 'session-1',
        provider: 'openai',
        model: 'gpt-4',
        assistantTexts: ['hi'],
      },
      { runId: 'run-1', sessionId: 'session-1' },
    );

    await delay(10);

    assert.equal(backend.state().llmOutputsPendingInput.size, 0);
    assert.equal(nf.calls.llmCall.length, 1);
    const request = nf.calls.llmCall[0]?.request as ReplayRequest;
    assert.equal(request.content.placeholderRequest, true);
    assert.deepEqual(request.content.messages, []);
  });

  it('does not keep the process alive while waiting for llm output grace', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf, { llmOutputGraceMs: 10_000 });

    backend.onLlmOutput(
      {
        runId: 'run-1',
        sessionId: 'session-1',
        provider: 'openai',
        model: 'gpt-4',
        assistantTexts: ['hi'],
      },
      { runId: 'run-1', sessionId: 'session-1' },
    );

    const pending = [...backend.state().llmOutputsPendingInput.values()][0]?.[0];
    assert.ok(pending?.timer);
    if (isRefableTimer(pending.timer)) {
      assert.equal(pending.timer.hasRef(), false);
    }
    await backend.onSessionEnd({ sessionId: 'session-1', messageCount: 1, reason: 'idle' }, { sessionId: 'session-1' });
    assert.equal(pending.timer, undefined);
  });

  it('replays an admitted output during gateway drain', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf, { llmOutputGraceMs: 10_000 });
    backend.onLlmOutput(llmOutput(), { sessionId: 'session-1' });
    await backend.drainForGatewayStop('shutdown');
    assert.equal(nf.calls.llmCallEnd.length, 1);
    assert.equal(backend.state().sessions.size, 0);
  });

  it('drains pending llm output with placeholder request on session end', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf, { llmOutputGraceMs: 10_000 });

    backend.onLlmOutput(
      {
        runId: 'run-1',
        sessionId: 'session-1',
        provider: 'openai',
        model: 'gpt-4',
        assistantTexts: ['hi'],
      },
      { runId: 'run-1', sessionId: 'session-1' },
    );

    await backend.onSessionEnd({ sessionId: 'session-1', messageCount: 1, reason: 'idle' }, { sessionId: 'session-1' });

    assert.equal(backend.state().llmOutputsPendingInput.size, 0);
    assert.equal(nf.calls.llmCall.length, 1);
    assert.equal(nf.calls.llmCallEnd.length, 1);
    assert.equal(nf.calls.popScope.length, 1);
    const request = nf.calls.llmCall[0]?.request as ReplayRequest;
    assert.equal(request.content.placeholderRequest, true);
    assert.deepEqual(request.content.messages, []);
  });

  it('recovers a timed assistant reply when the summary contains an empty string', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    backend.onLlmInput(llmInput(), {});
    backend.onModelCallEnded(modelEnded('call', 3), {});
    backend.onBeforeMessageWrite({ message: {
      role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'actual reply',
    } }, { sessionKey: 'session-1' });
    backend.onLlmOutput({ ...llmOutput(), assistantTexts: [''] }, {});
    assert.equal((nf.calls.llmCallEnd[0]?.response as ReplayResponse).choices[0].message.content, 'actual reply');
  });

  for (const usage of [{}, { input: 1.5 }, { input: 9 }]) {
    it(`uses valid summary counters or falls back to transcript usage for ${JSON.stringify(usage)}`, () => {
      const nf = createNemoRelayRuntime();
      const backend = createBackend(nf);
      backend.onLlmInput(llmInput(), {});
      backend.onBeforeMessageWrite({ message: {
        role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'reply', usage: { input: 3 },
      } }, { sessionKey: 'session-1' });
      backend.onLlmOutput({ ...llmOutput(), assistantTexts: [], usage }, {});
      assert.equal((nf.calls.llmCallEnd[0]?.response as ReplayResponse).usage?.prompt_tokens, usage.input === 9 ? 9 : 3);
    });
  }

  it('recovers one transcript reply from an empty summary without timing hooks', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const ctx = { sessionId: 'session-1', runId: 'run-1' };
    backend.onLlmInput(llmInput(), ctx);
    backend.onBeforeMessageWrite({ message: {
      role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'visible reply',
    } }, { sessionKey: ctx.sessionId });
    backend.onLlmOutput({ ...llmOutput(), assistantTexts: [] }, ctx);
    backend.onAgentEnd({ runId: ctx.runId, messages: [], success: true }, ctx);
    assert.equal(nf.calls.llmCallEnd.length, 1);
    assert.equal((nf.calls.llmCallEnd[0]?.response as ReplayResponse).choices[0].message.content, 'visible reply');
  });

  it('keeps each tool-loop call when a collapsed or empty output precedes agent_end', () => {
    for (const assistantTexts of [['done'], []]) {
      const nf = createNemoRelayRuntime();
      const backend = createBackend(nf);
      const ctx = { runId: 'run-1', sessionId: 'session-1' };
      backend.onLlmInput(llmInput(), ctx);
      backend.onModelCallEnded({ ...modelEnded('retry', 2), outcome: 'error' }, ctx);
      for (const [id, content] of [['tool', [{ type: 'toolCall', name: 'read' }]], ['reply', 'done']] as const) {
        backend.onModelCallEnded(modelEnded(id, 5), ctx);
        backend.onBeforeMessageWrite({
          message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content },
        }, { sessionKey: ctx.sessionId });
      }
      backend.onLlmOutput({ ...llmOutput(), assistantTexts }, ctx);
      backend.onAgentEnd({ runId: ctx.runId, messages: [], success: true }, ctx);
      assert.deepEqual(nf.calls.llmCallEnd.map((call) => (call.metadata as Record<string, unknown>).callId),
        ['tool', 'reply']);
      backend.emitUnpairedModelCallTimingMarks([...backend.state().sessions.values()][0]!);
      assert.ok(nf.calls.event.some((event) => event.name === 'openclaw.model_call_failed'));
    }
  });

  it('keeps a run named after its session separate from unqualified writes', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const ctx = { sessionId: 'session-1' };
    backend.onLlmInput({ ...llmInput(), runId: ctx.sessionId }, ctx);
    backend.onModelCallEnded({ ...modelEnded('first', 1), runId: ctx.sessionId }, ctx);
    backend.onBeforeMessageWrite({
      message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'first answer' },
    }, { sessionKey: ctx.sessionId });
    backend.onLlmInput({ ...llmInput(), runId: 'other' }, ctx);
    backend.onAgentEnd({ runId: 'other', messages: [], success: true }, ctx);
    assert.equal(nf.calls.llmCallEnd.length, 0);
    backend.onAgentEnd({ runId: ctx.sessionId, messages: [], success: true }, ctx);
    assert.equal(nf.calls.llmCallEnd.length, 1);
  });

  it('isolates overlapping turns when a cancelled attempt is followed by a late reply', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const ctx = { sessionId: 'session-1' };
    for (const runId of ['run-1', 'run-2']) {
      backend.onLlmInput({ ...llmInput(), runId }, ctx);
      backend.onModelCallStarted({ ...modelStarted(runId), runId }, ctx);
    }
    backend.onModelCallEnded({ ...modelEnded('run-1', 1), outcome: 'error', failureKind: 'aborted' }, ctx);
    backend.onBeforeMessageWrite({
      message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'ambiguous' },
    }, { sessionKey: ctx.sessionId });
    backend.onAgentEnd({ runId: 'run-1', messages: [], success: false }, ctx);
    backend.onModelCallEnded({ ...modelEnded('run-2', 4), runId: 'run-2' }, ctx);
    backend.onLlmOutput({ ...llmOutput(), runId: 'run-2' }, ctx);
    await backend.onSessionEnd({ sessionId: ctx.sessionId, messageCount: 1, reason: 'idle' }, ctx);
    assert.deepEqual(nf.calls.llmCallEnd.map((call) => (call.metadata as Record<string, unknown>).callId), ['run-2']);
    assert.ok(nf.calls.event.some((event) => event.name === 'openclaw.model_call_failed'));
    assert.equal(backend.state().modelCallsByCallId.size, 0);
  });

  it('keeps one timing when an end repeats and its start arrives late', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    backend.onLlmInput(llmInput(), {});
    backend.onModelCallEnded(modelEnded('once', 4), {});
    backend.onModelCallStarted(modelStarted('once'), {});
    backend.onModelCallEnded(modelEnded('once', 8), {});
    backend.onLlmOutput(llmOutput(), {});
    const metadata = nf.calls.llmCallEnd[0]!.metadata as Record<string, unknown>;
    assert.equal(metadata.callId, 'once');
    assert.equal(metadata.durationMs, 4);
  });

  it('does not suppress a fallback model write after an untimed direct output', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const ctx = { sessionId: 'session-1', runId: 'run-1' };
    backend.onLlmInput(llmInput(), ctx);
    backend.onLlmOutput(llmOutput(), ctx);
    backend.onModelCallEnded({ ...modelEnded('fallback', 5), model: 'other' }, ctx);
    backend.onBeforeMessageWrite({
      message: { role: 'assistant', provider: 'openai', model: 'other', content: 'fallback reply' },
    }, { sessionKey: ctx.sessionId });
    backend.onAgentEnd({ runId: ctx.runId, messages: [], success: true }, ctx);
    assert.equal(nf.calls.llmCallEnd.length, 2);
    assert.equal((nf.calls.llmCallEnd[1]!.response as ReplayResponse).choices[0].message.content, 'fallback reply');
  });

  it('does not report a previous reply when the next turn fails before answering', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const ctx = { sessionId: 'session-1' };
    const previous = { role: 'assistant', content: 'previous reply' };
    backend.onAgentEnd({ runId: 'first', messages: [previous], success: true }, ctx);
    backend.onAgentEnd({
      runId: 'second', messages: [previous, { role: 'user', content: 'next' }], success: false, error: 'failure',
    }, ctx);
    await backend.onSessionEnd({ ...ctx, messageCount: 2 }, ctx);
    assert.doesNotMatch(JSON.stringify(nf.calls.popScope), /previous reply/);
    assert.match(JSON.stringify(nf.calls.popScope), /second/);
  });

  it('attaches model timing only when timing is unambiguous', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);

    backend.onModelCallStarted(modelStarted('call-1'), { runId: 'run-1', sessionId: 'session-1' });
    backend.onModelCallEnded(modelEnded('call-1', 42), { runId: 'run-1', sessionId: 'session-1' });
    backend.onLlmInput(llmInput(), { runId: 'run-1', sessionId: 'session-1' });
    backend.onLlmOutput(llmOutput(), { runId: 'run-1', sessionId: 'session-1' });

    const metadata = nf.calls.llmCallEnd[0]?.metadata as Record<string, unknown>;
    assert.equal(metadata.durationMs, 42);
    assert.equal(metadata.outcome, 'completed');
    assert.equal(backend.state().counters.llmSpansReplayed, 1);
  });

  it('marks the llm span as an error when the paired model call failed', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);

    backend.onModelCallStarted(modelStarted('call-1'), { runId: 'run-1', sessionId: 'session-1' });
    backend.onModelCallEnded(
      { ...modelEnded('call-1', 42), outcome: 'error', errorCategory: 'Error', failureKind: 'timeout' },
      { runId: 'run-1', sessionId: 'session-1' },
    );
    backend.onLlmInput(llmInput(), { runId: 'run-1', sessionId: 'session-1' });
    backend.onLlmOutput(llmOutput(), { runId: 'run-1', sessionId: 'session-1' });

    const endMetadata = nf.calls.llmCallEnd[0]?.metadata as Record<string, unknown>;
    assert.equal(endMetadata['otel.status_code'], 'ERROR');
    assert.equal(endMetadata['otel.status_description'], 'timeout');
    assert.equal(endMetadata['error.type'], 'timeout');
    const startMetadata = nf.calls.llmCall[0]?.metadata as Record<string, unknown>;
    assert.equal('otel.status_code' in startMetadata, false);
  });

  it('falls back to the error category, then _OTHER, for a failed model call', () => {
    for (const [ended, expected] of [
      [{ outcome: 'error' as const, errorCategory: 'TypeError' }, 'TypeError'],
      [{ outcome: 'error' as const }, '_OTHER'],
    ] as const) {
      const nf = createNemoRelayRuntime();
      const backend = createBackend(nf);
      backend.onModelCallStarted(modelStarted('call-1'), { runId: 'run-1', sessionId: 'session-1' });
      backend.onModelCallEnded({ ...modelEnded('call-1', 42), ...ended }, { runId: 'run-1', sessionId: 'session-1' });
      backend.onLlmInput(llmInput(), { runId: 'run-1', sessionId: 'session-1' });
      backend.onLlmOutput(llmOutput(), { runId: 'run-1', sessionId: 'session-1' });

      const endMetadata = nf.calls.llmCallEnd[0]?.metadata as Record<string, unknown>;
      assert.equal(endMetadata['otel.status_code'], 'ERROR');
      assert.equal(endMetadata['error.type'], expected);
    }
  });

  it('leaves the status to Relay when the paired model call completed', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);

    backend.onModelCallStarted(modelStarted('call-1'), { runId: 'run-1', sessionId: 'session-1' });
    backend.onModelCallEnded(modelEnded('call-1', 42), { runId: 'run-1', sessionId: 'session-1' });
    backend.onLlmInput(llmInput(), { runId: 'run-1', sessionId: 'session-1' });
    backend.onLlmOutput(llmOutput(), { runId: 'run-1', sessionId: 'session-1' });

    const endMetadata = nf.calls.llmCallEnd[0]?.metadata as Record<string, unknown>;
    assert.equal('otel.status_code' in endMetadata, false);
    assert.equal('error.type' in endMetadata, false);
  });

  it('emits ambiguity mark and does not attach ambiguous timing', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);

    backend.onModelCallStarted(modelStarted('call-1'), { runId: 'run-1', sessionId: 'session-1' });
    backend.onModelCallEnded(modelEnded('call-1', 42), { runId: 'run-1', sessionId: 'session-1' });
    backend.onModelCallStarted(modelStarted('call-2'), { runId: 'run-1', sessionId: 'session-1' });
    backend.onModelCallEnded(modelEnded('call-2', 55), { runId: 'run-1', sessionId: 'session-1' });
    backend.onLlmInput(llmInput(), { runId: 'run-1', sessionId: 'session-1' });
    backend.onLlmOutput(llmOutput(), { runId: 'run-1', sessionId: 'session-1' });

    assert.ok(nf.calls.event.some((event) => event.name === 'openclaw.model_call_timing_ambiguous'));
    assert.equal('durationMs' in (nf.calls.llmCallEnd[0]?.metadata as Record<string, unknown>), false);
  });

  it('replays recorded assistant messages as ordered llm spans with usage and timing', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const firstAssistant = {
      role: 'assistant',
      provider: 'openai',
      model: 'gpt-4',
      content: [
        { type: 'thinking', thinking: 'private reasoning', thinkingSignature: 'opaque-signature' },
        { type: 'toolCall', name: 'web_search', arguments: { query: 'answer' } },
      ],
      usage: { input: 10, output: 5, totalTokens: 15 },
      stopReason: 'tool_use',
    };
    const finalAssistant = {
      role: 'assistant',
      provider: 'openai',
      model: 'gpt-4',
      content: [{ type: 'text', text: 'Final answer.' }],
      usage: { input: 20, output: 7, totalTokens: 27 },
      stopReason: 'stop',
    };

    const historyMessages: unknown[] = [];
    backend.onLlmInput(
      { ...llmInput(), prompt: 'Find the answer.', historyMessages },
      { runId: 'run-1', sessionId: 'session-1' },
    );
    historyMessages.push(firstAssistant);
    backend.onModelCallEnded(modelEnded('call-1', 42), { runId: 'run-1', sessionId: 'session-1' });
    backend.onModelCallEnded(modelEnded('call-2', 55), { runId: 'run-1', sessionId: 'session-1' });
    backend.onBeforeMessageWrite({ message: firstAssistant }, { sessionKey: 'session-1' });
    backend.onBeforeMessageWrite(
      { message: { role: 'toolResult', content: 'tool result' } },
      { sessionKey: 'session-1' },
    );
    backend.onBeforeMessageWrite({ message: finalAssistant }, { sessionKey: 'session-1' });
    backend.onAgentEnd(
      {
        runId: 'run-1',
        messages: [
          { role: 'user', content: 'Find the answer.' },
          firstAssistant,
          { role: 'tool', content: 'tool result' },
          finalAssistant,
        ],
        success: true,
        durationMs: 100,
      },
      { runId: 'run-1', sessionId: 'session-1' },
    );

    assert.equal(nf.calls.llmCall.length, 2);
    assert.equal(nf.calls.llmCallEnd.length, 2);
    assert.equal(
      nf.calls.event.some((event) => event.name === 'openclaw.model_call_timing_ambiguous'),
      false,
    );
    const firstResponse = nf.calls.llmCallEnd[0]?.response as ReplayResponse;
    const firstRequest = nf.calls.llmCall[0]?.request as ReplayRequest;
    assert.deepEqual(firstRequest.content.messages, [{ role: 'user', content: 'Find the answer.' }]);
    assert.deepEqual(nf.calls.llmCall[0]?.metadata, {
      source: 'openclaw.before_message_write',
      runId: 'run-1',
      sessionId: 'session-1',
      sessionKey: 'session-1',
      provider: 'openai',
      model: 'gpt-4',
      callId: 'call-1',
      correlation: 'fifo_model_call_timing',
    });
    assert.equal(firstResponse.choices[0].message.content, null);
    assert.deepEqual(nf.calls.llmCallEnd[0]?.metadata, {
      durationMs: 42,
      outcome: 'completed',
      assistantTextsCount: 0,
      source: 'openclaw.before_message_write',
      runId: 'run-1',
      sessionId: 'session-1',
      sessionKey: 'session-1',
      provider: 'openai',
      model: 'gpt-4',
      callId: 'call-1',
      correlation: 'fifo_model_call_timing',
    });
    assert.deepEqual(firstResponse.usage, {
      prompt_tokens: 10,
      completion_tokens: 5,
      total_tokens: 15,
    });
    const secondResponse = nf.calls.llmCallEnd[1]?.response as ReplayResponse;
    const secondRequest = nf.calls.llmCall[1]?.request as ReplayRequest;
    assert.deepEqual(secondRequest.content.messages?.[1], firstResponse.choices[0].message);
    assert.deepEqual(secondRequest.content.messages?.at(-1), {
      role: 'tool', tool_call_id: '', content: '{"stripped":true}',
    });
    assert.equal(secondResponse.choices[0].message.content, 'Final answer.');
    assert.deepEqual(nf.calls.llmCallEnd[1]?.metadata, {
      durationMs: 55,
      outcome: 'completed',
      assistantTextsCount: 1,
      source: 'openclaw.before_message_write',
      runId: 'run-1',
      sessionId: 'session-1',
      sessionKey: 'session-1',
      provider: 'openai',
      model: 'gpt-4',
      callId: 'call-2',
      correlation: 'fifo_model_call_timing',
    });
    assertNoOverclaimedReplayMetadata(nf.calls.llmCallEnd[1]?.metadata);
    assert.deepEqual(secondResponse.usage, {
      prompt_tokens: 20,
      completion_tokens: 7,
      total_tokens: 27,
    });
  });

  it('uses model_call timestamps for recorded assistant message spans', () => {
    const now = Date.now;
    const performanceNow = performance.now;
    performance.now = () => Date.now() - performance.timeOrigin;
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);

    try {
      Date.now = () => 1_000;
      backend.onModelCallStarted(modelStarted('call-1'), { runId: 'run-1', sessionId: 'session-1' });
      Date.now = () => 1_250;
      backend.onModelCallEnded(modelEnded('call-1', 250), { runId: 'run-1', sessionId: 'session-1' });
      Date.now = () => 1_260;
      backend.onBeforeMessageWrite(
        { message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'hi' } },
        { sessionKey: 'session-1' },
      );
      Date.now = () => 2_000;
      backend.onAgentEnd(
        {
          runId: 'run-1',
          messages: [
            { role: 'user', content: 'hello' },
            { role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'hi' },
          ],
          success: true,
        },
        { runId: 'run-1', sessionId: 'session-1' },
      );
    } finally {
      performance.now = performanceNow;
      Date.now = now;
    }

    assert.equal(nf.calls.llmCall[0]?.timestamp, 1_000_000);
    assert.equal(nf.calls.llmCallEnd[0]?.timestamp, 1_250_000);
    assert.equal(nf.calls.pushScope[0]?.timestamp, 1_000_000);
  });

  it('suppresses collapsed llm_output after recorded assistant message replay', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);

    backend.onLlmInput(llmInput(), { runId: 'run-1', sessionId: 'session-1' });
    backend.onModelCallEnded(modelEnded('call-1', 42), { runId: 'run-1', sessionId: 'session-1' });
    backend.onBeforeMessageWrite(
      { message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'hi' } },
      { sessionKey: 'session-1' },
    );
    backend.onAgentEnd(
      {
        runId: 'run-1',
        messages: [
          { role: 'user', content: 'hello' },
          { role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'hi' },
        ],
        success: true,
      },
      { runId: 'run-1', sessionId: 'session-1' },
    );
    backend.onLlmOutput(llmOutput(), { runId: 'run-1', sessionId: 'session-1' });

    assert.equal(nf.calls.llmCall.length, 1);
    assert.equal(nf.calls.llmCallEnd.length, 1);
    assert.equal(backend.state().llmInputs.size, 0);
  });

  it('replays multiple llm_output hooks from the same run', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);

    backend.onLlmInput({ ...llmInput(), prompt: 'first' }, { runId: 'run-1', sessionId: 'session-1' });
    backend.onLlmOutput(
      { ...llmOutput(), assistantTexts: ['first answer'] },
      { runId: 'run-1', sessionId: 'session-1' },
    );
    backend.onLlmInput({ ...llmInput(), prompt: 'second' }, { runId: 'run-1', sessionId: 'session-1' });
    backend.onLlmOutput(
      { ...llmOutput(), assistantTexts: ['second answer'] },
      { runId: 'run-1', sessionId: 'session-1' },
    );

    assert.equal(nf.calls.llmCall.length, 2);
    assert.equal(nf.calls.llmCallEnd.length, 2);
    assert.equal((nf.calls.llmCallEnd[0]?.response as ReplayResponse).choices[0].message.content, 'first answer');
    assert.equal((nf.calls.llmCallEnd[1]?.response as ReplayResponse).choices[0].message.content, 'second answer');
  });

  it('does not reconstruct agent_end transcripts without reliable message-write state', () => {
    const transcriptOnlyNf = createNemoRelayRuntime();
    const transcriptOnlyBackend = createBackend(transcriptOnlyNf);

    transcriptOnlyBackend.onAgentEnd(
      {
        runId: 'run-1',
        messages: [
          { role: 'user', content: 'current question' },
          { role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'current answer' },
        ],
        success: true,
      },
      { runId: 'run-1', sessionId: 'session-1' },
    );

    assert.equal(transcriptOnlyNf.calls.llmCall.length, 0);
    assert.equal(transcriptOnlyNf.calls.llmCallEnd.length, 0);

    const compactedNf = createNemoRelayRuntime();
    const compactedBackend = createBackend(compactedNf);

    compactedBackend.onLlmInput(
      {
        ...llmInput(),
        prompt: 'current question',
        historyMessages: [
          { role: 'user', content: 'previous question 1' },
          { role: 'assistant', content: 'previous answer 1' },
        ],
      },
      { runId: 'run-1', sessionId: 'session-1' },
    );
    compactedBackend.onAgentEnd(
      {
        runId: 'run-1',
        messages: [{ role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'previous answer' }],
        success: true,
      },
      { runId: 'run-1', sessionId: 'session-1' },
    );

    assert.equal(compactedNf.calls.llmCall.length, 0);
    assert.equal(compactedNf.calls.llmCallEnd.length, 0);
  });

  it('replays compacted message-write turns from the latest llm input snapshot', () => {
    const now = Date.now;
    const performanceNow = performance.now;
    performance.now = () => Date.now() - performance.timeOrigin;
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);

    try {
      Date.now = () => now() - 1_000;
      backend.onLlmInput(
        { ...llmInput(), runId: 'old-run', prompt: 'old question' },
        { runId: 'old-run', sessionId: 'session-1' },
      );
      Date.now = now;
      backend.onLlmInput(
        { ...llmInput(), runId: 'run-1', prompt: 'current question' },
        { runId: 'run-1', sessionId: 'session-1' },
      );
    } finally {
      performance.now = performanceNow;
      Date.now = now;
    }

    backend.onModelCallEnded(modelEnded('call-1', 42), { runId: 'run-1', sessionId: 'session-1' });
    backend.onBeforeMessageWrite(
      { message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'current answer' } },
      { sessionKey: 'session-1' },
    );
    backend.onAgentEnd(
      {
        runId: 'run-1',
        messages: [
          { role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'compacted previous answer' },
          { role: 'user', content: 'current question' },
          { role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'current answer' },
        ],
        success: true,
      },
      { runId: 'run-1', sessionId: 'session-1' },
    );

    const request = nf.calls.llmCall[0]?.request as ReplayRequest;
    assert.deepEqual(request.content.messages, [{ role: 'user', content: 'current question' }]);
    assert.equal((nf.calls.llmCallEnd[0]?.response as ReplayResponse).choices[0].message.content, 'current answer');
  });

  it('does not duplicate trajectory replay across llm_output, message-write, and late hooks', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);

    backend.onLlmInput(llmInput(), { runId: 'run-1', sessionId: 'session-1' });
    backend.onLlmOutput(llmOutput(), { runId: 'run-1', sessionId: 'session-1' });
    backend.onModelCallEnded(modelEnded('call-1', 42), { runId: 'run-1', sessionId: 'session-1' });
    backend.onBeforeMessageWrite(
      { message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'Final answer.' } },
      { sessionKey: 'session-1' },
    );
    backend.onAgentEnd(
      {
        runId: 'run-1',
        messages: [
          { role: 'user', content: 'hello' },
          { role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'hi' },
          { role: 'tool', content: 'tool result' },
          { role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'Final answer.' },
        ],
        success: true,
      },
      { runId: 'run-1', sessionId: 'session-1' },
    );
    backend.onLlmInput({ ...llmInput(), prompt: 'late duplicate' }, { runId: 'run-1', sessionId: 'session-1' });
    backend.onLlmOutput(
      { ...llmOutput(), assistantTexts: ['late duplicate'] },
      { runId: 'run-1', sessionId: 'session-1' },
    );

    assert.equal(nf.calls.llmCall.length, 1);
    assert.equal(nf.calls.llmCallEnd.length, 1);
    assert.equal((nf.calls.llmCallEnd[0]?.response as ReplayResponse).choices[0].message.content, 'hi');
  });

  it('keeps provisional replies separate across overlapping finalizers', () => {
    const backend = createBackend(createNemoRelayRuntime());
    const ctx = { sessionId: 'session-1' };
    backend.onBeforeAgentFinalize({ ...ctx, runId: 'b', lastAssistantMessage: 'reply', stopHookActive: false }, ctx);
    for (const runId of ['a', 'b']) backend.onAgentEnd({ runId, messages: [], success: true }, ctx);
    assert.equal(backend.state().sessions.get(ctx.sessionId)?.replay.replies.current?.content, 'reply');
    backend.onAgentEnd({ runId: 'c', messages: [
      { role: 'assistant', content: ' padded ' }, { role: 'assistant', content: '\n' },
    ], success: true }, ctx);
    assert.equal(backend.state().sessions.get(ctx.sessionId)?.replay.replies.current?.content, ' padded ');
  });

  it('does not let late output compete with a live turn for a write', () => {
    const backend = createBackend(createNemoRelayRuntime());
    const ctx = { sessionId: 'session-1' };
    backend.onLlmInput(llmInput(), ctx);
    backend.onAgentEnd({ runId: 'run-1', messages: [], success: true }, ctx);
    backend.onLlmOutput(llmOutput(), ctx);
    backend.onLlmInput({ ...llmInput(), runId: 'live' }, ctx);
    backend.onBeforeMessageWrite({
      message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'live' },
    }, { sessionKey: ctx.sessionId });
    assert.equal(backend.state().sessions.get(ctx.sessionId)?.replay.turns.get('live')?.pending.length, 1);
  });

  it('keeps anonymous writes available to the next run after late hooks', () => {
    for (const late of ['output', 'end']) {
      const nf = createNemoRelayRuntime();
      const backend = createBackend(nf);
      const ctx = { sessionId: 'session-1' };
      const end = { runId: 'run-1', success: true, messages: [{ role: 'assistant', content: 'old' }] };
      backend.onLlmInput(llmInput(), ctx);
      backend.onAgentEnd(end, ctx);
      backend.onBeforeMessageWrite({
        message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'next answer' },
      }, { sessionKey: ctx.sessionId });
      if (late === 'output') backend.onLlmOutput(llmOutput(), ctx);
      else backend.onAgentEnd(end, ctx);
      backend.onModelCallEnded({ ...modelEnded('next', 1), runId: 'next' }, ctx);
      backend.onAgentEnd({ runId: 'next', success: true, messages: [] }, ctx);
      assert.match(JSON.stringify(nf.calls.llmCallEnd.at(-1)?.response), /next answer/);
    }
  });

  it('keeps a late answer and the error status after an empty finalization', () => {
    const backend = createBackend(createNemoRelayRuntime());
    const ctx = { sessionId: 'session-1', runId: 'run-1' };
    backend.onAgentEnd({ messages: [], success: false, error: 'failed' }, ctx);
    for (const lastAssistantMessage of ['  ', 'answer', 'duplicate']) {
      backend.onBeforeAgentFinalize({ ...ctx, lastAssistantMessage, stopHookActive: false }, ctx);
    }
    const output = backend.state().sessions.get(ctx.sessionId)?.replay.replies.current;
    assert.equal(output?.content, 'answer');
    assert.equal(output?.hasError, true);
  });

  for (const order of [['first', 'second'], ['second', 'first'], ['second']]) {
    it(`binds deferred writes at agent_end with timings ${order.join(', ')}`, () => {
      const nf = createNemoRelayRuntime();
      const backend = createBackend(nf);
      const sessionKey = 'agent:child:subagent:queued';
      const ctx = { sessionKey, sessionId: 'session-1' };
      backend.onSessionStart({ sessionId: 'parent' }, { sessionId: 'parent' });
      backend.onAfterToolCall({ toolName: 'read', params: {} }, ctx);
      backend.onBeforeMessageWrite({
        message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'first reply' },
      }, { sessionKey });
      backend.onAgentEnd({ runId: 'run-1', messages: [], success: true }, ctx);
      for (const id of order) {
        backend.onModelCallEnded({ ...modelEnded(id, 1), runId: id === 'first' ? 'run-1' : 'run-2' }, ctx);
      }
      backend.onSubagentSpawned({
        childSessionKey: sessionKey, agentId: 'child', mode: 'run', threadRequested: false, runId: 'run-2',
      }, { requesterSessionKey: 'parent', childSessionKey: sessionKey, runId: 'run-2' });
      backend.onAgentEnd({ runId: 'run-2', messages: [], success: true }, ctx);
      assert.deepEqual(nf.calls.llmCallEnd.map(c => (c.metadata as { callId: string }).callId),
        order.includes('first') ? ['first'] : []);
      if (order.includes('first')) assert.match(JSON.stringify(nf.calls.llmCallEnd[0]?.response), /first reply/);
    });
  }

  // Reference model: a run with one provider attempt, two copies of its
  // response and one end can deliver at most once. A late copy can recover
  // a failed send. Neither opening the root nor ending empty runs emits it.
  it('delivers one answer across hook permutations, root delays and native retries', async () => {
    function* orders(events: string): Generator<string> {
      if (!events) yield '';
      for (const event of events) {
        for (const rest of orders(events.replace(event, ''))) yield event + rest;
      }
    }
    for (const order of orders('twdeo')) {
      for (const failOnce of [false, true]) {
        const nf = createNemoRelayRuntime();
        const backend = createBackend(nf);
        const sessionKey = 'agent:child:subagent:model';
        const ctx = { sessionKey, sessionId: 'session-1', runId: 'run-1' };
        const scenario = order + (failOnce ? ' with retry' : '');
        backend.onSessionStart({ sessionId: 'parent' }, { sessionId: 'parent' });
        backend.onLlmInput(llmInput(), ctx);
        const send = nf.llmCall;
        if (failOnce) nf.llmCall = () => {
          nf.llmCall = send;
          throw new Error('first attempt failed');
        };
        for (const step of order) {
          switch (step) {
            case 't': backend.onModelCallEnded(modelEnded('only', 1), ctx); break;
            case 'w': backend.onBeforeMessageWrite({
              message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'hi' },
            }, { sessionKey }); break;
            case 'd': backend.onLlmOutput(llmOutput(), ctx); break;
            case 'e': backend.onAgentEnd({ messages: [], success: true }, ctx); break;
            case 'o': backend.onSubagentSpawned({
              childSessionKey: sessionKey, agentId: 'child', mode: 'run', threadRequested: false, runId: ctx.runId,
            }, { requesterSessionKey: 'parent', childSessionKey: sessionKey, runId: ctx.runId }); break;
          }
          assert.ok(nf.calls.llmCallEnd.length <= 1, scenario);
        }
        if (!failOnce) assert.equal(nf.calls.llmCallEnd.length, 1, scenario);
        backend.onLlmOutput(llmOutput(), ctx);
        backend.onLlmOutput(llmOutput(), ctx);
        await backend.stop('test');
        assert.equal(nf.calls.llmCallEnd.length, 1, scenario);
        assert.match(JSON.stringify(nf.calls.llmCallEnd[0]?.response), /"hi"/, scenario);
      }
    }
  });

  it('preserves the last completed answer across all orders of unrelated empty ends', async () => {
    for (const order of ['abx', 'axb', 'bax', 'bxa', 'xab', 'xba']) {
      const nf = createNemoRelayRuntime();
      const backend = createBackend(nf);
      const ctx = { sessionId: 'session-1' };
      let expected = '';
      for (const runId of order) {
        const empty = runId === 'x';
        if (!empty) expected = runId;
        backend.onAgentEnd({ runId, success: true, messages: empty ? [] : [{ role: 'assistant', content: runId }] }, ctx);
      }
      await backend.stop('test');
      assert.equal((nf.calls.popScope[0]?.output as { content: string }).content, expected, order);
    }
  });

  it('retains successful receipts independently of empty endings', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf, { maxRecordsPerKey: 2 });
    const ctx = { sessionId: 'session-1' };
    backend.onLlmInput(llmInput(), ctx);
    backend.onLlmOutput(llmOutput(), ctx);
    for (const runId of ['run-1', 'b', 'c', 'd']) backend.onAgentEnd({ runId, success: true, messages: [] }, ctx);
    backend.onLlmInput(llmInput(), ctx);
    backend.onLlmOutput(llmOutput(), ctx);
    await backend.stop('test');
    assert.equal(nf.calls.llmCallEnd.length, 1);
  });

  it('accepts a late answer after a tool attempt and a gap in the write sequence', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const ctx = { sessionId: 'session-1' };
    backend.onLlmInput(llmInput(), ctx);
    backend.onModelCallEnded(modelEnded('tool', 1), ctx);
    backend.onLlmOutput({ ...llmOutput(), assistantTexts: [], assistantToolCalls: [{ id: 'abc', name: 'read' }] }, ctx);
    backend.onLlmInput({ ...llmInput(), runId: 'b' }, ctx);
    const write = () => backend.onBeforeMessageWrite({
      message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'answer' },
    }, { sessionKey: ctx.sessionId });
    write();
    backend.onAgentEnd({ runId: 'b', success: true, messages: [] }, ctx);
    write();
    backend.onAgentEnd({ runId: 'run-1', success: true, messages: [] }, ctx);
    backend.onLlmOutput(llmOutput(), ctx);
    await backend.stop('test');
    assert.match(JSON.stringify(nf.calls.llmCallEnd), /"hi"/);
  });

  it('keeps a timed child write after the shared timing index expires', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const sessionKey = 'agent:child:subagent:timed';
    const ctx = { sessionKey, sessionId: 'session-1' };
    backend.onSessionStart({ sessionId: 'parent' }, { sessionId: 'parent' });
    backend.onLlmInput(llmInput(), ctx);
    backend.onModelCallEnded(modelEnded('owned', 1), ctx);
    backend.onBeforeMessageWrite({
      message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'timed' },
    }, { sessionKey });
    backend.onAgentEnd({ runId: 'run-1', success: true, messages: [] }, ctx);
    for (const records of backend.state().modelTimingsByLlmKey.values()) {
      for (const record of records) record.observedAtMs = 0;
    }
    backend.onLlmInput({ ...llmInput(), sessionId: 'parent', runId: 'other' }, { sessionId: 'parent' });
    assert.equal(backend.state().modelTimingsByLlmKey.size, 0);
    backend.onSubagentSpawned({
      childSessionKey: sessionKey, agentId: 'child', mode: 'run', threadRequested: false, runId: 'run-1',
    }, { requesterSessionKey: 'parent', childSessionKey: sessionKey, runId: 'run-1' });
    assert.deepEqual(nf.calls.llmCallEnd.map(c => (c.metadata as { callId: string }).callId), ['owned']);
  });

  it('does not let a timing displace a buffered write alongside a finalizing anonymous turn', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf, { maxRecordsPerKey: 2 });
    const sessionKey = 'agent:child:subagent:anonymous';
    const ctx = { sessionId: 'session-1', sessionKey };
    backend.onAfterToolCall({ toolName: 'read', params: {} }, ctx);
    const write = (content: string) => backend.onBeforeMessageWrite({
      message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content },
    }, { sessionKey });
    write('anonymous');
    backend.onAgentEnd({ success: true, messages: [] }, ctx);
    backend.onLlmInput(llmInput(), ctx);
    backend.onModelCallEnded(modelEnded('first', 1), ctx);
    write('protected');
    backend.onModelCallEnded({ ...modelEnded('other', 1), runId: 'other' }, ctx);
    assert.match(JSON.stringify(backend.state().sessions.get(ctx.sessionId)?.replay.turns.get('run-1')?.pending ?? []), /protected/);
  });

  for (const copy of [false, true]) {
    for (const timing of ['absent', 'before', 'after']) {
      it(`delivers one final answer with transcript copy=${copy} and timing=${timing}`, () => {
        const nf = createNemoRelayRuntime();
        const backend = createBackend(nf);
        const ctx = { sessionId: 'session-1' };
        const message = { role: 'assistant', provider: 'openai', model: 'gpt-4' };
        backend.onLlmInput(llmInput(), ctx);
        backend.onModelCallEnded(modelEnded('tool', 1), ctx);
        backend.onBeforeMessageWrite({ message: { ...message, toolCalls: [{ id: 'abc', name: 'read' }] } },
          { sessionKey: ctx.sessionId });
        backend.onLlmOutput(llmOutput(), ctx);
        if (timing === 'before') backend.onModelCallEnded(modelEnded('answer', 1), ctx);
        if (copy) backend.onBeforeMessageWrite({ message: { ...message, content: 'hi' } }, { sessionKey: ctx.sessionId });
        if (timing === 'after') backend.onModelCallEnded(modelEnded('answer', 1), ctx);
        backend.onAgentEnd({ runId: 'run-1', messages: [], success: true }, ctx);
        assert.deepEqual(nf.calls.llmCallEnd.map(c => (c.metadata as { callId?: string }).callId),
          ['tool', timing === 'absent' ? undefined : 'answer']);
        assert.match(JSON.stringify(nf.calls.llmCallEnd[1]?.response), /"hi"/);
      });
    }
  }

  it('owns the deferred answer while another queued output opens a turn', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf, { maxRecordsPerKey: 4 });
    const sessionKey = 'agent:child:subagent:answer';
    const ctx = { sessionKey, sessionId: 'session-1' };
    backend.onSessionStart({ sessionId: 'parent' }, { sessionId: 'parent' });
    backend.onLlmInput({ ...llmInput(), runId: 'b' }, ctx);
    backend.onLlmInput(llmInput(), ctx);
    backend.onModelCallEnded(modelEnded('tool', 1), ctx);
    backend.onBeforeMessageWrite({
      message: { role: 'assistant', provider: 'openai', model: 'gpt-4', toolCalls: [{ id: 'abc', name: 'read' }] },
    }, { sessionKey });
    backend.onLlmOutput({ ...llmOutput(), assistantTexts: ['saved answer'] }, ctx);
    backend.onLlmOutput({ ...llmOutput(), runId: 'b' }, ctx);
    backend.onAgentEnd({ runId: 'run-1', messages: [], success: true }, ctx);
    // The queue has room for the three callbacks and the end mark.
    // Force pressure on the independent turn cache before delivery.
    for (const runId of ['c', 'd', 'e']) backend.onLlmInput({ ...llmInput(), runId }, ctx);
    backend.onSubagentSpawned({
      childSessionKey: sessionKey, agentId: 'child', mode: 'run', threadRequested: false, runId: 'run-1',
    }, { requesterSessionKey: 'parent', childSessionKey: sessionKey, runId: 'run-1' });
    assert.match(JSON.stringify(nf.calls.llmCallEnd), /saved answer/);
  });

  it('keeps the receipt of a replacement turn when its deferred finalizer is stale', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf, { maxRecordsPerKey: 4 });
    const sessionKey = 'agent:child:subagent:replacement';
    const ctx = { sessionKey, sessionId: 'session-1' };
    backend.onSessionStart({ sessionId: 'parent' }, { sessionId: 'parent' });
    backend.onLlmInput(llmInput(), ctx);
    backend.onAgentEnd({ runId: 'run-1', messages: [], success: true }, ctx);
    for (const runId of ['second', 'third', 'fourth', 'fifth', 'run-1']) backend.onLlmInput({ ...llmInput(), runId }, ctx);
    backend.onLlmOutput(llmOutput(), ctx);
    backend.onSubagentSpawned({
      childSessionKey: sessionKey, agentId: 'child', mode: 'run', threadRequested: false, runId: 'run-1',
    }, { requesterSessionKey: 'parent', childSessionKey: sessionKey, runId: 'run-1' });
    assert.equal(nf.calls.llmCallEnd.length, 1);
    backend.onLlmOutput(llmOutput(), ctx);
    await backend.onSessionEnd({ ...ctx, messageCount: 2 }, ctx);
    assert.equal(nf.calls.llmCallEnd.length, 1);
  });

  for (const pressure of ['turns', 'receipts']) {
    it(`preserves a queued timed answer under pressure on ${pressure}`, async () => {
      const nf = createNemoRelayRuntime();
      const backend = createBackend(nf, { maxRecordsPerKey: 2 });
      const sessionKey = 'agent:child:subagent:queued';
      const ctx = { sessionKey, sessionId: 'session-1' };
      backend.onSessionStart({ sessionId: 'parent' }, { sessionId: 'parent' });
      backend.onLlmInput(llmInput(), ctx);
      backend.onModelCallEnded(modelEnded('answer', 1), ctx);
      backend.onBeforeMessageWrite({
        message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'queued reply' },
      }, { sessionKey });
      backend.onAgentEnd({ runId: 'run-1', success: true, messages: [] }, ctx);
      for (const runId of ['b', 'c']) {
        if (pressure === 'turns') backend.onLlmInput({ ...llmInput(), runId }, ctx);
        else backend.onAgentEnd({ runId, success: true, messages: [] }, ctx);
      }
      backend.onSubagentSpawned({
        childSessionKey: sessionKey, agentId: 'child', mode: 'run', threadRequested: false, runId: 'run-1',
      }, { requesterSessionKey: 'parent', childSessionKey: sessionKey, runId: 'run-1' });
      assert.match(JSON.stringify(nf.calls.llmCallEnd), /queued reply/);
      backend.onLlmOutput(llmOutput(), ctx);
      await backend.stop('test');
      assert.equal(nf.calls.llmCallEnd.length, 1);
    });
  }

  it('keeps an ended run with unused timing in write competition', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const ctx = { sessionId: 'session-1' };
    backend.onModelCallEnded(modelEnded('first', 1), ctx);
    backend.onAgentEnd({ runId: 'run-1', success: true, messages: [] }, ctx);
    backend.onModelCallEnded({ ...modelEnded('second', 1), runId: 'second' }, ctx);
    backend.onBeforeMessageWrite({
      message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'late' },
    }, { sessionKey: ctx.sessionId });
    backend.onAgentEnd({ runId: 'second', success: true, messages: [] }, ctx);
    assert.equal(nf.calls.llmCallEnd.length, 0);
  });

  for (const timingCount of [0, 1, 3]) {
    it(`retains final transcript text with an empty summary and ${timingCount} timings`, () => {
      const nf = createNemoRelayRuntime();
      const backend = createBackend(nf);
      const ctx = { sessionId: 'session-1' };
      backend.onLlmInput(llmInput(), ctx);
      for (let i = 0; i < timingCount; i++) backend.onModelCallEnded(modelEnded(String(i), 1), ctx);
      const message = { role: 'assistant', provider: 'openai', model: 'gpt-4' };
      backend.onBeforeMessageWrite({ message: { ...message, toolCalls: [{ id: 'abc', name: 'read' }] } },
        { sessionKey: ctx.sessionId });
      backend.onBeforeMessageWrite({ message: { ...message, content: 'final reply' } }, { sessionKey: ctx.sessionId });
      backend.onLlmOutput({ ...llmOutput(), assistantTexts: [] }, ctx);
      backend.onAgentEnd({ runId: 'run-1', success: true, messages: [] }, ctx);
      assert.equal(nf.calls.llmCallEnd.filter(call => JSON.stringify(call.response).includes('final reply')).length, 1);
    });
  }

  it('keeps a finalizing child in the candidate set for unqualified writes', () => {
    const backend = createBackend(createNemoRelayRuntime());
    const sessionKey = 'agent:child:subagent:overlap';
    const ctx = { sessionKey, sessionId: 'session-1' };
    for (const runId of ['first', 'second']) {
      backend.onModelCallEnded({ ...modelEnded(runId, 1), runId }, ctx);
    }
    backend.onAgentEnd({ runId: 'first', success: true, messages: [] }, ctx);
    backend.onBeforeMessageWrite({
      message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'ambiguous' },
    }, { sessionKey });
    const replay = backend.state().sessions.get(ctx.sessionId)!.replay;
    assert.equal(replay.phase('first'), 'finalizing');
    assert.equal(replay.turns.get('second')?.pending.length, 0);
  });

  for (const success of [true, false]) {
    it(`preserves an overlapping provisional reply after an empty end with success=${success}`, async () => {
      const nf = createNemoRelayRuntime();
      const backend = createBackend(nf);
      const ctx = { sessionId: 'session-1' };
      backend.onBeforeAgentFinalize({ ...ctx, runId: 'b', lastAssistantMessage: 'reply', stopHookActive: false }, ctx);
      backend.onAgentEnd({ runId: 'a', messages: [], success, ...(!success && { error: 'failed' }) }, ctx);
      await backend.onSessionEnd({ ...ctx, messageCount: 0 }, ctx);
      assert.deepEqual(nf.calls.popScope.at(-1)?.output, {
        content: 'reply', runId: 'b', source: 'openclaw.before_agent_finalize',
      });
    });
  }

  it('accepts only the first late reply for the latest unanswered run', () => {
    const backend = createBackend(createNemoRelayRuntime());
    const ctx = { sessionId: 'session-1' };
    for (const runId of ['previous', 'latest']) backend.onAgentEnd({ runId, success: true, messages: [] }, ctx);
    for (const [runId, text] of [['previous', 'stale'], ['latest', 'first'], ['latest', 'duplicate']] as const) {
      backend.onBeforeAgentFinalize({ ...ctx, runId, lastAssistantMessage: text, stopHookActive: false }, ctx);
    }
    assert.equal(backend.state().sessions.get(ctx.sessionId)?.replay.replies.current?.content, 'first');
  });

  it('uses lastAssistant tool calls when reconciling a direct response with later writes', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const ctx = { sessionId: 'session-1' };
    backend.onLlmInput(llmInput(), ctx);
    backend.onModelCallEnded(modelEnded('tool', 1), ctx);
    const tool = { role: 'assistant', toolCalls: [{ id: 'abc', name: 'read' }] };
    backend.onLlmOutput({ ...llmOutput(), assistantTexts: [], lastAssistant: tool }, ctx);
    backend.onModelCallEnded(modelEnded('answer', 1), ctx);
    for (const message of [tool, { role: 'assistant', content: 'final reply' }]) {
      backend.onBeforeMessageWrite({ message: { provider: 'openai', model: 'gpt-4', ...message } },
        { sessionKey: ctx.sessionId });
    }
    backend.onAgentEnd({ runId: 'run-1', messages: [], success: true }, ctx);
    assert.equal(nf.calls.llmCallEnd.length, 2);
    assert.match(JSON.stringify(nf.calls.llmCallEnd[1]?.response), /final reply/);
  });

  it('allows a recovery copy when only the earlier tool span succeeded', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const ctx = { sessionId: 'session-1' };
    backend.onLlmInput(llmInput(), ctx);
    backend.onModelCallEnded(modelEnded('tool', 1), ctx);
    backend.onBeforeMessageWrite({
      message: { role: 'assistant', provider: 'openai', model: 'gpt-4', toolCalls: [{ id: 'abc', name: 'read' }] },
    }, { sessionKey: ctx.sessionId });
    backend.onLlmOutput(llmOutput(), ctx);
    backend.onModelCallEnded(modelEnded('answer', 1), ctx);
    const original = nf.llmCall;
    nf.llmCall = () => { throw new Error('transient failure'); };
    backend.onAgentEnd({ runId: 'run-1', messages: [], success: true }, ctx);
    nf.llmCall = original;
    backend.onLlmOutput(llmOutput(), ctx);
    await backend.onSessionEnd({ ...ctx, messageCount: 2 }, ctx);
    assert.deepEqual(nf.calls.llmCallEnd.map(c => (c.metadata as { callId: string }).callId), ['tool', 'answer']);
  });

  for (const lateTiming of [false, true]) {
    it(`retains a direct answer after a tool write with late timing=${lateTiming}`, () => {
      const nf = createNemoRelayRuntime();
      const backend = createBackend(nf);
      const ctx = { sessionId: 'session-1' };
      backend.onLlmInput(llmInput(), ctx);
      backend.onModelCallEnded(modelEnded('tool', 1), ctx);
      backend.onBeforeMessageWrite({
        message: { role: 'assistant', provider: 'openai', model: 'gpt-4', toolCalls: [{ id: 'abc', name: 'read' }] },
      }, { sessionKey: ctx.sessionId });
      backend.onBeforeMessageWrite({
        message: { role: 'toolResult', toolCallId: 'abc', content: 'tool result' },
      }, { sessionKey: ctx.sessionId });
      const original = nf.llmCall;
      if (!lateTiming) {
        backend.onModelCallEnded(modelEnded('answer', 1), ctx);
        nf.llmCall = () => { throw new Error('transient failure'); };
      }
      backend.onLlmOutput({ ...llmOutput(), assistantTexts: ['final reply'] }, ctx);
      nf.llmCall = original;
      if (lateTiming) backend.onModelCallEnded(modelEnded('answer', 1), ctx);
      backend.onAgentEnd({ runId: 'run-1', messages: [], success: true }, ctx);
      assert.deepEqual(nf.calls.llmCallEnd.map(c => (c.metadata as { callId: string }).callId), ['tool', 'answer']);
      assert.match(JSON.stringify(nf.calls.llmCallEnd[1]?.response), /final reply/);
      assert.match(JSON.stringify(nf.calls.llmCall[1]?.request), /"tool_call_id":"abc"/);
    });
  }

  it('keeps the tool attempt when the summary precedes both writes', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const ctx = { sessionId: 'session-1' };
    backend.onLlmInput(llmInput(), ctx);
    for (const id of ['tool', 'answer']) backend.onModelCallEnded(modelEnded(id, 1), ctx);
    backend.onLlmOutput(llmOutput(), ctx);
    for (const fields of [{ toolCalls: [{ id: 'abc', name: 'read' }] }, { content: 'hi' }]) {
      backend.onBeforeMessageWrite({
        message: { role: 'assistant', provider: 'openai', model: 'gpt-4', ...fields },
      }, { sessionKey: ctx.sessionId });
    }
    backend.onAgentEnd({ runId: 'run-1', messages: [], success: true }, ctx);
    assert.equal(nf.calls.llmCallEnd.length, 2);
    assert.equal((nf.calls.llmCallEnd[1]?.metadata as { callId: string }).callId, 'tool');
    assert.match(JSON.stringify(nf.calls.llmCallEnd[1]?.response), /read/);
  });

  it('acknowledges late writes without suppressing another timed attempt', () => {
    for (const sequence of ['copy', 'new', 'both']) {
      const another = sequence !== 'copy';
      const nf = createNemoRelayRuntime();
      const backend = createBackend(nf);
      const ctx = { sessionId: 'session-1' };
      backend.onLlmInput(llmInput(), ctx);
      backend.onModelCallEnded(modelEnded('first', 1), ctx);
      backend.onLlmOutput(llmOutput(), ctx);
      if (sequence === 'both') {
        backend.onBeforeMessageWrite({
          message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'hi' },
        }, { sessionKey: ctx.sessionId });
      }
      if (another) backend.onModelCallEnded(modelEnded('second', 1), ctx);
      backend.onBeforeMessageWrite({
        message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content: another ? 'next' : 'hi' },
      }, { sessionKey: ctx.sessionId });
      backend.onAgentEnd({ runId: 'run-1', messages: [], success: true }, ctx);
      backend.onLlmInput(llmInput(), ctx);
      backend.onLlmOutput(llmOutput(), ctx);
      assert.deepEqual(nf.calls.llmCallEnd.map(c => (c.metadata as { callId: string }).callId),
        another ? ['first', 'second'] : ['first']);
      if (another) assert.match(JSON.stringify(nf.calls.llmCallEnd[1]?.response), /next/);
    }
  });

  it('keeps oversized tool attempts without attaching their timing to the answer', () => {
    for (const direct of [false, true]) {
      const nf = createNemoRelayRuntime();
      const backend = createBackend(nf, {}, { stripToolArgs: false });
      const ctx = { sessionId: 'session-1' };
      const toolCalls = [{ id: 'abc', name: 'read', arguments: { path: 'secret'.repeat(12000) } }];
      backend.onLlmInput(llmInput(), ctx);
      backend.onModelCallEnded(modelEnded('tool', 1), ctx);
      if (direct) backend.onLlmOutput({ ...llmOutput(), assistantTexts: [], assistantToolCalls: toolCalls }, ctx);
      for (const fields of [{ toolCalls }, { content: 'reply' }]) {
        if (fields.content) backend.onModelCallEnded(modelEnded('answer', 1), ctx);
        backend.onBeforeMessageWrite({
          message: { role: 'assistant', provider: 'openai', model: 'gpt-4', ...fields },
        }, { sessionKey: ctx.sessionId });
      }
      backend.onAgentEnd({ runId: 'run-1', messages: [], success: true }, ctx);
      assert.deepEqual(nf.calls.llmCallEnd.map(c => (c.metadata as { callId: string }).callId), ['tool', 'answer']);
      assert.match(JSON.stringify(nf.calls.llmCallEnd[1]?.response), /reply/);
      assert.match(JSON.stringify(nf.calls.llmCallEnd[0]?.response), /"finish_reason":"tool_calls"/);
      assert.doesNotMatch(JSON.stringify(nf.calls.llmCallEnd), /secret/);
    }
  });

  it('keeps a capacity-evicted run in competition after its timed write is removed', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf, { maxRecordsPerKey: 1 });
    const ctx = { sessionId: 'session-1' };
    const write = (content: string) => backend.onBeforeMessageWrite({
      message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content },
    }, { sessionKey: ctx.sessionId });
    backend.onLlmInput(llmInput(), ctx);
    backend.onModelCallEnded(modelEnded('old', 1), ctx);
    write('original');
    backend.onLlmInput({ ...llmInput(), runId: 'next' }, ctx);
    write('late');
    backend.onModelCallEnded({ ...modelEnded('new', 1), runId: 'next' }, ctx);
    backend.onAgentEnd({ runId: 'next', messages: [], success: true }, ctx);
    assert.equal(nf.calls.llmCallEnd.length, 0);
  });

  it('never shifts retained completions across a missing first timing on overflow', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf, { maxRecordsPerKey: 2 });
    const ctx = { sessionId: 'session-1' };
    backend.onLlmInput(llmInput(), ctx);
    for (const content of ['untimed', 'first', 'second']) {
      if (content !== 'untimed') backend.onModelCallEnded(modelEnded(content, 1), ctx);
      backend.onBeforeMessageWrite({
        message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content },
      }, { sessionKey: ctx.sessionId });
    }
    backend.onAgentEnd({ runId: 'run-1', messages: [], success: true }, ctx);
    await backend.stop('test');
    assert.equal(nf.calls.llmCallEnd.length, 0);
    const diagnostic = nf.calls.event.find(e => e.name === 'openclaw.model_call_timing_unmatched');
    assert.deepEqual(diagnostic?.data, { count: 2, sampleCallIds: ['first', 'second'] });
  });

  it('preserves an independent model’s queued reply when another sequence overflows', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf, { maxRecordsPerKey: 2 });
    const ctx = { sessionId: 'session-1' };
    backend.onLlmInput(llmInput(), ctx);
    for (const model of ['gpt-4', 'other', 'gpt-4']) {
      if (model === 'other') backend.onModelCallEnded({ ...modelEnded('independent', 1), model }, ctx);
      backend.onBeforeMessageWrite({
        message: { role: 'assistant', provider: 'openai', model, content: model },
      }, { sessionKey: ctx.sessionId });
    }
    backend.onAgentEnd({ runId: 'run-1', messages: [], success: true }, ctx);
    assert.deepEqual(nf.calls.llmCallEnd.map(call => (call.metadata as { callId: string }).callId), ['independent']);
  });

  it('keeps an uncertain overflow timing available for unpaired diagnostics', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf, { maxRecordsPerKey: 1 });
    const ctx = { sessionId: 'session-1' };
    backend.onLlmInput(llmInput(), ctx);
    for (const content of ['old', 'new']) {
      if (content === 'new') backend.onModelCallEnded(modelEnded('only', 1), ctx);
      backend.onBeforeMessageWrite({
        message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content },
      }, { sessionKey: ctx.sessionId });
    }
    backend.onAgentEnd({ runId: 'run-1', messages: [], success: true }, ctx);
    await backend.stop('test');
    assert.equal(nf.calls.llmCallEnd.length, 0);
    assert.ok(nf.calls.event.some(event => event.name === 'openclaw.model_call_timing_unpaired'));
  });

  it('rotates anonymous user history without losing the next run’s write', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf, { maxRecordsPerKey: 1 });
    const ctx = { sessionId: 'session-1' };
    backend.onSessionStart(ctx, ctx);
    for (const content of ['one', 'two']) {
      backend.onBeforeMessageWrite({ message: { role: 'user', content } }, { sessionKey: ctx.sessionId });
    }
    const state = backend.state();
    assert.equal(state.counters.capacityDrops, 0);
    assert.equal(state.counters.skippedEvents, 0);
    state.sessions.get(ctx.sessionId)!.replay.turns.get(null)!.observedAtMs = 0;
    backend.onLlmInput(llmInput(), ctx);
    backend.onModelCallEnded(modelEnded('first', 1), ctx);
    backend.onBeforeMessageWrite({
      message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'reply' },
    }, { sessionKey: ctx.sessionId });
    backend.onAgentEnd({ runId: 'run-1', messages: [], success: true }, ctx);
    assert.equal(nf.calls.llmCallEnd.length, 1);
  });

  it('does not give an expired run’s untimed reply to a surviving run', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const ctx = { sessionId: 'session-1' };
    for (const runId of ['expired', 'run-1']) backend.onLlmInput({ ...llmInput(), runId }, ctx);
    backend.state().sessions.get(ctx.sessionId)!.replay.turns.get('expired')!.observedAtMs = 0;
    backend.onBeforeMessageWrite({
      message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'old reply' },
    }, { sessionKey: ctx.sessionId });
    backend.onModelCallEnded(modelEnded('new', 1), ctx);
    backend.onAgentEnd({ runId: 'run-1', messages: [], success: true }, ctx);
    assert.equal(nf.calls.llmCallEnd.length, 0);
  });

  it('keeps a tool timing on its attempt with response capture disabled', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf, {}, { includeResponses: false });
    const ctx = { sessionId: 'session-1' };
    backend.onLlmInput(llmInput(), ctx);
    backend.onModelCallEnded(modelEnded('tool', 1), ctx);
    for (const fields of [{ toolCalls: [{ id: 'abc', name: 'read' }] }, { content: 'private answer' }]) {
      backend.onBeforeMessageWrite({
        message: { role: 'assistant', provider: 'openai', model: 'gpt-4', ...fields },
      }, { sessionKey: ctx.sessionId });
    }
    backend.onLlmOutput({ ...llmOutput(), assistantTexts: [] }, ctx);
    backend.onAgentEnd({ runId: 'run-1', success: true, messages: [] }, ctx);
    assert.equal(nf.calls.llmCallEnd.length, 2);
    assert.match(JSON.stringify(nf.calls.llmCallEnd[0]?.response), /"finish_reason":"tool_calls"/);
    assert.equal((nf.calls.llmCallEnd[0]?.metadata as { callId: string }).callId, 'tool');
    assert.doesNotMatch(JSON.stringify(nf.calls.llmCallEnd), /private answer/);
  });

  it('never substitutes a different provisional answer for a size rejection', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const ctx = { sessionId: 'session-1' };
    for (const [runId, lastAssistantMessage] of [['other', 'wrong'], ['current', 'x'.repeat(65537)]] as const) {
      backend.onBeforeAgentFinalize({ ...ctx, runId, lastAssistantMessage, stopHookActive: false }, ctx);
    }
    backend.onAgentEnd({ runId: 'empty', success: true, messages: [] }, ctx);
    backend.onAgentEnd({ runId: 'other', success: true, messages: [] }, ctx);
    await backend.onSessionEnd({ ...ctx, messageCount: 2 }, ctx);
    assert.doesNotMatch(JSON.stringify(nf.calls.popScope), /wrong/);
  });

  for (const eviction of ['expiry', 'capacity', 'overflow']) {
    it(`retires the old timing when a write is removed by ${eviction}`, () => {
      const nf = createNemoRelayRuntime();
      const backend = createBackend(nf, { maxRecordsPerKey: 1 });
      const ctx = { sessionId: 'session-1' };
      const write = (content: string) => backend.onBeforeMessageWrite({
        message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content },
      }, { sessionKey: ctx.sessionId });
      backend.onLlmInput(llmInput(), ctx);
      write('old');
      backend.onModelCallEnded(modelEnded('old', 1), ctx);
      if (eviction === 'expiry') backend.state().sessions.get(ctx.sessionId)!.replay.turns.get('run-1')!.observedAtMs = 0;
      if (eviction === 'capacity') {
        backend.onLlmInput({ ...llmInput(), runId: 'other' }, ctx);
        backend.onLlmInput(llmInput(), ctx);
      }
      if (eviction === 'expiry') backend.onLlmInput(llmInput(), ctx);
      write('new');
      backend.onAgentEnd({ runId: 'run-1', messages: [], success: true }, ctx);
      assert.equal(nf.calls.llmCallEnd.length, 0);
    });
  }

  for (const expired of [false, true]) {
    it(`rejects late writes after losing an unmatched timing with expiry=${expired}`, () => {
      const nf = createNemoRelayRuntime();
      const backend = createBackend(nf, { maxRecordsPerKey: 1 });
      const ctx = { sessionId: 'session-1' };
      backend.onModelCallEnded(modelEnded('old', 1), ctx);
      if (expired) {
        backend.state().sessions.get(ctx.sessionId)!.replay.turns.get('run-1')!.observedAtMs = 0;
        for (const records of backend.state().modelTimingsByLlmKey.values()) {
          for (const timing of records) timing.observedAtMs = 0;
        }
      }
      const runId = expired ? 'other-run' : 'run-1';
      backend.onModelCallEnded({ ...modelEnded('new', 1), runId }, ctx);
      for (const content of ['old reply', 'new reply']) {
        if (content === 'new reply') backend.state().sessions.get(ctx.sessionId)!.timingGaps?.clear();
        backend.onBeforeMessageWrite({
          message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content },
        }, { sessionKey: ctx.sessionId });
      }
      backend.onAgentEnd({ runId, messages: [], success: true }, ctx);
      assert.equal(nf.calls.llmCallEnd.length, 0);
      assert.equal(backend.state().counters.skippedEvents, 2);
    });
  }

  for (const overlap of [false, true]) {
    it(`keeps FIFO timing attribution safe after key eviction with overlap=${overlap}`, () => {
      const nf = createNemoRelayRuntime();
      const backend = createBackend(nf);
      const ctx = { sessionId: 'session-1' };
      const write = (content: string) => backend.onBeforeMessageWrite({
        message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content },
      }, { sessionKey: ctx.sessionId });
      backend.onModelCallEnded(modelEnded('old', 1), ctx);
      if (overlap) backend.state().sessions.get(ctx.sessionId)!.replay.turns.get('run-1')!.observedAtMs = 0;
      else write('old reply');
      for (let i = 0; i < 512; i++) {
        backend.onModelCallEnded({ ...modelEnded(String(i), 1), sessionId: 'other', runId: String(i) }, {});
      }
      const runId = overlap ? 'other-run' : 'run-1';
      backend.onModelCallEnded({ ...modelEnded('new', 1), runId }, ctx);
      write('new reply');
      backend.onAgentEnd({ runId, messages: [], success: true }, ctx);
      assert.equal(nf.calls.llmCallEnd.length, overlap ? 0 : 1);
      if (!overlap) {
        assert.match(JSON.stringify(nf.calls.llmCallEnd[0]?.response), /new reply/);
        assert.equal((nf.calls.llmCallEnd[0]?.metadata as { callId: string }).callId, 'new');
      }
    });
  }

  it('counts live timings from expired turns when attributing a runless write', () => {
    const backend = createBackend(createNemoRelayRuntime());
    const ctx = { sessionId: 'session-1' };
    for (const runId of ['first', 'second']) {
      backend.onLlmInput({ ...llmInput(), runId }, ctx);
      backend.onModelCallEnded({ ...modelEnded(runId, 1), runId }, ctx);
    }
    const turns = backend.state().sessions.get(ctx.sessionId)!.replay.turns;
    turns.get('first')!.observedAtMs = 0;
    backend.onBeforeMessageWrite({
      message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'ambiguous' },
    }, { sessionKey: ctx.sessionId });
    assert.equal(turns.has('first'), false);
    assert.equal(turns.get('second')!.pending.length, 0);
    assert.equal(backend.state().counters.skippedEvents, 1);
  });

  it('retains call attribution without buffering disabled summary text', () => {
    for (const fallback of [false, true]) {
      const nf = createNemoRelayRuntime();
      const backend = createBackend(nf, {}, { includeResponses: false });
      const ctx = { sessionId: 'session-1' };
      backend.onModelCallEnded(modelEnded('tool', 1), ctx);
      backend.onBeforeMessageWrite({
        message: { role: 'assistant', provider: 'openai', model: 'gpt-4', toolCalls: [{ id: 'abc', name: 'read' }] },
      }, { sessionKey: ctx.sessionId });
      backend.onModelCallEnded(modelEnded('answer', 1), ctx);
      backend.onLlmOutput({
        ...llmOutput(), assistantTexts: fallback ? [] : ['private reply'],
        ...(fallback ? { lastAssistant: { role: 'assistant', content: 'private reply' } } : {}),
      }, ctx);
      assert.doesNotMatch(JSON.stringify([...backend.state().llmOutputsPendingInput.values()].flat()
        .map(record => record.event)), /private reply/);
      backend.onLlmInput(llmInput(), ctx);
      backend.onBeforeMessageWrite({
        message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'private reply' },
      }, { sessionKey: ctx.sessionId });
      backend.onAgentEnd({ runId: 'run-1', messages: [], success: true }, ctx);
      assert.deepEqual(nf.calls.llmCallEnd.map(c => (c.metadata as { callId: string }).callId), ['tool', 'answer']);
      assert.match(JSON.stringify(nf.calls.llmCallEnd[0]?.response), /read/);
      assert.doesNotMatch(JSON.stringify(nf.calls.llmCallEnd), /private reply/);
    }
  });

  it('pairs a summary between tool and final writes with the final timing', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const ctx = { sessionId: 'session-1' };
    backend.onLlmInput(llmInput(), ctx);
    backend.onModelCallEnded(modelEnded('tool', 1), ctx);
    backend.onBeforeMessageWrite({
      message: { role: 'assistant', provider: 'openai', model: 'gpt-4', toolCalls: [{ id: 'abc', name: 'read' }] },
    }, { sessionKey: ctx.sessionId });
    backend.onModelCallEnded(modelEnded('answer', 1), ctx);
    backend.onLlmOutput({ ...llmOutput(), assistantTexts: ['reply'] }, ctx);
    backend.onBeforeMessageWrite({
      message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'reply' },
    }, { sessionKey: ctx.sessionId });
    backend.onAgentEnd({ runId: 'run-1', messages: [], success: true }, ctx);
    assert.deepEqual(nf.calls.llmCallEnd.map(c => (c.metadata as { callId: string }).callId), ['tool', 'answer']);
    assert.match(JSON.stringify(nf.calls.llmCallEnd[0]?.response), /read/);
    assert.match(JSON.stringify(nf.calls.llmCallEnd[1]?.response), /reply/);
  });

  it('retries only the missing write after a partial native replay failure', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const ctx = { sessionId: 'session-1' };
    const original = nf.llmCall;
    let attempts = 0;
    nf.llmCall = (...args) => {
      if (++attempts === 2) throw new Error('transient failure');
      return original(...args);
    };
    backend.onLlmInput(llmInput(), ctx);
    for (const content of ['first', 'second']) {
      backend.onModelCallEnded(modelEnded(content, 1), ctx);
      backend.onBeforeMessageWrite({
        message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content },
      }, { sessionKey: ctx.sessionId });
    }
    backend.onLlmOutput({ ...llmOutput(), assistantTexts: ['summary'], resolvedRef: 'ref', harnessId: 'h' }, ctx);
    assert.equal(nf.calls.llmCallEnd.length, 1);
    backend.onAgentEnd({ runId: 'run-1', messages: [], success: true }, ctx);
    assert.deepEqual(nf.calls.llmCallEnd.map(c => (c.metadata as { callId: string }).callId), ['first', 'second']);
    assert.match(JSON.stringify(nf.calls.llmCallEnd[1]?.response), /second/);
    assert.equal((nf.calls.llmCallEnd[0]?.metadata as { resolvedRef?: string }).resolvedRef, undefined);
    const final = nf.calls.llmCallEnd[1]?.metadata as { resolvedRef: string; harnessId: string };
    assert.equal(final.resolvedRef, 'ref');
    assert.equal(final.harnessId, 'h');
    assert.equal((nf.calls.llmCall[1]?.request as ReplayRequest).content.placeholderRequest, true);
  });

  it('ignores stale finalizers without suppressing the first late model output', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const ctx = { sessionId: 'session-1' };
    const finish = (runId: string) => backend.onAgentEnd({
      runId, messages: [{ role: 'assistant', content: runId }], success: true,
    }, ctx);
    backend.onLlmInput(llmInput(), ctx);
    finish('run-1');
    finish('latest');
    backend.onLlmOutput(llmOutput(), ctx);
    backend.onLlmOutput(llmOutput(), ctx);
    finish('run-1');
    backend.onBeforeAgentFinalize({
      ...ctx, runId: 'run-1', lastAssistantMessage: 'stale', stopHookActive: false,
    }, ctx);
    await backend.onSessionEnd({ ...ctx, messageCount: 2 }, ctx);
    assert.equal(nf.calls.llmCallEnd.length, 1);
    assert.equal(nf.calls.event.filter(e => e.name === 'openclaw.agent_end').length, 2);
    assert.equal((nf.calls.popScope[0]?.output as { content: string }).content, 'latest');
  });

  it('ignores an earlier duplicate agent end after a newer reply', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const ctx = { sessionId: 'session-1' };
    const finish = (runId: string) => backend.onAgentEnd({
      runId, messages: [{ role: 'assistant', content: runId }], success: true,
    }, ctx);
    for (const runId of ['first', 'latest']) {
      backend.onLlmInput({ ...llmInput(), runId }, ctx);
      backend.onLlmOutput({ ...llmOutput(), runId }, ctx);
      finish(runId);
    }
    finish('first');
    await backend.onSessionEnd({ ...ctx, messageCount: 2 }, ctx);
    assert.equal((nf.calls.popScope[0]?.output as { content: string }).content, 'latest');
    assert.equal(nf.calls.event.filter(e => e.name === 'openclaw.agent_end').length, 2);
  });

  it('bounds replayed run markers for long-lived sessions', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf, { maxRecordsPerKey: 2 });

    for (const runId of ['run-1', 'run-2', 'run-3']) {
      backend.onLlmInput({ ...llmInput(), runId }, { runId, sessionId: 'session-1' });
      backend.onLlmOutput({ ...llmOutput(), runId }, { runId, sessionId: 'session-1' });
      backend.onAgentEnd(
        {
          runId,
          messages: [
            { role: 'user', content: 'hello' },
            { role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'hi' },
          ],
          success: true,
        },
        { runId, sessionId: 'session-1' },
      );
    }

    const session = backend.state().sessions.get('session-1');
    assert.deepEqual([...(session?.replay.receipts.keys() ?? [])], ['run-2', 'run-3']);
  });

  it('bounds run bookkeeping for long-lived sessions without agent_end', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf, { maxRecordsPerKey: 2 });

    for (const runId of ['run-1', 'run-2', 'run-3']) {
      backend.onLlmInput(
        {
          ...llmInput(),
          runId,
          prompt: `prompt for ${runId}`,
        },
        { runId, sessionId: 'session-1' },
      );
      backend.onLlmOutput({ ...llmOutput(), runId }, { runId, sessionId: 'session-1' });
    }

    const session = backend.state().sessions.get('session-1');
    assert.deepEqual([...(session?.replay.turns.keys() ?? [])], ['run-2', 'run-3']);
    assert.equal(backend.state().counters.capacityDrops, 1);
  });

  it('emits unpaired mark for model_call_started without matching end on session drain', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);

    backend.onModelCallStarted(modelStarted('call-1'), { runId: 'run-1', sessionId: 'session-1' });

    await backend.onSessionEnd({ sessionId: 'session-1', messageCount: 1, reason: 'idle' }, { sessionId: 'session-1' });

    const unpaired = nf.calls.event.find((event) => event.name === 'openclaw.model_call_timing_unpaired');
    assert.ok(unpaired);
    assert.deepEqual(unpaired.data, {
      runId: 'run-1',
      callId: 'call-1',
      provider: 'openai',
      model: 'gpt-4',
    });
  });

  it('strips prompt fields when prompt capture is disabled', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(
      nf,
      {},
      {
        includePrompts: false,
      },
    );

    backend.onLlmInput(
      {
        runId: 'run-1',
        sessionId: 'session-1',
        provider: 'openai',
        model: 'gpt-4',
        systemPrompt: 'classified system',
        prompt: 'classified prompt',
        historyMessages: [{ role: 'user', content: 'classified history' }],
        imagesCount: 1,
      },
      { runId: 'run-1', sessionId: 'session-1' },
    );
    backend.onLlmOutput(llmOutput(), { runId: 'run-1', sessionId: 'session-1' });

    const request = nf.calls.llmCall[0]?.request as ReplayRequest;
    assert.equal('prompt' in request.content, false);
    assert.equal('systemPrompt' in request.content, false);
    assert.deepEqual(request.content.messages, []);
    assert.equal(request.content.imagesCount, 1);
  });

  it('projects sensitive fields before buffering inputs, writes, and grace timers', async () => {
    const backend = createBackend(createNemoRelayRuntime(), {}, { includePrompts: false, includeResponses: false });
    const ctx = { runId: 'run-1', sessionId: 'session-1' };
    const call = { type: 'toolCall', name: 'read', arguments: { path: 'secret' } };
    const message = { role: 'assistant', provider: 'openai', model: 'gpt-4',
      content: [call, { type: 'text', text: 'secret' }] };
    backend.onLlmInput({ ...llmInput(), prompt: 'secret', historyMessages: [message] }, ctx);
    backend.onBeforeMessageWrite({ message }, { sessionKey: ctx.sessionId });
    backend.onLlmOutput({ ...llmOutput(), runId: 'late', lastAssistant: message, assistantTexts: ['secret'] }, ctx);
    const state = backend.state();
    const turns = [...state.sessions.values()][0]!.replay.turns;
    const pending = [...state.llmOutputsPendingInput.values()][0]![0]!;
    assert.doesNotMatch(JSON.stringify([[...turns.values()], pending.event]), /secret/);
    await backend.stop('test');
  });

  it('isolates reused run IDs and refuses ambiguous run-only cleanup', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    for (const sessionId of ['first', 'second']) {
      const ctx = { sessionId, runId: 'first' };
      backend.onLlmInput({ ...llmInput(), ...ctx, prompt: sessionId }, ctx);
      backend.onLlmOutput({ ...llmOutput(), ...ctx }, ctx);
    }
    assert.equal(backend.state().sessions.size, 2);
    assert.deepEqual(nf.calls.llmCall.map(call => (call.metadata as { sessionId: string }).sessionId),
      ['first', 'second']);
    await backend.cleanupSession({ runId: 'first', reason: 'reset' });
    assert.equal(nf.calls.popScope.length, 0);
    await backend.onSessionEnd({ sessionId: 'first', messageCount: 1 }, { sessionId: 'first' });
    await backend.cleanupSession({ runId: 'first', reason: 'reset' });
    assert.equal(nf.calls.popScope.length, 1);
    await backend.onSessionEnd({ sessionId: 'second', messageCount: 1 }, { sessionId: 'second' });
    assert.equal(nf.calls.popScope.length, 2);
    assert.equal(backend.state().runOwners.size, 0);
  });

  it('skips queued direct replay after deferred writes succeed', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const sessionKey = 'agent:child:subagent:queued';
    const ctx = { sessionKey, sessionId: 'session-1', runId: 'run-1' };
    backend.onSessionStart({ sessionId: 'parent' }, { sessionId: 'parent' });
    backend.onLlmInput(llmInput(), ctx);
    backend.onAfterToolCall({ toolName: 'read', params: {} }, ctx);
    backend.onModelCallEnded(modelEnded('first', 1), ctx);
    backend.onBeforeMessageWrite({
      message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'reply' },
    }, { sessionKey });
    backend.onAgentEnd({ messages: [], success: true }, ctx);
    backend.onLlmOutput(llmOutput(), ctx);
    backend.onSubagentSpawned({
      childSessionKey: sessionKey, agentId: 'child', mode: 'run', threadRequested: false, runId: ctx.runId,
    }, { requesterSessionKey: 'parent', childSessionKey: sessionKey, runId: ctx.runId });
    assert.equal(nf.calls.llmCallEnd.length, 1);
    assert.match(JSON.stringify(nf.calls.llmCallEnd[0]?.response), /reply/);
  });

  it('allows late direct replay when deferred write replay was dropped', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf, { maxRecordsPerKey: 1 });
    const sessionKey = 'agent:child:subagent:queued';
    const ctx = { sessionKey, sessionId: 'session-1', runId: 'run-1' };
    backend.onSessionStart({ sessionId: 'parent' }, { sessionId: 'parent' });
    backend.onLlmInput(llmInput(), ctx);
    backend.onAfterToolCall({ toolName: 'read', params: {} }, ctx);
    backend.onModelCallEnded(modelEnded('first', 1), ctx);
    backend.onBeforeMessageWrite({
      message: { role: 'assistant', provider: 'openai', model: 'gpt-4', content: 'reply' },
    }, { sessionKey });
    backend.onAgentEnd({ messages: [], success: true }, ctx);
    assert.ok(backend.state().counters.capacityDrops > 0);
    assert.equal(backend.state().sessions.get(ctx.sessionId)?.replay.phase(ctx.runId), 'recoverable');
    backend.onSubagentSpawned({
      childSessionKey: sessionKey, agentId: 'child', mode: 'run', threadRequested: false, runId: ctx.runId,
    }, { requesterSessionKey: 'parent', childSessionKey: sessionKey, runId: ctx.runId });
    backend.onLlmOutput(llmOutput(), ctx);
    assert.equal(nf.calls.llmCallEnd.length, 1);
    assert.match(JSON.stringify(nf.calls.llmCallEnd[0]?.response), /"hi"/);
  });

  it('keeps a shared run ambiguous after capacity pressure', async () => {
    const backend = createBackend(createNemoRelayRuntime());
    for (let i = 0; i <= 512; i++) backend.onLlmInput({ ...llmInput(), runId: String(i) }, {});
    backend.onLlmInput({ ...llmInput(), sessionId: 'other', runId: '0' }, {});
    await backend.cleanupSession({ runId: '0', reason: 'reset' });
    assert.equal(backend.state().sessions.size, 2);
    assert.equal(backend.state().runOwners.size, 512);
  });

  it('deduplicates a completion after only its call index entry was evicted', () => {
    const backend = createBackend(createNemoRelayRuntime());
    backend.onModelCallEnded(modelEnded('first', 1), {});
    for (let i = 0; i < 512; i++) backend.onModelCallStarted(modelStarted(String(i)), {});
    backend.onModelCallEnded(modelEnded('first', 2), {});
    assert.equal([...backend.state().modelTimingsByLlmKey.values()].flat().length, 1);
  });

  it('bounds the initial history including the current prompt', () => {
    const backend = createBackend(createNemoRelayRuntime(), { maxRecordsPerKey: 1 });
    backend.onLlmInput({ ...llmInput(), historyMessages: [{ role: 'user', content: 'earlier' }] }, {});
    const turn = backend.state().sessions.get('session-1')?.replay.turns.get('run-1');
    assert.equal(turn?.history.length, 1);
    assert.doesNotMatch(JSON.stringify(turn?.history), /earlier/);
  });

  it('locates an oversized prompt after compaction without buffering its text', () => {
    const backend = createBackend(createNemoRelayRuntime());
    const ctx = { sessionId: 'session-1', runId: 'run-1' };
    const prompt = 'secret'.repeat(12000);
    backend.onLlmInput({ ...llmInput(), prompt, historyMessages: Array(10).fill({}) }, ctx);
    const session = backend.state().sessions.get(ctx.sessionId)!;
    assert.doesNotMatch(JSON.stringify([...session.replay.turns.values()]), /secret/);
    backend.onAgentEnd({ success: true, messages: [
      { role: 'user', content: prompt }, { role: 'assistant', content: 'answer' },
    ] }, ctx);
    assert.equal(session.replay.replies.current?.content, 'answer');
  });

  it('rejects stale transcript fallback after expiry markers overflow', () => {
    const backend = createBackend(createNemoRelayRuntime(), { maxRecordsPerKey: 600 });
    const ctx = { sessionId: 'session-1' };
    for (let i = 0; i < 513; i++) backend.onLlmInput({ ...llmInput(), runId: String(i) }, ctx);
    const session = backend.state().sessions.get(ctx.sessionId)!;
    for (const turn of session.replay.turns.values()) turn.observedAtMs = 0;
    backend.onAgentEnd({ runId: '0', success: true, messages: [{ role: 'assistant', content: 'old' }] }, ctx);
    assert.equal(session.replay.replies.current, undefined);
  });

  it('matches a compacted transcript without retaining hidden prompts', () => {
    const backend = createBackend(createNemoRelayRuntime(), {}, { includePrompts: false });
    const ctx = { sessionId: 'session-1', runId: 'run-1' };
    backend.onLlmInput({ ...llmInput(), prompt: 'secret', historyMessages: Array(10).fill({}) }, ctx);
    const session = backend.state().sessions.get(ctx.sessionId)!;
    assert.doesNotMatch(JSON.stringify([...session.replay.turns.values()]), /secret/);
    backend.onAgentEnd({ success: true, messages: [
      { role: 'user', content: 'secret' }, { role: 'assistant', content: 'answer' },
    ] }, ctx);
    assert.equal(session.replay.replies.current?.content, 'answer');
    const marks = backend.state().counters.marksEmitted;
    backend.onBeforeAgentFinalize({ ...ctx, runId: 'next', lastAssistantMessage: 'x'.repeat(65537), stopHookActive: false }, ctx);
    assert.equal(backend.state().counters.marksEmitted, marks + 1);
    assert.equal(session.replay.replies.current, undefined);
  });

  it('retains session-key cleanup after run ID churn', async () => {
    const backend = createBackend(createNemoRelayRuntime());
    backend.onSessionStart({ sessionId: 'session-1', sessionKey: 'stable' }, { sessionId: 'session-1' });
    for (let i = 0; i < 520; i++) backend.onLlmInput({ ...llmInput(), runId: String(i) }, {});
    await backend.cleanupSession({ sessionKey: 'stable', reason: 'reset' });
    assert.equal(backend.state().sessions.size, 0);
    assert.equal(backend.state().sessionAliases.size, 0);
  });

  it('discards expired outputs on both the grace timer and session drain without another hook', async () => {
    for (const grace of [10, 10000]) {
      const nf = createNemoRelayRuntime();
      const backend = createBackend(nf, { recordTtlMs: 1, llmOutputGraceMs: grace });
      backend.onLlmOutput(llmOutput(), {});
      await delay(25);
      assert.equal(backend.state().llmOutputsPendingInput.size, 0);
      await backend.stop('test');
      assert.equal(nf.calls.llmCall.length, 0);
    }
  });

  it('expires idle turn snapshots as well as the input queue', async () => {
    const backend = createBackend(createNemoRelayRuntime(), { recordTtlMs: 1 });
    backend.onLlmInput(llmInput(), {});
    await delay(10);
    backend.onLlmInput({ ...llmInput(), runId: 'fresh' }, {});
    assert.deepEqual([...backend.state().sessions.get('session-1')!.replay.turns.keys()], ['fresh']);
    backend.onAgentEnd({ runId: 'run-1', messages: [{ role: 'assistant', content: 'old' }], success: true },
      { sessionId: 'session-1' });
    assert.equal(backend.state().sessions.get('session-1')!.replay.replies.current, undefined);
  });

  it('bounds distinct keys and preserves live roots under session pressure', () => {
    const backend = createBackend(createNemoRelayRuntime(), {}, { includePrompts: false });
    for (let i = 0; i < 520; i++) backend.onLlmInput({ ...llmInput(), runId: String(i) }, {});
    const state = backend.state();
    assert.equal(state.llmInputs.size, 512);
    assert.equal(state.counters.captureSuppressed, 520);
    for (let i = 0; i < 130; i++) backend.onLlmInput({ ...llmInput(), sessionId: 'new-' + i, runId: 'new-' + i }, {});
    assert.equal(state.sessions.size, 128);
    assert.ok(state.sessions.has('session-1'));
    assert.ok(state.counters.capacityDrops > 0);
  });

  it('drops an oversized prompt without emitting a partial value', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    backend.onLlmInput({ ...llmInput(), prompt: 'secret'.repeat(12000) }, {});
    backend.onLlmOutput(llmOutput(), {});
    assert.doesNotMatch(JSON.stringify(nf.calls.llmCall), /secret/);
    assert.equal(backend.state().counters.oversizedPayloads, 1);
  });

  it('keeps disabled responses and stripped tool details out of history and root output', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf, {}, { includeResponses: false });
    const ctx = { sessionId: 'session-1', runId: 'run-1' };
    backend.onLlmInput({ ...llmInput(), historyMessages: [
      { role: 'assistant', content: 'private reply' },
      { role: 'toolResult', content: 'private result', details: { text: 'private copy' } },
    ] }, ctx);
    backend.onLlmOutput(llmOutput(), ctx);
    backend.onBeforeAgentFinalize({ ...ctx, lastAssistantMessage: 'private output', stopHookActive: false }, ctx);
    backend.onAgentEnd({ runId: ctx.runId, messages: [
      { role: 'user', content: 'hello' }, { role: 'assistant', content: 'private answer' },
      { role: 'assistant', content: 'private final' },
    ], success: true }, ctx);
    await backend.onSessionEnd({ ...ctx, messageCount: 3 }, ctx);
    assert.equal(nf.calls.llmCall.length, 1);
    assert.equal(nf.calls.popScope.length, 1);
    assert.doesNotMatch(JSON.stringify(nf.calls), /private/);
  });

  it('strips response content when response capture is disabled', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(
      nf,
      {},
      {
        includeResponses: false,
      },
    );

    backend.onLlmInput(llmInput(), { runId: 'run-1', sessionId: 'session-1' });
    backend.onLlmOutput(
      {
        ...llmOutput(),
        assistantTexts: ['classified response'],
      },
      { runId: 'run-1', sessionId: 'session-1' },
    );

    const response = nf.calls.llmCallEnd[0]?.response as ReplayResponse;
    assert.equal(response.choices[0].message.content, null);
    assert.equal(JSON.stringify(response).includes('classified response'), false);
    assert.equal((nf.calls.llmCallEnd[0]?.metadata as Record<string, unknown>).assistantTextsCount, 1);
  });

  it('applies capture settings to mixed output, history and both session finalizers', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf, {}, { includeResponses: false });
    const ctx = { runId: 'run-1', sessionId: 'session-1' };
    const call = { type: 'toolCall', id: 'call-1', name: 'read', arguments: { path: 'private-path' } };
    const assistant = { role: 'assistant', content: [{ type: 'text', text: 'private-reply' }, call] };
    const historyMessages = [assistant, { role: 'toolResult', toolCallId: call.id, content: 'private-result' }];
    backend.onLlmInput({ ...llmInput(), historyMessages }, ctx);
    backend.onLlmOutput({ ...llmOutput(), assistantTexts: ['private-reply'], assistantToolCalls: [call] }, ctx);
    backend.onBeforeAgentFinalize({ ...ctx, stopHookActive: false, lastAssistantMessage: 'private-final' }, ctx);
    backend.onAgentEnd({ runId: ctx.runId, messages: [...historyMessages, assistant], success: true }, ctx);
    await backend.onSessionEnd({ sessionId: ctx.sessionId, messageCount: 3, reason: 'idle' }, ctx);

    const response = nf.calls.llmCallEnd[0]?.response as ReplayResponse;
    assert.equal(response.choices[0].finish_reason, 'tool_calls');
    assert.equal(response.choices[0].message.content, null);
    assert.deepEqual(response.choices[0].message.tool_calls, [{
      id: call.id, type: 'function', function: { name: 'read', arguments: '{"stripped":true}' },
    }]);
    assert.doesNotMatch(JSON.stringify(nf.calls), /private-/);
  });

  it('discards direct-turn writes before the next message-write fallback', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    for (const runId of ['first', 'second']) {
      const ctx = { runId, sessionId: 'session-1' };
      const input = { ...llmInput(), runId, prompt: runId, systemPrompt: 'instructions' };
      backend.onLlmInput(input, ctx);
      const message = { role: 'assistant', provider: input.provider, model: input.model, content: runId + ' reply' };
      backend.onBeforeMessageWrite({ message }, { sessionKey: ctx.sessionId });
      backend.onModelCallEnded({ ...modelEnded(runId, 1), runId }, ctx);
      if (runId === 'first') backend.onLlmOutput({ ...llmOutput(), runId }, ctx);
      backend.onAgentEnd({ runId, messages: [message], success: true }, ctx);
    }
    assert.equal(nf.calls.llmCallEnd.length, 2);
    const request = nf.calls.llmCall[1]?.request as ReplayRequest;
    assert.deepEqual(request.content.messages, [
      { role: 'system', content: 'instructions' }, { role: 'user', content: 'second' },
    ]);
    const response = nf.calls.llmCallEnd[1]?.response as ReplayResponse;
    assert.equal(response.choices[0].message.content, 'second reply');
  });

  it('does not duplicate current prompt when history already ends with the same user message', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);

    backend.onLlmInput(
      {
        runId: 'run-1',
        sessionId: 'session-1',
        provider: 'openai',
        model: 'gpt-4',
        prompt: 'hello',
        historyMessages: [{ role: 'user', content: [{ type: 'text', text: 'hello' }] }],
        imagesCount: 0,
      },
      { runId: 'run-1', sessionId: 'session-1' },
    );
    backend.onLlmOutput(llmOutput(), { runId: 'run-1', sessionId: 'session-1' });

    const request = nf.calls.llmCall[0]?.request as ReplayRequest;
    assert.deepEqual(request.content.messages, [{ role: 'user', content: 'hello' }]);
  });

  it('evicts stale expanded correlation records by TTL', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf, { recordTtlMs: 1 });
    const stalePendingOutput = {
      sessionOwnerKey: 'session-1',
      sessionId: 'session-1',
      runId: 'old-run',
      provider: 'openai',
      model: 'gpt-4',
      event: llmOutput(),
      ctx: { runId: 'old-run', sessionId: 'session-1' },
      observedAtMs: 0,
      timer: setTimeout(() => {}, 10_000),
    };

    backend.state().llmInputs.set('stale-input', [
      {
        sessionOwnerKey: 'session-1',
        sessionId: 'session-1',
        runId: 'old-run',
        provider: 'openai',
        model: 'gpt-4',
        prompt: 'old',
        historyMessages: [],
        imagesCount: 0,
        observedAtMs: 0,
      },
    ]);
    backend.state().llmOutputsPendingInput.set('stale-output', [stalePendingOutput]);
    backend.state().modelTimingsByLlmKey.set('stale-timing', [
      {
        sessionOwnerKey: 'session-1',
        sessionId: 'session-1',
        runId: 'old-run',
        callId: 'old-call',
        provider: 'openai',
        model: 'gpt-4',
        consumed: false,
        observedAtMs: 0,
      },
    ]);

    backend.onLlmInput(llmInput(), { runId: 'run-1', sessionId: 'session-1' });

    assert.equal(backend.state().llmInputs.has('stale-input'), false);
    assert.equal(backend.state().llmOutputsPendingInput.has('stale-output'), false);
    assert.equal(stalePendingOutput.timer, undefined);
    assert.equal(backend.state().modelTimingsByLlmKey.has('stale-timing'), false);
  });
});

type ReplayRequest = {
  content: {
    messages?: unknown[];
    prompt?: string;
    systemPrompt?: string;
    imagesCount?: number;
    placeholderRequest?: boolean;
  };
};

type ReplayResponse = {
  choices: [{ message: { content: string | null; tool_calls?: unknown[] }; finish_reason: string | null }];
  usage?: Record<string, number>;
};

type TestNemoRelayRuntime = NemoRelayRuntimeModule & {
  calls: {
    pushScope: Array<{
      name: string;
      scopeType: number;
      data: unknown;
      metadata: unknown;
      input: unknown;
      timestamp: number | null | undefined;
    }>;
    popScope: Array<{ handle: unknown; output: unknown }>;
    event: Array<{ name: string; handle: unknown; data: unknown; metadata: unknown }>;
    setThreadScopeStack: unknown[];
    llmCall: Array<{
      name: string;
      request: unknown;
      data: unknown;
      metadata: unknown;
      modelName: string | null | undefined;
      timestamp: number | null | undefined;
    }>;
    llmCallEnd: Array<{
      handle: unknown;
      response: unknown;
      data: unknown;
      metadata: unknown;
      timestamp: number | null | undefined;
    }>;
    toolCall: Array<{ name: string; args: unknown; metadata: unknown }>;
    toolCallEnd: Array<{ handle: unknown; result: unknown; data: unknown; metadata: unknown }>;
    toolConditionalExecution: Array<{ name: string; args: unknown }>;
  };
};

function createBackend(
  nf: TestNemoRelayRuntime,
  correlation: Partial<ReturnType<typeof parseConfig>['correlation']> = {},
  capture: Partial<ReturnType<typeof parseConfig>['capture']> = {},
): HookReplayBackend {
  return new HookReplayBackend({
    nf,
    config: parseConfig({
      correlation,
      capture,
    }),
    logger: createLogger(),
    agentVersion: 'test-version',
  });
}

function createLogger(): PluginLogger {
  return {
    info: () => {},
    warn: () => {},
    error: () => {},
  };
}

function createNemoRelayRuntime(): TestNemoRelayRuntime {
  let nextScopeId = 0;
  const previousStack = { id: 'previous' };
  const calls: TestNemoRelayRuntime['calls'] = {
    pushScope: [],
    popScope: [],
    event: [],
    setThreadScopeStack: [],
    llmCall: [],
    llmCallEnd: [],
    toolCall: [],
    toolCallEnd: [],
    toolConditionalExecution: [],
  };

  return {
    ScopeType: { Agent: 0 } as NemoRelayRuntimeModule['ScopeType'],
    calls,
    createScopeStack: () =>
      ({ id: `stack-${nextScopeId++}` }) as unknown as ReturnType<NemoRelayRuntimeModule['createScopeStack']>,
    currentScopeStack: () => previousStack as unknown as ReturnType<NemoRelayRuntimeModule['currentScopeStack']>,
    withScopeStack: (_stack, run) => run(),
    setThreadScopeStack: (stack) => calls.setThreadScopeStack.push(stack),
    pushScope: (name, scopeType, _handle, _attributes, data, metadata, input, timestamp) => {
      const handle = { id: `scope-${nextScopeId++}` };
      calls.pushScope.push({ name, scopeType, data, metadata, input, timestamp });
      return handle as unknown as ReturnType<NemoRelayRuntimeModule['pushScope']>;
    },
    popScope: (handle, output) => calls.popScope.push({ handle, output }),
    event: (name, handle, data, metadata) => {
      calls.event.push({ name, handle, data, metadata });
    },
    llmCall: (name, request, _handle, _attributes, data, metadata, modelName, timestamp) => {
      const handle = { id: `llm-${nextScopeId++}` };
      calls.llmCall.push({ name, request, data, metadata, modelName, timestamp });
      return handle as unknown as ReturnType<NemoRelayRuntimeModule['llmCall']>;
    },
    llmCallEnd: (handle, response, data, metadata, timestamp) => {
      calls.llmCallEnd.push({ handle, response, data, metadata, timestamp });
    },
    toolCall: (name, argsValue, _handle, _attributes, _data, metadata) => {
      const handle = { id: `tool-${nextScopeId++}` };
      calls.toolCall.push({ name, args: argsValue, metadata });
      return handle as unknown as ReturnType<NemoRelayRuntimeModule['toolCall']>;
    },
    toolCallEnd: (handle, result, data, metadata) => {
      calls.toolCallEnd.push({ handle, result, data, metadata });
    },
    llmConditionalExecution: async () => {},
    toolConditionalExecution: async (name, args) => {
      calls.toolConditionalExecution.push({ name, args });
    },
  };
}

function llmInput() {
  return {
    runId: 'run-1',
    sessionId: 'session-1',
    provider: 'openai',
    model: 'gpt-4',
    prompt: 'hello',
    historyMessages: [],
    imagesCount: 0,
  };
}

function llmOutput() {
  return {
    runId: 'run-1',
    sessionId: 'session-1',
    provider: 'openai',
    model: 'gpt-4',
    assistantTexts: ['hi'],
  };
}

function assertNoOverclaimedReplayMetadata(metadata: unknown): void {
  assert.ok(metadata && typeof metadata === 'object');
  const record = metadata as Record<string, unknown>;
  assert.equal('agent_kind' in record, false);
  assert.equal('provider_payload_exact' in record, false);
  assert.equal('fidelity_source' in record, false);
  assert.equal('gateway_path' in record, false);
  assert.equal('gateway_route' in record, false);
}

function modelStarted(callId: string) {
  return {
    runId: 'run-1',
    callId,
    sessionId: 'session-1',
    provider: 'openai',
    model: 'gpt-4',
  };
}

function modelEnded(callId: string, durationMs: number) {
  return {
    ...modelStarted(callId),
    durationMs,
    outcome: 'completed' as const,
  };
}

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function isRefableTimer(timer: unknown): timer is { hasRef: () => boolean } {
  return (
    typeof timer === 'object' &&
    timer !== null &&
    'hasRef' in timer &&
    typeof (timer as { hasRef?: unknown }).hasRef === 'function'
  );
}
