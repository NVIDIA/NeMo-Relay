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
      Date.now = () => 1_000;
      backend.onLlmInput(
        { ...llmInput(), runId: 'old-run', prompt: 'old question' },
        { runId: 'old-run', sessionId: 'session-1' },
      );
      Date.now = () => 2_000;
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
    assert.deepEqual([...(session?.trajectoryReplayedRuns ?? [])], ['run-2', 'run-3']);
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
    assert.deepEqual([...(session?.turns?.keys() ?? [])], ['run-2', 'run-3']);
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
