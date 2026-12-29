// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * HookReplayBackend tests covering session lifecycle, aliases, marks, and cleanup.
 */
import assert from 'node:assert/strict';
import { describe, it } from 'node:test';

import { parseConfig } from '../src/config.js';
import { errorToJson, toJsonRecord } from '../src/hook-replay/marks.js';
import { HookReplayBackend } from '../src/hooks-backend.js';
import type { NemoRelayRuntimeModule } from '../src/modules.js';
import type { PluginLogger } from '../src/openclaw-api.js';

describe('HookReplayBackend', () => {
  it('admits a replacement while an enriched key-only owner is delivering', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const sessionKey = 'shared';
    backend.onAfterToolCall({ toolName: 'read', params: {} }, { sessionKey });
    const first = { sessionKey, sessionId: 'first' };
    backend.onSessionStart(first, first);
    let release!: () => void;
    const delivery = new Promise<void>(resolve => { release = resolve; });
    nf.flushSubscribers = () => delivery;
    const closing = backend.onSessionEnd({ ...first, messageCount: 1 }, first);
    const next = { sessionKey, sessionId: 'next' };
    backend.onSessionStart(next, next);
    backend.onAfterToolCall({ toolName: 'late', params: {} }, first);
    release();
    await closing;
    assert.ok(backend.state().sessions.get('next')?.rootHandle);
    assert.equal(backend.state().counters.toolSpansReplayed, 1);
    assert.equal(backend.state().sessionAliases.get(sessionKey), 'next');
  });

  it('does not infer a surviving child from a shared run after its sibling closes', async () => {
    const backend = createBackend(createNemoRelayRuntime());
    backend.onSessionStart({ sessionId: 'parent' }, { sessionId: 'parent' });
    for (const childSessionKey of ['one', 'two']) {
      backend.onSubagentSpawned({
        childSessionKey, runId: 'shared', agentId: 'child', mode: 'run', threadRequested: false,
      }, { requesterSessionKey: 'parent', childSessionKey, runId: 'shared' });
      backend.onAfterToolCall({ toolName: 'read', params: {} }, { sessionKey: childSessionKey, runId: 'shared' });
    }
    await backend.cleanupSession({ sessionKey: 'two', reason: 'reset' });
    backend.onAfterToolCall({ toolName: 'late', params: {} }, { runId: 'shared' });
    assert.equal(backend.state().counters.toolSpansReplayed, 2);
  });

  it('opens a session root and records aliases on session_start', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);

    backend.onSessionStart(
      { sessionId: 'session-1', sessionKey: 'session-key-1', resumedFrom: 'previous-session' },
      { sessionId: 'session-1', sessionKey: 'session-key-1', agentId: 'agent-1' },
    );

    const session = backend.state().sessions.get('session-1');
    assert.ok(session);
    assert.equal(session.sessionId, 'session-1');
    assert.equal(session.sessionKey, 'session-key-1');
    assert.equal(session.agentId, 'agent-1');
    assert.equal(session.resumedFrom, 'previous-session');
    assert.equal(backend.state().sessionAliases.get('session-key-1'), 'session-1');
    assert.equal(nf.calls.pushScope.length, 1);
    assert.deepEqual(nf.calls.pushScope[0]?.metadata, {
      source: 'openclaw.session_start',
      hook_event_name: 'session_start',
      sessionId: 'session-1',
      sessionKey: 'session-key-1',
      agentId: 'agent-1',
    });
    assert.deepEqual(nf.calls.pushScope[0]?.input, {
      sessionId: 'session-1',
      source: 'session_start',
      sessionKey: 'session-key-1',
      agentId: 'agent-1',
      resumedFrom: 'previous-session',
    });
    assertNoOverclaimedHookMetadata(nf.calls.pushScope[0]?.metadata);
    assert.deepEqual(
      nf.calls.event.map((event) => event.name),
      ['openclaw.session_start'],
    );
    assert.deepEqual(nf.calls.event[0]?.metadata, {
      source: 'openclaw.session_start',
      hook_event_name: 'session_start',
      sessionId: 'session-1',
      sessionKey: 'session-key-1',
      agentId: 'agent-1',
    });
    assertNoOverclaimedHookMetadata(nf.calls.event[0]?.metadata);
  });

  it('emits session_start when a session is created lazily from llm_input', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);

    backend.onLlmInput(
      {
        runId: 'run-1',
        sessionId: 'lazy-session',
        provider: 'openai',
        model: 'gpt',
        prompt: 'hello',
        historyMessages: [],
        imagesCount: 0,
      },
      { runId: 'run-1', sessionId: 'lazy-session' },
    );

    assert.deepEqual(
      nf.calls.event.map((event) => event.name),
      ['openclaw.session_start'],
    );
    assert.deepEqual(nf.calls.event[0]?.data, {
      sessionId: 'lazy-session',
      source: 'lazy_session',
      runId: 'run-1',
    });
    assert.deepEqual(nf.calls.pushScope[0]?.metadata, {
      source: 'openclaw.lazy_session',
      sessionId: 'lazy-session',
      runId: 'run-1',
    });
    assert.deepEqual(nf.calls.pushScope[0]?.input, {
      sessionId: 'lazy-session',
      source: 'lazy_session',
      runId: 'run-1',
    });
    assertNoOverclaimedHookMetadata(nf.calls.pushScope[0]?.metadata);
    assert.deepEqual(nf.calls.event[0]?.metadata, {
      source: 'openclaw.lazy_session',
      sessionId: 'lazy-session',
      runId: 'run-1',
    });
    assertNoOverclaimedHookMetadata(nf.calls.event[0]?.metadata);
  });

  it('keeps concurrent sessions isolated by scope handle and alias', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);

    backend.onSessionStart({ sessionId: 'a', sessionKey: 'ka' }, { sessionId: 'a', sessionKey: 'ka' });
    backend.onSessionStart({ sessionId: 'b', sessionKey: 'kb' }, { sessionId: 'b', sessionKey: 'kb' });

    const first = backend.state().sessions.get('a');
    const second = backend.state().sessions.get('b');
    assert.ok(first?.rootHandle);
    assert.ok(second?.rootHandle);
    assert.notEqual(first.rootHandle, second.rootHandle);
    assert.equal(backend.state().sessionAliases.get('ka'), 'a');
    assert.equal(backend.state().sessionAliases.get('kb'), 'b');
  });

  it('opens a fresh root when a closing session key is reused', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const first = { sessionId: 'first', sessionKey: 'shared' };
    const next = { sessionId: 'next', sessionKey: 'shared' };
    backend.onSessionStart(first, first);
    const closing = backend.onSessionEnd({ ...first, messageCount: 0 }, first);
    backend.onSessionStart(next, next);
    await closing;
    assert.equal(nf.calls.pushScope.length, 2);
    assert.equal(backend.state().sessionAliases.get('shared'), 'next');
    assert.ok(backend.state().sessions.get('next')?.rootHandle);
  });

  it('joins delayed key-only cleanup without closing a successor', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const sessionKey = 'shared';
    backend.onAfterToolCall({ toolName: 'read', params: {} }, { sessionKey });
    let release!: () => void;
    const pending = new Promise<void>(resolve => { release = resolve; });
    nf.flushSubscribers = () => pending;
    const close = () => backend.cleanupSession({ sessionKey, reason: 'reset' });
    const first = close();
    const next = { sessionId: 'next', sessionKey };
    backend.onSessionStart(next, next);
    const duplicate = close();
    release();
    await Promise.all([first, duplicate]);
    assert.equal(nf.calls.popScope.length, 1);
    assert.ok(backend.state().sessions.get('next')?.rootHandle);
    await backend.stop('test');
  });

  it('rejects ambiguous writes, tool observations and cleanup during key reuse', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const sessionKey = 'shared';
    const first = { sessionKey, sessionId: 'first' };
    backend.onSessionStart(first, first);
    let release!: () => void;
    const pending = new Promise<void>(resolve => { release = resolve; });
    nf.flushSubscribers = () => pending;
    const close = backend.onSessionEnd({ ...first, messageCount: 0 }, first);
    const next = { sessionKey, sessionId: 'next' };
    backend.onSessionStart(next, next);
    backend.onAfterToolCall({ toolName: 'allowed', params: {} }, { ...next, runId: 'shared-run' });
    backend.onAfterToolCall({ toolName: 'late', params: {} }, { sessionKey });
    const skipped = backend.state().counters.skippedEvents;
    backend.onBeforeMessageWrite({
      message: { role: 'assistant', provider: 'p', model: 'm', content: 'old reply' },
    }, { sessionKey });
    assert.equal(backend.state().counters.skippedEvents, skipped + 1);
    const duplicate = backend.cleanupSession({ sessionKey, runId: 'shared-run', reason: 'reset' });
    release();
    await Promise.all([close, duplicate]);
    assert.equal(backend.state().counters.toolSpansReplayed, 1);
    assert.equal(backend.state().sessions.get('next')?.replay.turns.size, 0);
    assert.equal(nf.calls.popScope.length, 1);
    await backend.cleanupSession({ sessionKey, reason: 'reset' });
    assert.equal(nf.calls.popScope.length, 1);
    await backend.onSessionEnd({ ...next, messageCount: 0 }, next);
    assert.equal(nf.calls.popScope.length, 2);
  });

  it('ignores late spawn events for a retiring child', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const sessionKey = 'agent:child:subagent:late';
    const first = { sessionKey, sessionId: 'first' };
    backend.onSessionStart({ sessionId: 'parent' }, { sessionId: 'parent' });
    backend.onSessionStart(first, first);
    const close = backend.onSessionEnd({ ...first, messageCount: 0 }, first);
    backend.onSubagentSpawned({
      childSessionKey: sessionKey, runId: 'child', mode: 'run', agentId: 'child', threadRequested: false,
    }, { requesterSessionKey: 'parent', childSessionKey: sessionKey, runId: 'child' });
    await close;
    const next = { sessionKey, sessionId: 'next' };
    backend.onSessionStart(next, next);
    assert.equal(backend.state().sessions.get('next')?.pendingRootOpen, true);
    await backend.stop('test');
  });

  it('retires child lineage before retrying a failed pop', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const sessionKey = 'agent:child:subagent:shared';
    const first = { sessionId: 'first', sessionKey };
    backend.onSessionStart({ sessionId: 'parent' }, { sessionId: 'parent' });
    backend.onSubagentSpawned({
      childSessionKey: sessionKey, runId: 'child', mode: 'run', agentId: 'child', threadRequested: false,
    }, { requesterSessionKey: 'parent', childSessionKey: sessionKey, runId: 'child' });
    backend.onSessionStart(first, first);
    const pop = nf.popScope;
    nf.popScope = () => { throw new Error('pop failed'); };
    await assert.rejects(backend.onSessionEnd({ ...first, messageCount: 0 }, first));
    nf.popScope = pop;
    const next = { sessionId: 'next', sessionKey };
    backend.onSessionStart(next, next);
    assert.equal(backend.state().sessions.get('next')?.pendingRootOpen, true);
    await backend.stop('test');
  });

  it('retries a unique failed owner even when active run routing saturates', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const tool = (sessionId: string, runId: string) =>
      backend.onAfterToolCall({ toolName: 'read', params: {} }, { sessionId, runId });
    tool('first', 'retry');
    const pop = nf.popScope;
    nf.popScope = () => { throw new Error('pop failed'); };
    const retry = () => backend.cleanupSession({ runId: 'retry', reason: 'reset' });
    await assert.rejects(retry());
    nf.popScope = pop;
    for (let i = 0; i < 1025; i++) tool('second', String(i));
    assert.ok(backend.state().runIndexFull);
    await retry();
    assert.deepEqual([...backend.state().sessions.keys()], ['second']);
    await backend.stop('test');
  });

  it('isolates failed close retries from active run capacity and shared IDs', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const tool = (sessionId: string, runId: string) =>
      backend.onAfterToolCall({ toolName: 'read', params: {} }, { sessionId, runId });
    for (let i = 0; i < 512; i++) tool('first', String(i));
    const pop = nf.popScope;
    nf.popScope = () => { throw new Error('pop failed'); };
    await assert.rejects(backend.cleanupSession({ runId: '0', reason: 'reset' }), /root remains open/);
    nf.popScope = pop;
    tool('second', 'new');
    tool('second', '1');
    assert.equal(backend.state().runOwners.get('new'), 'second');
    await backend.cleanupSession({ runId: '1', reason: 'reset' });
    assert.equal(backend.state().sessions.size, 2);
    await backend.cleanupSession({ runId: '0', reason: 'reset' });
    assert.deepEqual([...backend.state().sessions.keys()], ['second']);
    tool('second', 'another');
    assert.equal(backend.state().runOwners.get('another'), 'second');
    assert.deepEqual(backend.state().runOwners.get('1'), { remaining: 1 });
    await backend.cleanupSession({ runId: 'new', reason: 'reset' });
    assert.equal(backend.state().sessions.size, 0);
  });

  it('releases unique run slots before subscriber delivery finishes', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    for (let i = 0; i < 512; i++) {
      backend.onAfterToolCall({ toolName: 'read', params: {} }, { sessionId: 'first', runId: String(i) });
    }
    let release!: () => void;
    nf.flushSubscribers = () => new Promise<void>(resolve => { release = resolve; });
    const closing = backend.onSessionEnd({ sessionId: 'first', messageCount: 1 }, { sessionId: 'first' });
    backend.onAfterToolCall({ toolName: 'read', params: {} }, { sessionId: 'second', runId: 'new' });
    release();
    await closing;
    assert.equal(backend.state().runOwners.get('new'), 'second');
    assert.ok(!backend.state().runIndexFull);
  });

  for (const reuseDuringClose of [false, true]) {
    it(`retains shared run ambiguity through both deliveries with late reuse=${reuseDuringClose}`, async () => {
      const nf = createNemoRelayRuntime();
      const backend = createBackend(nf);
      let release!: () => void;
      const delivery = new Promise<void>(resolve => { release = resolve; });
      nf.flushSubscribers = () => delivery;
      const open = (sessionId: string) => backend.onAfterToolCall({ toolName: 'read', params: {} },
        { sessionId, runId: 'shared' });
      open('a');
      if (!reuseDuringClose) open('b');
      const a = backend.cleanupSession({ sessionId: 'a', reason: 'reset' });
      if (reuseDuringClose) open('b');
      const b = backend.cleanupSession({ sessionId: 'b', reason: 'reset' });
      open('c');
      const delayed = backend.cleanupSession({ runId: 'shared', reason: 'reset' });
      release();
      await Promise.all([a, b, delayed]);
      assert.deepEqual([...backend.state().sessions.keys()], ['c']);
    });
  }

  it('retains child identity without inheriting a replacement requester', async () => {
    const backend = createBackend(createNemoRelayRuntime());
    backend.onSessionStart({ sessionId: 'parent' }, { sessionId: 'parent' });
    backend.onSubagentSpawned({
      childSessionKey: 'child', runId: 'child-run', agentId: 'child', mode: 'run', threadRequested: false,
    }, { requesterSessionKey: 'parent', childSessionKey: 'child', runId: 'child-run' });
    await backend.cleanupSession({ sessionId: 'parent', reason: 'reset' });
    backend.onAfterToolCall({ toolName: 'read', params: {} }, { runId: 'child-run' });
    assert.equal(backend.state().sessions.get('child')?.scopeRole, 'subagent');
    assert.equal(backend.state().sessions.size, 1);
  });

  it('does not resurrect a closed run association during delivery', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const first = { sessionId: 'first', runId: 'run' };
    backend.onSessionStart({ sessionId: 'other' }, { sessionId: 'other' });
    backend.onAfterToolCall({ toolName: 'read', params: {} }, first);
    let release!: () => void;
    nf.flushSubscribers = () => new Promise<void>(resolve => { release = resolve; });
    const closing = backend.onSessionEnd({ sessionId: 'first', messageCount: 1 }, first);
    backend.onAfterToolCall({ toolName: 'read', params: {} }, first);
    release();
    await closing;
    assert.equal(backend.state().runOwners.has('run'), false);
    assert.equal(backend.state().sessionAliases.has('first'), false);
    assert.equal(backend.state().counters.toolSpansReplayed, 1);
  });

  it('never redirects a delayed run-only cleanup to the remaining owner', async () => {
    const backend = createBackend(createNemoRelayRuntime());
    for (const sessionId of ['a', 'b']) {
      backend.onAfterToolCall({ toolName: 'read', params: {} }, { sessionId, runId: 'shared' });
    }
    await backend.cleanupSession({ sessionKey: 'a', reason: 'idle' });
    await backend.cleanupSession({ runId: 'shared', reason: 'idle' });
    assert.deepEqual([...backend.state().sessions.keys()], ['b']);
  });

  it('rejects conflicting session identities without redirecting cleanup', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    for (const id of ['a', 'b']) {
      const ctx = { sessionId: id, sessionKey: 'k' + id };
      backend.onSessionStart(ctx, ctx);
    }
    for (const sessionId of ['a', 'unrelated']) {
      backend.onAfterToolCall({ toolName: 'read', params: {}, durationMs: 1 },
        { toolName: 'read', sessionId, sessionKey: 'kb' });
    }
    assert.equal(backend.state().counters.toolSpansReplayed, 0);
    await backend.cleanupSession({ sessionKey: 'kb', reason: 'idle' });
    assert.deepEqual([...backend.state().sessions.keys()], ['a']);
  });

  it('drains before close, emits unpaired timing mark, and evicts session records', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);

    backend.onSessionStart({ sessionId: 'session-1' }, { sessionId: 'session-1' });
    backend.onLlmInput(
      {
        runId: 'run-1',
        sessionId: 'session-1',
        provider: 'openai',
        model: 'gpt',
        prompt: 'hello',
        historyMessages: [],
        imagesCount: 0,
      },
      { runId: 'run-1', sessionId: 'session-1' },
    );
    backend.onLlmOutput(
      {
        runId: 'run-1',
        sessionId: 'session-1',
        provider: 'openai',
        model: 'gpt',
        assistantTexts: ['hi'],
      },
      { runId: 'run-1', sessionId: 'session-1' },
    );
    backend.onModelCallEnded(
      {
        runId: 'run-1',
        callId: 'call-1',
        sessionId: 'session-1',
        provider: 'openai',
        model: 'gpt',
        durationMs: 42,
        outcome: 'completed',
      },
      { runId: 'run-1', sessionId: 'session-1' },
    );

    await backend.onSessionEnd({ sessionId: 'session-1', messageCount: 3, reason: 'idle' }, { sessionId: 'session-1' });

    assert.equal(backend.state().sessions.size, 0);
    assert.equal(backend.state().sessionAliases.size, 0);
    assert.equal(backend.state().llmInputs.size, 0);
    assert.equal(backend.state().llmOutputsPendingInput.size, 0);
    assert.equal(backend.state().modelCallsByCallId.size, 0);
    assert.equal(backend.state().modelTimingsByLlmKey.size, 0);
    assert.deepEqual(
      nf.calls.event.map((event) => event.name),
      ['openclaw.session_start', 'openclaw.model_call_timing_unpaired', 'openclaw.session_end'],
    );
    assert.deepEqual(nf.calls.event.at(-1)?.metadata, {
      source: 'openclaw.session_end',
      hook_event_name: 'session_end',
      sessionId: 'session-1',
    });
    assertNoOverclaimedHookMetadata(nf.calls.event.at(-1)?.metadata);
    assert.equal(nf.calls.popScope.length, 1);
  });

  it('emits blocked tool marks from after_tool_call only', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);

    backend.onSessionStart({ sessionId: 'session-1', sessionKey: 'sk' }, { sessionId: 'session-1', sessionKey: 'sk' });
    backend.onAfterToolCall(
      {
        toolName: 'dangerous_tool',
        params: {},
        toolCallId: 'tool-call-1',
        result: { details: { status: 'blocked', deniedReason: 'policy' } },
        durationMs: 5,
      },
      { sessionKey: 'sk', runId: 'run-1', toolName: 'dangerous_tool', toolCallId: 'tool-call-1' },
    );

    assert.deepEqual(
      nf.calls.event.map((event) => event.name),
      ['openclaw.session_start', 'openclaw.tool_blocked'],
    );
    assert.deepEqual(nf.calls.event[1]?.data, {
      toolName: 'dangerous_tool',
      toolCallId: 'tool-call-1',
      runId: 'run-1',
      blocked: true,
      durationMs: 5,
    });
    assert.deepEqual(nf.calls.event[1]?.metadata, {
      source: 'openclaw.after_tool_call',
      hook_event_name: 'after_tool_call',
      sessionId: 'session-1',
      sessionKey: 'sk',
      runId: 'run-1',
      toolCallId: 'tool-call-1',
    });
    assertNoOverclaimedHookMetadata(nf.calls.event[1]?.metadata);
  });

  it('ignores impossible durations when a tool opens the session', () => {
    for (const durationMs of [-1, Infinity, NaN, Number.MAX_VALUE]) {
      const nf = createNemoRelayRuntime();
      const backend = createBackend(nf);
      withMockedNow([1000], () => {
        backend.onAfterToolCall({ toolName: 'read', params: {}, durationMs }, { sessionId: 'session' });
      });
      assert.equal(nf.calls.pushScope[0]?.timestamp, 1_000_000);
    }
  });

  it('backdates a lazy session root to tool start when after_tool_call is the first hook', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);

    withMockedNow([1000], () => {
      backend.onAfterToolCall(
        {
          toolName: 'read_file',
          params: { path: '/workspace/file.txt' },
          toolCallId: 'tool-call-1',
          runId: 'run-1',
          result: { text: 'ok' },
          durationMs: 7,
        },
        {
          runId: 'run-1',
          sessionId: 'session-1',
          sessionKey: 'session-key-1',
          toolCallId: 'tool-call-1',
        },
      );
    });

    assert.equal(nf.calls.pushScope.length, 1);
    assert.equal(nf.calls.pushScope[0]?.timestamp, 993_000);
    assert.deepEqual(
      nf.calls.event.map((event) => event.name),
      ['openclaw.session_start'],
    );
    assert.equal(nf.calls.event[0]?.timestamp, 993_000);
  });

  it('recovers a live root by alias after its initial session mark fails', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const ctx = { sessionId: 'session', sessionKey: 'key' };
    const event = nf.event;
    nf.event = () => { throw new Error('start failed'); };
    backend.safeReplay('session_start', undefined, () => backend.onSessionStart(ctx, ctx));
    nf.event = event;
    await backend.cleanupSession({ sessionKey: ctx.sessionKey, reason: 'reset' });
    assert.equal(nf.calls.pushScope.length, 1);
    assert.deepEqual(nf.calls.event.map(e => e.name), ['openclaw.session_start', 'openclaw.session_end']);
    assert.equal(nf.calls.popScope.length, 1);
    assert.equal(nf.calls.popScope[0]?.handle, nf.calls.pushScope[0]?.handle);
    assert.equal(backend.state().sessions.size, 0);
  });

  it('safe replay restores the previous scope stack and fails open', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);

    backend.onSessionStart({ sessionId: 'session-1' }, { sessionId: 'session-1' });
    const session = backend.state().sessions.get('session-1');
    assert.ok(session);

    assert.doesNotThrow(() => {
      backend.emitCapturedUnderSession('test_throw', session, () => {
        throw new Error('boom');
      });
    });

    assert.equal(backend.state().counters.replayErrors, 1);
    assert.equal(nf.calls.setThreadScopeStack.at(-1), nf.previousStack);
  });

  it('bounds repeated replay warnings by label', () => {
    const nf = createNemoRelayRuntime();
    const logger = createLogger();
    const backend = createBackend(nf, logger);

    backend.safeReplay('same_failure', undefined, () => {
      throw new Error('first');
    });
    backend.safeReplay('same_failure', undefined, () => {
      throw new Error('second');
    });

    assert.equal(logger.messages.warn.length, 1);
    assert.match(logger.messages.warn[0] ?? '', /same_failure/);
    assert.equal(backend.state().counters.replayErrors, 2);
  });

  it('returns undefined from before_agent_finalize', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);

    const result = backend.onBeforeAgentFinalize(
      {
        runId: 'run-1',
        sessionId: 'session-1',
        stopHookActive: false,
      },
      { runId: 'run-1', sessionId: 'session-1' },
    );

    assert.equal(result, undefined);
    assert.deepEqual(
      nf.calls.event.map((event) => event.name),
      ['openclaw.session_start', 'openclaw.before_agent_finalize'],
    );
    assert.deepEqual(nf.calls.event[1]?.metadata, {
      source: 'openclaw.before_agent_finalize',
      hook_event_name: 'before_agent_finalize',
      sessionId: 'session-1',
      runId: 'run-1',
    });
    assertNoOverclaimedHookMetadata(nf.calls.event[1]?.metadata);
    assert.equal(nf.calls.event[1]?.handle, nf.calls.event[0]?.handle);
  });

  it('keeps a spawn with an ambiguous requester out of a successor trace', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const first = { sessionId: 'first', sessionKey: 'reused' };
    backend.onSessionStart(first, first);
    const pop = nf.popScope;
    nf.popScope = () => { throw new Error('pop failed'); };
    const close = () => backend.onSessionEnd({ ...first, messageCount: 0 }, first);
    await assert.rejects(close, /root remains open/);
    nf.popScope = pop;
    const childSessionKey = 'agent:child:subagent:queued';
    backend.onSubagentSpawned({
      childSessionKey, runId: 'child', agentId: 'child', mode: 'run', threadRequested: false,
    }, { requesterSessionKey: first.sessionKey, childSessionKey, runId: 'child' });
    assert.equal(nf.calls.pushScope.length, 1);
    const next = { ...first, sessionId: 'next' };
    backend.onSessionStart(next, next);
    assert.equal(nf.calls.pushScope.length, 2);
    await close();
    assert.equal(backend.state().sessionAliases.get(first.sessionKey), 'next');
    assert.ok(!backend.state().sessions.has('first'));
    await backend.stop('test');
  });

  it('keeps a failed pop retryable without accepting events after the end mark', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const ctx = { sessionId: 'session', sessionKey: 'key' };
    backend.onSessionStart(ctx, ctx);
    const pop = nf.popScope;
    nf.popScope = () => { throw new Error('pop failed'); };
    const close = () => backend.onSessionEnd({ ...ctx, messageCount: 0 }, ctx);
    await assert.rejects(close, /root remains open/);
    backend.onAfterToolCall({ toolName: 'read', params: {} }, ctx);
    backend.onBeforeMessageWrite({ message: { role: 'user', content: 'late' } }, ctx);
    assert.equal(backend.state().counters.toolSpansReplayed, 0);
    assert.equal(backend.state().sessions.get('session')?.replay.turns.size ?? 0, 0);
    nf.popScope = pop;
    await close();
    assert.equal(backend.state().sessions.size, 0);
    assert.equal(nf.calls.event.filter(event => event.name === 'openclaw.session_end').length, 1);
  });

  it('keeps aliases during subscriber delivery without replaying under a closed root', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const ctx = { sessionId: 'session', sessionKey: 'key' };
    backend.onSessionStart(ctx, ctx);
    let release!: () => void;
    nf.flushSubscribers = () => new Promise<void>(resolve => { release = resolve; });
    const closing = backend.onSessionEnd({ ...ctx, messageCount: 0 }, ctx);
    const duplicate = backend.cleanupSession({ sessionKey: 'key', reason: 'reset' });
    backend.onAfterToolCall({ toolName: 'read', params: {} }, { sessionKey: 'key' });
    assert.equal(nf.calls.pushScope.length, 1);
    assert.equal(backend.state().counters.toolSpansReplayed, 0);
    release();
    await Promise.all([closing, duplicate]);
    assert.equal(backend.state().sessionAliases.size, 0);
    assert.equal(nf.calls.popScope.length, 1);
  });

  for (const failure of ['root creation', 'session-start mark']) {
    it(`continues shutdown draining and retries failed ${failure}`, async () => {
      const nf = createNemoRelayRuntime();
      const backend = createBackend(nf);
      const childKey = 'agent:child:subagent:child-key';
      backend.onSessionStart(
        { sessionId: 'child-session', sessionKey: childKey },
        { sessionId: 'child-session', sessionKey: childKey },
      );
      backend.onSessionStart({ sessionId: 'other-session' }, { sessionId: 'other-session' });
      const child = [...backend.state().sessions.values()].find((session) => session.sessionId === 'child-session');
      assert.ok(child);
      assert.equal(child.pendingRootOpen, true);
      let failOnce = true;
      const originalPush = nf.pushScope;
      const originalEvent = nf.event;
      nf.pushScope = (...args) => {
        if (failure === 'root creation' && failOnce) {
          failOnce = false;
          throw new Error('injected root creation failure');
        }
        return originalPush(...args);
      };
      nf.event = (...args) => {
        if (failure === 'session-start mark' && args[0] === 'openclaw.session_start' && failOnce) {
          failOnce = false;
          throw new Error('injected session-start mark failure');
        }
        return originalEvent(...args);
      };

      await assert.rejects(backend.drainForGatewayStop('shutdown'), /failed to close OpenClaw sessions/);
      assert.equal(child.closePromise, undefined, 'a failed closure must permit retry');
      assert.equal(backend.state().sessions.size, 1, 'the other session must still drain');
      assert.equal(nf.calls.popScope.length, 1);
      await backend.onSessionEnd(
        { sessionId: 'child-session', sessionKey: childKey, messageCount: 1, reason: 'shutdown' },
        { sessionId: 'child-session', sessionKey: childKey },
      );
      assert.equal(backend.state().sessions.size, 0);
      assert.equal(nf.calls.pushScope.length, 2, 'retry must reuse a partially opened root');
      assert.equal(nf.calls.popScope.length, 2);
      assert.equal(nf.calls.popScope[1]?.handle, nf.calls.pushScope[1]?.handle);
    });
  }

  it('keeps gateway stop reason out of the root session output when a final answer is known', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);

    backend.onAgentEnd(
      {
        runId: 'run-1',
        messages: [
          { role: 'user', content: 'hello' },
          { role: 'assistant', provider: 'openai', model: 'gpt', content: 'Final answer.' },
        ],
        success: true,
      },
      { runId: 'run-1', sessionId: 'session-1' },
    );
    await backend.drainForGatewayStop('gateway stopping');

    assert.deepEqual(nf.calls.popScope[0]?.output, {
      content: 'Final answer.',
      source: 'openclaw.agent_end',
      runId: 'run-1',
      success: true,
    });
    assert.deepEqual(nf.calls.event[1]?.metadata, {
      source: 'openclaw.agent_end',
      hook_event_name: 'agent_end',
      sessionId: 'session-1',
      runId: 'run-1',
    });
    assertNoOverclaimedHookMetadata(nf.calls.event[1]?.metadata);
    assert.equal(nf.calls.event[1]?.handle, nf.calls.event[0]?.handle);
    assert.deepEqual(nf.calls.event.at(-1)?.data, { reason: 'gateway stopping' });
  });

  it('does not infer a child from ambiguous or superseded spawn records', () => {
    for (const [secondKey, secondRun] of [['other', 'shared'], ['child', 'replacement']] as const) {
      const backend = createBackend(createNemoRelayRuntime());
      const spawn = (childSessionKey: string, runId: string) => backend.onSubagentSpawned({
        childSessionKey, runId, agentId: 'worker', mode: 'run', threadRequested: false,
      }, { requesterSessionKey: 'parent', childSessionKey, runId });
      spawn('child', 'shared');
      spawn(secondKey, secondRun);
      backend.onAfterToolCall({ toolName: 'read', params: {} }, { sessionId: 'separate', runId: 'shared' });
      const session = backend.state().sessions.get('separate');
      assert.ok(session);
      assert.equal(session.scopeRole, undefined);
      assert.equal(session.sessionKey, undefined);
    }
  });

  it('does not attach an unrelated explicit key to a reused child run', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    backend.onSubagentSpawned({
      childSessionKey: 'child-key', agentId: 'child', mode: 'run', threadRequested: false, runId: 'shared',
    }, { requesterSessionKey: 'parent', childSessionKey: 'child-key', runId: 'shared' });
    backend.onAfterToolCall({ toolName: 'read', params: {}, durationMs: 1 },
      { toolName: 'read', sessionKey: 'other', runId: 'shared' });
    assert.equal(backend.state().sessionAliases.has('child-key'), false);
    assert.equal(backend.state().sessions.get('other')?.scopeRole, undefined);
  });

  it('records subagent marks under the requester alias without merging child session identity', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);

    backend.onSessionStart(
      { sessionId: 'parent-session', sessionKey: 'parent-key' },
      { sessionId: 'parent-session', sessionKey: 'parent-key' },
    );
    backend.onSubagentSpawned(
      {
        childSessionKey: 'child-key',
        agentId: 'child-agent',
        mode: 'run',
        threadRequested: false,
        runId: 'child-run',
      },
      { requesterSessionKey: 'parent-key', childSessionKey: 'child-key', runId: 'child-run' },
    );

    assert.equal(backend.state().sessionAliases.get('child-key'), undefined);
    assert.deepEqual(
      nf.calls.event.map((event) => event.name),
      ['openclaw.session_start', 'openclaw.subagent_spawned'],
    );
    assert.deepEqual(nf.calls.event[1]?.metadata, {
      source: 'openclaw.subagent_spawned',
      hook_event_name: 'subagent_spawned',
      sessionId: 'parent-session',
      sessionKey: 'parent-key',
      runId: 'child-run',
    });
    assertNoOverclaimedHookMetadata(nf.calls.event[1]?.metadata);
    assert.equal(nf.calls.event[1]?.handle, nf.calls.event[0]?.handle);
  });

  it('records subagent end marks under the requester alias without merging child session identity', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);

    backend.onSessionStart(
      { sessionId: 'parent-session', sessionKey: 'parent-key' },
      { sessionId: 'parent-session', sessionKey: 'parent-key' },
    );
    backend.onSubagentEnded(
      {
        targetSessionKey: 'child-key',
        targetKind: 'subagent',
        reason: 'completed',
        outcome: 'ok',
        runId: 'child-run',
      },
      { requesterSessionKey: 'parent-key', childSessionKey: 'child-key', runId: 'child-run' },
    );

    assert.equal(backend.state().sessionAliases.get('child-key'), undefined);
    assert.deepEqual(
      nf.calls.event.map((event) => event.name),
      ['openclaw.session_start', 'openclaw.subagent_ended'],
    );
    assert.deepEqual(nf.calls.event[1]?.metadata, {
      source: 'openclaw.subagent_ended',
      hook_event_name: 'subagent_ended',
      sessionId: 'parent-session',
      sessionKey: 'parent-key',
      runId: 'child-run',
    });
    assertNoOverclaimedHookMetadata(nf.calls.event[1]?.metadata);
    assert.equal(nf.calls.event[1]?.handle, nf.calls.event[0]?.handle);
  });

  it('nests child session activity under the requester when subagent_spawned arrives first', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);

    withMockedNow([1000, 1000, 2000, 2000, 3000, 4000], () => {
      backend.onSubagentSpawned(
        {
          childSessionKey: 'agent:child-agent:subagent:child-key',
          agentId: 'child-agent',
          mode: 'run',
          threadRequested: false,
          runId: 'child-run',
        },
        {
          requesterSessionKey: 'parent-key',
          childSessionKey: 'agent:child-agent:subagent:child-key',
          runId: 'child-run',
        },
      );
      backend.onSessionStart(
        { sessionId: 'parent-session', sessionKey: 'parent-key' },
        { sessionId: 'parent-session', sessionKey: 'parent-key' },
      );
      backend.onSessionStart(
        { sessionId: 'child-session', sessionKey: 'agent:child-agent:subagent:child-key' },
        {
          sessionId: 'child-session',
          sessionKey: 'agent:child-agent:subagent:child-key',
        },
      );
      backend.onAgentEnd(
        {
          runId: 'child-run',
          messages: [{ role: 'assistant', provider: 'openai', model: 'gpt', content: 'Child answer.' }],
          success: true,
        },
        {
          runId: 'child-run',
          sessionId: 'child-session',
          sessionKey: 'agent:child-agent:subagent:child-key',
          agentId: 'child-agent',
        },
      );
    });

    assert.equal(nf.calls.pushScope.length, 2);
    assert.equal(nf.calls.pushScope[1]?.parentHandle, nf.calls.pushScope[0]?.handle);
    assert.equal(nf.calls.pushScope[1]?.timestamp, 3000 * 1000);
    assert.deepEqual(nf.calls.pushScope[1]?.metadata, {
      source: 'openclaw.session_start',
      hook_event_name: 'session_start',
      sessionId: 'child-session',
      sessionKey: 'agent:child-agent:subagent:child-key',
      agentId: 'child-agent',
      runId: 'child-run',
      nemo_relay_scope_role: 'subagent',
    });

    const spawnMark = nf.calls.event.find((event) => event.name === 'openclaw.subagent_spawned');
    const childAgentEnd = nf.calls.event.find((event) => event.name === 'openclaw.agent_end');
    assert.equal(spawnMark?.handle, nf.calls.pushScope[0]?.handle);
    assert.equal(childAgentEnd?.handle, nf.calls.pushScope[1]?.handle);
    assert.equal(spawnMark?.timestamp, 1000 * 1000);
    assert.equal(childAgentEnd?.timestamp, 4000 * 1000);
  });

  it('keeps spawn-first child activity deferred until the requester root exists', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);

    withMockedNow([1000, 1000, 2000, 3000, 4000], () => {
      backend.onSubagentSpawned(
        {
          childSessionKey: 'agent:child-agent:subagent:child-key',
          agentId: 'child-agent',
          mode: 'run',
          threadRequested: false,
          runId: 'child-run',
        },
        {
          requesterSessionKey: 'parent-key',
          childSessionKey: 'agent:child-agent:subagent:child-key',
          runId: 'child-run',
        },
      );
      backend.onSessionStart(
        { sessionId: 'child-session', sessionKey: 'agent:child-agent:subagent:child-key' },
        {
          sessionId: 'child-session',
          sessionKey: 'agent:child-agent:subagent:child-key',
        },
      );
      backend.onAgentEnd(
        {
          runId: 'child-run',
          messages: [{ role: 'assistant', provider: 'openai', model: 'gpt', content: 'Child answer.' }],
          success: true,
        },
        {
          runId: 'child-run',
          sessionId: 'child-session',
          sessionKey: 'agent:child-agent:subagent:child-key',
          agentId: 'child-agent',
        },
      );
      backend.onSessionStart(
        { sessionId: 'parent-session', sessionKey: 'parent-key' },
        { sessionId: 'parent-session', sessionKey: 'parent-key' },
      );
    });

    assert.equal(nf.calls.pushScope.length, 2);
    assert.equal(nf.calls.pushScope[1]?.parentHandle, nf.calls.pushScope[0]?.handle);
    assert.equal(nf.calls.pushScope[0]?.timestamp, 4000 * 1000);
    assert.equal(nf.calls.pushScope[1]?.timestamp, 2000 * 1000);
    assert.deepEqual(nf.calls.pushScope[1]?.metadata, {
      source: 'openclaw.session_start',
      hook_event_name: 'session_start',
      sessionId: 'child-session',
      sessionKey: 'agent:child-agent:subagent:child-key',
      agentId: 'child-agent',
      runId: 'child-run',
      nemo_relay_scope_role: 'subagent',
    });

    const spawnMark = nf.calls.event.find((event) => event.name === 'openclaw.subagent_spawned');
    const childAgentEnd = nf.calls.event.find((event) => event.name === 'openclaw.agent_end');
    assert.equal(spawnMark?.handle, nf.calls.pushScope[0]?.handle);
    assert.equal(spawnMark?.timestamp, 1000 * 1000);
    assert.equal(childAgentEnd?.handle, nf.calls.pushScope[1]?.handle);
    assert.equal(childAgentEnd?.timestamp, 3000 * 1000);
  });

  it('keeps a spawn-first child nested when the child closes before requester session_start', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);

    withMockedNow([1000, 1000, 2000, 3000, 4000], () => {
      backend.onSubagentSpawned(
        {
          childSessionKey: 'agent:child-agent:subagent:child-key',
          agentId: 'child-agent',
          mode: 'run',
          threadRequested: false,
          runId: 'child-run',
        },
        {
          requesterSessionKey: 'parent-key',
          childSessionKey: 'agent:child-agent:subagent:child-key',
          runId: 'child-run',
        },
      );
      backend.onSessionStart(
        { sessionId: 'child-session', sessionKey: 'agent:child-agent:subagent:child-key' },
        {
          sessionId: 'child-session',
          sessionKey: 'agent:child-agent:subagent:child-key',
        },
      );
    });

    await withMockedNow([3000], () =>
      backend.onSessionEnd(
        { sessionId: 'child-session', sessionKey: 'agent:child-agent:subagent:child-key', messageCount: 1, reason: 'idle' },
        { sessionId: 'child-session', sessionKey: 'agent:child-agent:subagent:child-key' },
      ),
    );

    withMockedNow([4000], () => {
      backend.onSessionStart(
        { sessionId: 'parent-session', sessionKey: 'parent-key' },
        { sessionId: 'parent-session', sessionKey: 'parent-key' },
      );
    });

    assert.equal(nf.calls.pushScope.length, 2);
    assert.equal(nf.calls.pushScope[1]?.parentHandle, nf.calls.pushScope[0]?.handle);
    assert.equal(nf.calls.pushScope[0]?.timestamp, 1000 * 1000);
    assert.equal(nf.calls.pushScope[1]?.timestamp, 2000 * 1000);
    assert.equal(nf.calls.popScope.length, 1);

    const sessionStartEvents = nf.calls.event.filter((event) => event.name === 'openclaw.session_start');
    const spawnMark = nf.calls.event.find((event) => event.name === 'openclaw.subagent_spawned');
    const childSessionEnd = nf.calls.event.find(
      (event) => event.name === 'openclaw.session_end' && event.handle === nf.calls.pushScope[1]?.handle,
    );
    assert.equal(sessionStartEvents.length, 2);
    assert.equal(spawnMark?.handle, nf.calls.pushScope[0]?.handle);
    assert.ok(childSessionEnd);
  });

  it('keeps session_start-first child activity on the existing child scope after subagent_spawned', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);

    withMockedNow([1000, 2000, 3000, 4000], () => {
      backend.onSessionStart(
        { sessionId: 'parent-session', sessionKey: 'parent-key' },
        { sessionId: 'parent-session', sessionKey: 'parent-key' },
      );
      backend.onSessionStart(
        { sessionId: 'child-session', sessionKey: 'agent:child-agent:subagent:child-key' },
        {
          sessionId: 'child-session',
          sessionKey: 'agent:child-agent:subagent:child-key',
        },
      );
      backend.onSubagentSpawned(
        {
          childSessionKey: 'agent:child-agent:subagent:child-key',
          agentId: 'child-agent',
          mode: 'run',
          threadRequested: false,
          runId: 'child-run',
        },
        {
          requesterSessionKey: 'parent-key',
          childSessionKey: 'agent:child-agent:subagent:child-key',
          runId: 'child-run',
        },
      );
      backend.onAgentEnd(
        {
          runId: 'child-run',
          messages: [{ role: 'assistant', provider: 'openai', model: 'gpt', content: 'Child answer.' }],
          success: true,
        },
        {
          runId: 'child-run',
        },
      );
    });

    assert.equal(nf.calls.pushScope.length, 2);
    assert.equal(nf.calls.pushScope[1]?.parentHandle, nf.calls.pushScope[0]?.handle);
    assert.equal(nf.calls.pushScope[1]?.timestamp, 2000 * 1000);
    assert.deepEqual(nf.calls.pushScope[1]?.metadata, {
      source: 'openclaw.session_start',
      hook_event_name: 'session_start',
      sessionId: 'child-session',
      sessionKey: 'agent:child-agent:subagent:child-key',
      agentId: 'child-agent',
      runId: 'child-run',
      nemo_relay_scope_role: 'subagent',
    });

    const childAgentEndEvents = nf.calls.event.filter(
      (event) => event.name === 'openclaw.agent_end' && event.handle === nf.calls.pushScope[1]?.handle,
    );
    assert.equal(childAgentEndEvents.length, 1);
    assert.equal(childAgentEndEvents[0]?.timestamp, 4000 * 1000);
  });

  it('protects a deferred child from unrelated lineage churn', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const sessionKey = 'agent:child:subagent:protected';
    backend.onAfterToolCall({ toolName: 'read', params: {} }, { sessionKey });
    for (let i = 0; i <= 512; i++) {
      const childSessionKey = i ? 'child-' + i : sessionKey;
      backend.onSubagentSpawned({ childSessionKey, agentId: 'child', mode: 'run', threadRequested: false, runId: String(i) },
        { requesterSessionKey: 'parent', childSessionKey, runId: String(i) });
    }
    backend.onSessionStart({ sessionId: 'parent', sessionKey: 'parent' }, { sessionId: 'parent' });
    assert.equal(nf.calls.pushScope.length, 2);
    assert.equal(nf.calls.pushScope[1]?.parentHandle, nf.calls.pushScope[0]?.handle);
  });

  it('gives a missing requester the first available slot before admitting its child', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    for (let i = 0; i < 128; i++) backend.onSessionStart({ sessionId: String(i) }, { sessionId: String(i) });
    const childSessionKey = 'agent:child:subagent:full';
    backend.onSubagentSpawned({ childSessionKey, agentId: 'child', mode: 'run', threadRequested: false, runId: 'run' },
      { requesterSessionKey: 'parent', childSessionKey, runId: 'run' });
    await backend.cleanupSession({ sessionKey: '0', reason: 'reset' });
    const observe = () => backend.onAfterToolCall({ toolName: 'read', params: {} }, { sessionKey: childSessionKey });
    observe();
    assert.ok(backend.state().sessions.has('parent'));
    assert.equal(backend.state().sessions.size, 128);
    await backend.cleanupSession({ sessionKey: '1', reason: 'reset' });
    observe();
    backend.onSessionStart({ sessionId: 'parent' }, { sessionId: 'parent' });
    assert.ok(nf.calls.pushScope[128]?.handle);
    assert.equal(nf.calls.pushScope[129]?.parentHandle, nf.calls.pushScope[128]?.handle);
    await backend.stop('test');
  });

  it('seals session admission before awaiting subscriber delivery', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    backend.onSessionStart({ sessionId: 'first' }, { sessionId: 'first' });
    backend.onSessionStart({ sessionId: 'second' }, { sessionId: 'second' });
    let release!: () => void;
    const pending = new Promise<void>(resolve => { release = resolve; });
    nf.flushSubscribers = () => pending;
    const drain = backend.stop('shutdown');
    backend.onAgentEnd({ messages: [{ role: 'assistant', content: 'finished' }], success: true },
      { sessionId: 'second', runId: 'last' });
    backend.onSessionStart({ sessionId: 'late' }, { sessionId: 'late' });
    release();
    await drain;
    assert.equal(backend.state().sessions.size, 0);
    assert.equal(nf.calls.pushScope.length, 2);
    assert.match(JSON.stringify(nf.calls.popScope[1]), /finished/);
  });

  it('retains a spawn before its first child hook under lineage pressure', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    backend.onSessionStart({ sessionId: 'parent' }, { sessionId: 'parent' });
    for (let i = 0; i <= 512; i++) {
      const childSessionKey = 'child-' + i;
      backend.onSubagentSpawned({ childSessionKey, agentId: 'child', mode: 'run', threadRequested: false, runId: String(i) },
        { requesterSessionKey: 'parent', childSessionKey, runId: String(i) });
    }
    backend.onAfterToolCall({ toolName: 'read', params: {} }, { sessionKey: 'child-0' });
    assert.equal(nf.calls.pushScope[1]?.parentHandle, nf.calls.pushScope[0]?.handle);
  });

  it('does not infer a unique child when lineage admission was refused', () => {
    const backend = createBackend(createNemoRelayRuntime());
    backend.onSessionStart({ sessionId: 'parent' }, { sessionId: 'parent' });
    for (let i = 0; i <= 512; i++) {
      const childSessionKey = 'child-' + i;
      const runId = i === 0 || i === 512 ? 'shared' : String(i);
      backend.onSubagentSpawned({ childSessionKey, agentId: 'child', mode: 'run', threadRequested: false, runId },
        { requesterSessionKey: 'parent', childSessionKey, runId });
    }
    backend.onAfterToolCall({ toolName: 'read', params: {} }, { sessionId: 'separate', runId: 'shared' });
    assert.equal(backend.state().sessions.get('separate')?.sessionKey, undefined);
    assert.equal(backend.state().sessions.get('separate')?.scopeRole, undefined);
  });

  it('retains a newly observed long call under admission pressure', () => {
    const backend = createBackend(createNemoRelayRuntime(), createLogger(), {
      config: parseConfig({ correlation: { recordTtlMs: 10 } }),
    });
    const sessionKey = 'agent:child:subagent:long';
    withMockedNow([1000], () => {
      backend.onModelCallEnded({
        runId: 'long', callId: 'call', provider: 'openai', model: 'gpt',
        durationMs: 500, outcome: 'completed',
      }, { sessionKey });
      for (let i = 0; i < 128; i++) backend.onSessionStart({ sessionId: String(i) }, { sessionId: String(i) });
    });
    assert.ok(backend.state().sessions.get(sessionKey)?.pendingRootOpen);
  });

  it('retains deferred roots with fresh requester marks or message writes under pressure', () => {
    const backend = createBackend(createNemoRelayRuntime(), createLogger(), {
      config: parseConfig({ correlation: { recordTtlMs: 10 } }),
    });
    const spawn = (runId: string) => backend.onSubagentSpawned({
      childSessionKey: runId, agentId: 'child', mode: 'run', threadRequested: false, runId,
    }, { requesterSessionKey: 'parent', childSessionKey: runId, runId });
    const sessionKey = 'agent:child:subagent:writing';
    withMockedNow([1000], () => {
      spawn('first');
      backend.onAfterToolCall({ toolName: 'read', params: {} }, { sessionKey });
      for (let i = 0; i < 126; i++) backend.onAfterToolCall({ toolName: 'read', params: {} },
        { sessionKey: 'agent:child:subagent:' + i });
    });
    withMockedNow([1020], () => {
      spawn('second');
      backend.onBeforeMessageWrite({ message: { role: 'assistant', content: 'active' } }, { sessionKey });
      backend.onSessionStart({ sessionId: 'new' }, { sessionId: 'new' });
    });
    assert.deepEqual([...backend.state().sessions.keys()], ['parent', sessionKey, 'new']);
  });

  it('reopens run routing after pressure without reassigning a refused ID', async () => {
    const backend = createBackend(createNemoRelayRuntime());
    const tool = (sessionId: string, runId: string) =>
      backend.onAfterToolCall({ toolName: 'read', params: {} }, { sessionId, runId });
    for (let i = 0; i < 512; i++) tool('first', String(i));
    tool('other', 'refused');
    await backend.cleanupSession({ sessionKey: 'first', reason: 'reset' });
    tool('successor', 'refused');
    await backend.cleanupSession({ runId: 'refused', reason: 'reset' });
    assert.equal(backend.state().sessions.size, 2);
    tool('fresh', 'new');
    await backend.cleanupSession({ runId: 'new', reason: 'reset' });
    assert.deepEqual([...backend.state().sessions.keys()], ['other', 'successor']);
  });

  it('keeps admitting sessions after repeated waves of abandoned children', async () => {
    const backend = createBackend(createNemoRelayRuntime(), createLogger(), {
      config: parseConfig({ correlation: { recordTtlMs: 10 } }),
    });
    for (let wave = 0; wave < 7; wave++) {
      withMockedNow([1000 + wave * 20], () => {
        for (let i = 0; i < 128; i++) {
          const runId = wave + '-' + i;
          backend.onAfterToolCall({ toolName: 'read', params: {} },
            { sessionKey: 'agent:child:subagent:' + runId, runId });
        }
      });
    }
    withMockedNow([1200], () => backend.onSessionStart({ sessionId: 'fresh' }, { sessionId: 'fresh' }));
    assert.deepEqual([...backend.state().sessions.keys()], ['fresh']);
    await backend.cleanupSession({ sessionKey: 'fresh', reason: 'reset' });
    assert.equal(backend.state().sessions.size, 0);
    const sessionKey = 'agent:child:subagent:5-0';
    backend.onAfterToolCall({ toolName: 'read', params: {} }, { sessionId: 'next', sessionKey, runId: '5-0' });
    await backend.cleanupSession({ sessionKey, reason: 'reset' });
    await backend.cleanupSession({ runId: '5-0', reason: 'reset' });
    await backend.cleanupSession({ sessionKey, runId: '5-0', reason: 'reset' });
    assert.ok(backend.state().sessions.has('next'));
    backend.onAfterToolCall({ toolName: 'read', params: {} }, { sessionId: 'next', sessionKey, runId: 'new' });
    await backend.cleanupSession({ sessionKey, runId: 'new', reason: 'reset' });
    assert.equal(backend.state().sessions.size, 0);
  });

  it('delivers denials immediately even with a full queue and late close', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf, createLogger(), {
      config: parseConfig({ correlation: { maxRecordsPerKey: 1, recordTtlMs: 10 } }),
    });
    const ctx = { sessionKey: 'agent:child:subagent:blocked' };
    withMockedNow([1000], () => {
      backend.onAfterToolCall({ toolName: 'read', params: {} }, ctx);
      for (const toolName of ['write', 'exec']) {
        backend.onAfterToolCall({ toolName, params: {}, result: { details: { status: 'blocked', deniedReason: 'policy' } } }, ctx);
      }
    });
    assert.equal(nf.calls.event.filter(e => e.name === 'openclaw.tool_blocked').length, 2);
    await withMockedNow([1100], () => backend.cleanupSession({ ...ctx, reason: 'reset' }));
    assert.equal(nf.calls.event.filter(e => e.name === 'openclaw.tool_blocked').length, 2);
  });

  it('quarantines retired runs when reclaiming a failed deferred close', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf, createLogger(), {
      config: parseConfig({ correlation: { recordTtlMs: 10 } }),
    });
    withMockedNow([1000], () => {
      for (let i = 0; i < 128; i++) backend.onAfterToolCall({ toolName: 'read', params: {} },
        { sessionKey: 'agent:child:subagent:' + i, runId: String(i) });
    });
    const push = nf.pushScope;
    nf.pushScope = () => { throw new Error('failed open'); };
    await assert.rejects(backend.cleanupSession({ sessionKey: 'agent:child:subagent:0', reason: 'reset' }), /failed open/);
    nf.pushScope = push;
    withMockedNow([1020], () => backend.onAfterToolCall({ toolName: 'read', params: {} },
      { sessionId: 'next', runId: '0' }));
    await backend.cleanupSession({ runId: '0', reason: 'reset' });
    assert.ok(backend.state().sessions.get('next')?.rootHandle);
    await backend.stop('test');
  });

  it('keeps the original requester when retrying a failed deferred close', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);
    const childSessionKey = 'agent:child:subagent:retry';
    backend.onSubagentSpawned({
      childSessionKey, runId: 'run', agentId: 'child', mode: 'run', threadRequested: false,
    }, { requesterSessionKey: 'parent', childSessionKey, runId: 'run' });
    backend.onAfterToolCall({ toolName: 'read', params: {} }, { sessionKey: childSessionKey, runId: 'run' });
    const close = () => backend.cleanupSession({ sessionKey: childSessionKey, reason: 'reset' });
    const push = nf.pushScope;
    nf.pushScope = () => { throw new Error('failed open'); };
    await assert.rejects(close(), /failed open/);
    nf.pushScope = push;
    await close();
    assert.ok(nf.calls.pushScope[0]?.handle);
    assert.equal(nf.calls.pushScope[1]?.parentHandle, nf.calls.pushScope[0]?.handle);
    await backend.stop('test');
  });

  it('requires fresh identity when cleanup reuses a reclaimed child key', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf, createLogger(), {
      config: parseConfig({ correlation: { recordTtlMs: 10 } }),
    });
    const sessionKey = 'agent:child:subagent:0';
    withMockedNow([1000], () => {
      for (let i = 0; i < 128; i++) backend.onAfterToolCall({ toolName: 'read', params: {} },
        { sessionKey: 'agent:child:subagent:' + i, runId: String(i) });
    });
    withMockedNow([1020], () => backend.onSessionStart({ sessionId: 'other' }, { sessionId: 'other' }));
    const next = { sessionId: 'next', sessionKey, runId: 'fresh' };
    backend.onAfterToolCall({ toolName: 'read', params: {} }, next);
    backend.onBeforeMessageWrite({ message: {
      role: 'assistant', content: 'old reply', provider: 'openai', model: 'gpt',
    } }, { sessionKey });
    backend.onModelCallEnded({
      ...next, callId: 'successor', provider: 'openai', model: 'gpt', durationMs: 42, outcome: 'completed',
    }, next);
    backend.onAgentEnd({ runId: 'fresh', messages: [], success: true }, next);
    await backend.cleanupSession({ sessionKey, runId: '0', reason: 'reset' });
    await backend.cleanupSession({ sessionKey, reason: 'reset' });
    assert.ok(backend.state().sessions.has('next'));
    await backend.cleanupSession({ sessionKey, runId: 'fresh', reason: 'reset' });
    assert.equal(nf.calls.llmCallEnd.length, 0);
    assert.equal(backend.state().sessions.has('next'), false);
    await backend.stop('test');
  });

  it('reclaims expired unopened roots when the session pool fills', async () => {
    const backend = createBackend(createNemoRelayRuntime(), createLogger(), {
      config: parseConfig({ correlation: { recordTtlMs: 10 } }),
    });
    withMockedNow([1000], () => {
      for (let i = 0; i < 128; i++) backend.onAfterToolCall({ toolName: 'read', params: {} },
        { sessionKey: 'agent:child:subagent:' + i, runId: String(i) });
    });
    assert.equal(backend.state().sessions.size, 128);
    withMockedNow([1020], () => backend.onSessionStart({ sessionId: 'new' }, { sessionId: 'new' }));
    withMockedNow([1021], () => backend.onAfterToolCall({ toolName: 'read', params: {} }, { sessionId: 'new', runId: '0' }));
    await withMockedNow([1022], () => backend.cleanupSession({ runId: '0', reason: 'reset' }));
    assert.deepEqual([...backend.state().sessions.keys()], ['new']);
    await backend.cleanupSession({ sessionKey: 'new', reason: 'reset' });
    assert.equal(backend.state().sessions.size, 0);
    withMockedNow([1040], () => backend.onAfterToolCall({ toolName: 'read', params: {} }, { sessionId: 'successor', runId: '0' }));
    await backend.cleanupSession({ runId: '0', reason: 'reset' });
    await backend.cleanupSession({ sessionKey: 'agent:child:subagent:0', runId: '0', reason: 'reset' });
    assert.deepEqual([...backend.state().sessions.keys()], ['successor']);
    withMockedNow([1050], () => backend.onAfterToolCall({ toolName: 'read', params: {} },
      { sessionId: 'successor', runId: 'fresh' }));
    await backend.cleanupSession({ runId: 'fresh', reason: 'reset' });
    assert.equal(backend.state().sessions.size, 0);
    assert.equal(backend.state().reclaimedRuns.has('0'), true);
  });

  it('expires deferred child spans before delivery and before admitting fresh work', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf, createLogger(), {
      config: parseConfig({ correlation: { recordTtlMs: 10, maxRecordsPerKey: 1 } }),
    });
    const names: string[] = [];
    const original = nf.toolCall;
    nf.toolCall = (...args) => { names.push(args[0]); return original(...args); };
    const sessionKey = 'agent:child:subagent:deferred';
    const tool = (toolName: string) => backend.onAfterToolCall({ toolName, params: {} }, { sessionKey });
    withMockedNow([1000], () => tool('expired'));
    withMockedNow([1020], () => tool('fresh'));
    await withMockedNow([1021], () => backend.cleanupSession({ sessionKey, reason: 'idle' }));
    assert.deepEqual(names, ['fresh']);
    withMockedNow([2000], () => tool('expired-at-close'));
    await withMockedNow([2020], () => backend.cleanupSession({ sessionKey, reason: 'idle' }));
    assert.equal(names.length, 1);
    assert.equal(backend.state().counters.skippedEvents, 2);
  });

  it('expires stale pending subagent lineage before a late child session_start can reuse it', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf, createLogger(), {
      config: parseConfig({ correlation: { recordTtlMs: 1 } }),
    });

    withMockedNow([1000, 1000, 1002], () => {
      backend.onSessionStart(
        { sessionId: 'parent-session', sessionKey: 'parent-key' },
        { sessionId: 'parent-session', sessionKey: 'parent-key' },
      );
      backend.onSubagentSpawned(
        {
          childSessionKey: 'agent:child-agent:subagent:child-key',
          agentId: 'child-agent',
          mode: 'run',
          threadRequested: false,
          runId: 'child-run',
        },
        {
          requesterSessionKey: 'parent-key',
          childSessionKey: 'agent:child-agent:subagent:child-key',
          runId: 'child-run',
        },
      );
      backend.onSessionStart(
        { sessionId: 'child-session', sessionKey: 'agent:child-agent:subagent:child-key' },
        {
          sessionId: 'child-session',
          sessionKey: 'agent:child-agent:subagent:child-key',
        },
      );
    });

    assert.equal(nf.calls.pushScope.length, 1);
    assert.deepEqual(
      nf.calls.event.map((event) => event.name),
      ['openclaw.session_start', 'openclaw.subagent_spawned'],
    );
  });

  it('reconciles a deferred child session with later session_start before lineage promotion', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);

    withMockedNow([1000, 2000, 2000, 3000, 4000], () => {
      backend.onSessionStart(
        { sessionId: 'parent-session', sessionKey: 'parent-key' },
        { sessionId: 'parent-session', sessionKey: 'parent-key' },
      );
      backend.onAgentEnd(
        {
          runId: 'child-run',
          messages: [{ role: 'assistant', provider: 'openai', model: 'gpt', content: 'Child answer.' }],
          success: true,
        },
        {
          runId: 'child-run',
          sessionKey: 'agent:child-agent:subagent:child-key',
          agentId: 'child-agent',
        },
      );
      backend.onSessionStart(
        { sessionId: 'child-session', sessionKey: 'agent:child-agent:subagent:child-key' },
        {
          sessionId: 'child-session',
          sessionKey: 'agent:child-agent:subagent:child-key',
          agentId: 'child-agent',
        },
      );
      backend.onSubagentSpawned(
        {
          childSessionKey: 'agent:child-agent:subagent:child-key',
          agentId: 'child-agent',
          mode: 'run',
          threadRequested: false,
          runId: 'child-run',
        },
        {
          requesterSessionKey: 'parent-key',
          childSessionKey: 'agent:child-agent:subagent:child-key',
          runId: 'child-run',
        },
      );
      backend.onAgentEnd(
        {
          runId: 'child-run',
          messages: [{ role: 'assistant', provider: 'openai', model: 'gpt', content: 'Follow-up answer.' }],
          success: true,
        },
        {
          runId: 'child-run',
          agentId: 'child-agent',
        },
      );
    });

    assert.equal(nf.calls.pushScope.length, 2);
    assert.equal(nf.calls.pushScope[1]?.parentHandle, nf.calls.pushScope[0]?.handle);
    assert.equal(nf.calls.pushScope[1]?.timestamp, 3000 * 1000);

    const childSessionStartIndex = nf.calls.event.findIndex((event) => event.name === 'openclaw.session_start' && event.handle === nf.calls.pushScope[1]?.handle);
    const childAgentEndIndex = nf.calls.event.findIndex((event) => event.name === 'openclaw.agent_end' && event.handle === nf.calls.pushScope[1]?.handle);
    const spawnMarkIndex = nf.calls.event.findIndex((event) => event.name === 'openclaw.subagent_spawned');
    const childAgentEndEvents = nf.calls.event.filter(
      (event) => event.name === 'openclaw.agent_end' && event.handle === nf.calls.pushScope[1]?.handle,
    );
    assert.ok(childSessionStartIndex >= 0);
    assert.ok(childAgentEndIndex > childSessionStartIndex);
    assert.ok(spawnMarkIndex >= 0);
    assert.equal(childAgentEndEvents.length, 2);
    assert.equal(nf.calls.event[spawnMarkIndex]?.handle, nf.calls.pushScope[0]?.handle);
    assert.equal(nf.calls.event[childSessionStartIndex]?.timestamp, 3000 * 1000);
    assert.equal(nf.calls.event[childAgentEndIndex]?.timestamp, 2000 * 1000);
    assert.equal(nf.calls.event[spawnMarkIndex]?.timestamp, 4000 * 1000);
  });

  it('materializes a child root with the child session key when only child lineage is available', () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);

    withMockedNow([1000], () => {
      backend.onSubagentEnded(
        {
          targetSessionKey: 'agent:child-agent:subagent:child-key',
          targetKind: 'subagent',
          reason: 'completed',
          runId: 'child-run',
        },
        {
          childSessionKey: 'agent:child-agent:subagent:child-key',
          runId: 'child-run',
        },
      );
    });

    assert.equal(nf.calls.pushScope.length, 1);
    assert.equal(nf.calls.pushScope[0]?.parentHandle, null);
    assert.equal(nf.calls.pushScope[0]?.timestamp, 1000 * 1000);
    assert.deepEqual(nf.calls.pushScope[0]?.metadata, {
      source: 'openclaw.lazy_session',
      sessionId: 'agent:child-agent:subagent:child-key',
      sessionKey: 'agent:child-agent:subagent:child-key',
      runId: 'child-run',
      nemo_relay_scope_role: 'subagent',
    });
    assert.deepEqual(
      nf.calls.event.map((event) => event.name),
      ['openclaw.session_start', 'openclaw.subagent_ended'],
    );
    assert.equal(nf.calls.event[0]?.timestamp, 1000 * 1000);
    assert.equal(nf.calls.event[1]?.timestamp, 1000 * 1000);
    assert.equal(nf.calls.event[1]?.handle, nf.calls.pushScope[0]?.handle);
  });

  it('keeps deferred child model timing correlated when explicit session_start arrives later', async () => {
    const nf = createNemoRelayRuntime();
    const backend = createBackend(nf);

    withMockedNow([1000, 2000, 3000, 4000, 5000, 6000], () => {
      backend.onSessionStart(
        { sessionId: 'parent-session', sessionKey: 'parent-key' },
        { sessionId: 'parent-session', sessionKey: 'parent-key' },
      );
      backend.onModelCallEnded(
        {
          runId: 'child-run',
          callId: 'call-1',
          sessionKey: 'agent:child-agent:subagent:child-key',
          provider: 'openai',
          model: 'gpt',
          durationMs: 12,
          outcome: 'completed',
        },
        {
          runId: 'child-run',
          sessionKey: 'agent:child-agent:subagent:child-key',
          agentId: 'child-agent',
        },
      );
      backend.onSessionStart(
        { sessionId: 'child-session', sessionKey: 'agent:child-agent:subagent:child-key' },
        {
          sessionId: 'child-session',
          sessionKey: 'agent:child-agent:subagent:child-key',
          agentId: 'child-agent',
        },
      );
      backend.onSubagentSpawned(
        {
          childSessionKey: 'agent:child-agent:subagent:child-key',
          agentId: 'child-agent',
          mode: 'run',
          threadRequested: false,
          runId: 'child-run',
        },
        {
          requesterSessionKey: 'parent-key',
          childSessionKey: 'agent:child-agent:subagent:child-key',
          runId: 'child-run',
        },
      );
      backend.onLlmInput(
        {
          runId: 'child-run',
          sessionId: 'child-session',
          provider: 'openai',
          model: 'gpt',
          prompt: 'hello',
          historyMessages: [],
          imagesCount: 0,
        },
        {
          runId: 'child-run',
          sessionId: 'child-session',
          sessionKey: 'agent:child-agent:subagent:child-key',
          agentId: 'child-agent',
        },
      );
      backend.onLlmOutput(
        {
          runId: 'child-run',
          sessionId: 'child-session',
          provider: 'openai',
          model: 'gpt',
          assistantTexts: ['child answer'],
        },
        {
          runId: 'child-run',
          sessionId: 'child-session',
          sessionKey: 'agent:child-agent:subagent:child-key',
          agentId: 'child-agent',
        },
      );
    });

    assert.equal(nf.calls.llmCall.length, 1);
    assert.deepEqual(nf.calls.llmCall[0]?.metadata, {
      source: 'openclaw.llm_output',
      runId: 'child-run',
      sessionId: 'child-session',
      sessionKey: 'agent:child-agent:subagent:child-key',
      agentId: 'child-agent',
      provider: 'openai',
      model: 'gpt',
      callId: 'call-1',
    });

    await backend.onSessionEnd(
      {
        sessionId: 'child-session',
        sessionKey: 'agent:child-agent:subagent:child-key',
        messageCount: 1,
        reason: 'idle',
      },
      {
        sessionId: 'child-session',
        sessionKey: 'agent:child-agent:subagent:child-key',
        agentId: 'child-agent',
      },
    );

    assert.equal(backend.state().modelCallsByCallId.size, 0);
    assert.equal(backend.state().modelTimingsByLlmKey.size, 0);
    assert.equal(
      nf.calls.event.some((event) => event.name === 'openclaw.model_call_timing_unpaired'),
      false,
    );
  });

  it('normalizes circular replay payloads before NAPI boundaries', () => {
    const payload: Record<string, unknown> = { ok: true };
    payload.self = payload;

    assert.deepEqual(toJsonRecord(payload), {
      ok: true,
      self: { ok: true, self: '[Circular]' },
    });
    assert.deepEqual(
      toJsonRecord({
        finite: 42,
        nan: Number.NaN,
        positiveInfinity: Number.POSITIVE_INFINITY,
        negativeInfinity: Number.NEGATIVE_INFINITY,
      }),
      {
        finite: 42,
        nan: null,
        positiveInfinity: null,
        negativeInfinity: null,
      },
    );
    assert.deepEqual(errorToJson(new Error('boom')).message, 'boom');
  });

  it('normalizes prototype keys without mutating output prototypes', () => {
    const payload: Record<string, unknown> = {};
    Object.defineProperty(payload, '__proto__', {
      enumerable: true,
      value: { polluted: true },
    });

    const normalized = toJsonRecord(payload);

    assert.equal(Object.getPrototypeOf(normalized), Object.prototype);
    assert.deepEqual(normalized['__proto__'], { polluted: true });
    assert.equal(({} as Record<string, unknown>).polluted, undefined);
  });
});

type TestNemoRelayRuntime = NemoRelayRuntimeModule & {
  previousStack: { id: 'previous' };
  calls: {
    pushScope: Array<{
      name: string;
      scopeType: number;
      handle: unknown;
      parentHandle: unknown;
      data: unknown;
      metadata: unknown;
      input: unknown;
      timestamp: unknown;
    }>;
    popScope: Array<{ handle: unknown; output: unknown; timestamp: unknown }>;
    event: Array<{ name: string; handle: unknown; data: unknown; metadata: unknown; timestamp: unknown }>;
    llmCall: Array<{
      name: string;
      handle: unknown;
      request: unknown;
      parentHandle: unknown;
      data: unknown;
      metadata: unknown;
      modelName: unknown;
      timestamp: unknown;
    }>;
    llmCallEnd: Array<{ handle: unknown; response: unknown; data: unknown; metadata: unknown; timestamp: unknown }>;
    setThreadScopeStack: unknown[];
    toolConditionalExecution: Array<{ name: string; args: unknown }>;
  };
};

type TestLogger = PluginLogger & {
  messages: {
    warn: string[];
  };
};

function createBackend(
  nf: TestNemoRelayRuntime,
  logger = createLogger(),
  options: {
    config?: ReturnType<typeof parseConfig>;
  } = {},
): HookReplayBackend {
  return new HookReplayBackend({
    nf,
    config: options.config ?? parseConfig({}),
    logger,
    agentVersion: 'test-version',
  });
}

function createLogger(): TestLogger {
  const messages: TestLogger['messages'] = { warn: [] };
  return {
    messages,
    info: () => {},
    warn: (message) => messages.warn.push(message),
    error: () => {},
  };
}

function createNemoRelayRuntime(): TestNemoRelayRuntime {
  let nextScopeId = 0;
  const previousStack = { id: 'previous' as const };
  const calls: TestNemoRelayRuntime['calls'] = {
    pushScope: [],
    popScope: [],
    event: [],
    llmCall: [],
    llmCallEnd: [],
    setThreadScopeStack: [],
    toolConditionalExecution: [],
  };

  return {
    ScopeType: { Agent: 0 } as NemoRelayRuntimeModule['ScopeType'],
    previousStack,
    calls,
    createScopeStack: () =>
      ({ id: `stack-${nextScopeId++}` }) as unknown as ReturnType<NemoRelayRuntimeModule['createScopeStack']>,
    currentScopeStack: () => previousStack as unknown as ReturnType<NemoRelayRuntimeModule['currentScopeStack']>,
    withScopeStack: (_stack, run) => run(),
    setThreadScopeStack: (stack) => calls.setThreadScopeStack.push(stack),
    pushScope: (name, scopeType, parentHandle, _attributes, data, metadata, input, timestamp) => {
      const handle = { id: `scope-${nextScopeId++}` };
      calls.pushScope.push({ name, scopeType, handle, parentHandle, data, metadata, input, timestamp });
      return handle as unknown as ReturnType<NemoRelayRuntimeModule['pushScope']>;
    },
    popScope: (handle, output, timestamp) => {
      calls.popScope.push({ handle, output, timestamp });
    },
    event: (name, handle, data, metadata, timestamp) => {
      calls.event.push({ name, handle, data, metadata, timestamp });
    },
    llmCall: (name, request, parentHandle, _attributes, data, metadata, modelName, timestamp) => {
      const handle = { id: `llm-${nextScopeId++}` };
      calls.llmCall.push({ name, handle, request, parentHandle, data, metadata, modelName, timestamp });
      return handle as unknown as ReturnType<NemoRelayRuntimeModule['llmCall']>;
    },
    llmCallEnd: (handle, response, data, metadata, timestamp) => {
      calls.llmCallEnd.push({ handle, response, data, metadata, timestamp });
    },
    toolCall: () => ({}) as unknown as ReturnType<NemoRelayRuntimeModule['toolCall']>,
    toolCallEnd: () => {},
    llmConditionalExecution: async () => {},
    toolConditionalExecution: async (name, args) => {
      calls.toolConditionalExecution.push({ name, args });
    },
  };
}

function assertNoOverclaimedHookMetadata(metadata: unknown): void {
  assert.ok(metadata && typeof metadata === 'object');
  const record = metadata as Record<string, unknown>;
  assert.equal('agent_kind' in record, false);
  assert.equal('provider_payload_exact' in record, false);
  assert.equal('fidelity_source' in record, false);
  assert.equal('gateway_path' in record, false);
  assert.equal('gateway_route' in record, false);
  assert.equal('correlation' in record, false);
}

function withMockedNow<T>(values: number[], fn: () => T): T {
  const originalNow = Date.now;
  const performanceNow = performance.now;
  performance.now = () => Date.now() - performance.timeOrigin;
  let index = 0;
  Date.now = () => values[Math.min(index++, values.length - 1)] ?? originalNow();
  try {
    return fn();
  } finally {
    performance.now = performanceNow;
    Date.now = originalNow;
  }
}
