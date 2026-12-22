// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * LLM span reconstruction for OpenClaw hook replay.
 *
 * OpenClaw currently exposes public hooks for request snapshots, assistant
 * outputs, message writes, and model-call timing as separate event streams. This
 * module correlates those signals into NeMo Relay LLM spans while staying on the
 * public plugin API. The reconstruction is intentionally best-effort until
 * OpenClaw exposes a first-class provider-call lifecycle hook with a stable
 * call id, request, response, usage, and timing in one contract.
 */
import {
  assistantMessage,
  captureHistory,
  buildReplayLlmRequest,
  buildReplayLlmResponse,
  extractTextBlocks,
  extractToolCalls,
  outputToolCalls,
  stringField,
  type ReplayOutput,
} from './messages.js';
import type {
  PluginHookAgentContext,
  PluginHookAgentEndEvent,
  PluginHookBeforeMessageWriteContext,
  PluginHookBeforeMessageWriteEvent,
  PluginHookLlmInputEvent,
  PluginHookLlmOutputEvent,
  PluginHookModelCallEndedEvent,
  PluginHookModelCallStartedEvent,
} from '../openclaw-hook-types.js';
import { createHmac, randomBytes } from 'node:crypto';
import { planSummary } from './attempt.js';
import type { JsonObject as JsonRecord } from 'nemo-relay-node/typed';
import { mapUsage } from './usage.js';
import { emitMark, isRecord, toJsonRecord } from './marks.js';
import {
  acceptsReplay,
  evictExpiredCorrelationRecords,
  queueCapturedEmit,
  invalidateTiming,
  dropWriteSequence,
  dropTurn,
  ensureSession,
  insertBoundedRecord,
  existingHookOwner,
  type LlmInputRecord,
  type ModelCallRecord,
  type PendingLlmOutputRecord,
  type ReplayTurn,
  type SessionManager,
  type SessionState,
} from './session.js';
import { llmKey, modelTimingKey, modelTimingLlmKey, nowMicros, startMicrosFromDuration } from './correlation.js';

/**
 * Store one OpenClaw llm_input snapshot and replay it immediately if the matching
 * llm_output arrived first.
 */
export function recordLlmInput(
  manager: SessionManager,
  event: PluginHookLlmInputEvent,
  ctx: PluginHookAgentContext,
): void {
  evictExpiredReplayRecords(manager);
  const observedAtMicros = nowMicros();
  const session = ensureSession(manager, {
    sessionId: event.sessionId,
    sessionKey: ctx.sessionKey,
    runId: event.runId,
    agentId: ctx.agentId,
    source: 'lazy_session',
    timestamp: observedAtMicros,
    observedAtMs: observedAtMicros / 1000,
  });
  if (!session) {
    return;
  }

  if (hasTrajectoryReplay(session, event.runId)) {
    return;
  }

  const key = llmKey(event);
  const input = createInputRecord(manager, session, event, observedAtMicros);
  const turn = replayTurn(manager, session, event.runId);
  if (!turn.input) {
    turn.input = input;
    if (!turn.pending.length) {
      turn.history = bounded(manager, appendPromptIfMissing([...input.historyMessages], input.prompt)
        .slice(-manager.config.correlation.maxRecordsPerKey), []);
    }
  }
  insertBoundedRecord(manager.state, manager.state.llmInputs, key, input, manager.config.correlation.maxRecordsPerKey);

  const pending = shiftOldest(
    manager.state.llmOutputsPendingInput,
    key,
    (record) => record.sessionOwnerKey === session.ownerKey,
  );
  if (!pending) {
    return;
  }

  removeRecord(manager.state.llmInputs, key, input);
  clearPendingTimer(pending);
  replayLlmOutput({
    manager,
    event: pending.event,
    input,
  });
}

/**
 * Replay one llm_output event or hold it briefly for a late llm_input snapshot.
 *
 * The grace window keeps traces accurate for out-of-order hooks without blocking
 * the OpenClaw process or keeping Node alive.
 */
export function recordLlmOutput(
  manager: SessionManager,
  event: PluginHookLlmOutputEvent,
  ctx: PluginHookAgentContext,
): void {
  evictExpiredReplayRecords(manager);
  const observedAtMicros = nowMicros();
  const session = ensureSession(manager, {
    sessionId: event.sessionId,
    sessionKey: ctx.sessionKey,
    runId: event.runId,
    agentId: ctx.agentId,
    source: 'lazy_session',
    timestamp: observedAtMicros,
    observedAtMs: observedAtMicros / 1000,
  });
  if (!session) {
    return;
  }

  // Some providers populate only the final assistant message.
  if (!event.assistantTexts.some(Boolean) &&
      isRecord(event.lastAssistant) && event.lastAssistant.role === 'assistant') {
    event = { ...event, assistantTexts: extractTextBlocks(event.lastAssistant) };
  }
  const capture = manager.config.capture;
  const calls = outputToolCalls(event);
  const usage = mapUsage(event.usage);
  // Keep only the fields consumed by replay, including during the grace timer.
  const projected: PendingLlmOutputRecord['event'] = {
    runId: event.runId, sessionId: event.sessionId, model: event.model, provider: event.provider,
    // Correlate on presence even when text is disabled or exceeds the payload limit.
    hasText: event.assistantTexts.some(Boolean),
    hasTools: calls.length > 0,
    assistantTexts: capture.includeResponses ? bounded(manager, [...event.assistantTexts], []) : event.assistantTexts.slice(0, 1024).map(() => ''),
    assistantToolCalls: bounded(manager, assistantMessage([], calls, capture).tool_calls ?? [], []),
    ...(event.harnessId ? { harnessId: event.harnessId } : {}),
    ...(event.resolvedRef ? { resolvedRef: event.resolvedRef } : {}),
    ...(usage === undefined ? {} : { usage }),
  };
  const key = llmKey(projected);
  if (hasTrajectoryReplay(session, event.runId)) {
    shiftOldest(manager.state.llmInputs, key, (record) => record.sessionOwnerKey === session.ownerKey);
    return;
  }

  const input = shiftOldest(manager.state.llmInputs, key, (record) => record.sessionOwnerKey === session.ownerKey);
  if (input) {
    replayLlmOutput({
      manager,
      event: projected,
      input,
    });
    return;
  }

  const pending: PendingLlmOutputRecord = {
    sessionOwnerKey: session.ownerKey,
    sessionId: event.sessionId,
    runId: event.runId,
    provider: event.provider,
    model: event.model,
    event: projected,
    observedAtMs: observedAtMicros / 1000,
  };
  // A long grace period must not retain a private response beyond its TTL
  // when the host sends no more events. Expiry never triggers placeholder replay.
  const { llmOutputGraceMs, recordTtlMs } = manager.config.correlation;
  pending.timer = recordTtlMs < llmOutputGraceMs
    ? setTimeout(() => removeRecord(manager.state.llmOutputsPendingInput, key, pending), recordTtlMs)
    : setTimeout(() => replayExpiredPendingOutput(manager, key, pending), llmOutputGraceMs);
  pending.timer.unref?.();
  insertPendingOutput(manager, key, pending);
}

/**
 * Capture assistant message writes as a higher-fidelity fallback for LLM outputs.
 *
 * Some OpenClaw paths expose the clearest assistant text, tool calls, and usage
 * during message persistence rather than through llm_output.
 */
export function recordBeforeMessageWrite(
  manager: SessionManager,
  event: PluginHookBeforeMessageWriteEvent,
  ctx: PluginHookBeforeMessageWriteContext,
): void {
  evictExpiredReplayRecords(manager);
  const session = existingSessionForMessageWrite(manager, event, ctx);
  if (!session) {
    return;
  }

  const message = isRecord(event.message) ? event.message : undefined;
  if (!message || typeof message.role !== 'string') {
    return;
  }
  // Writes have no run ID. Only a unique matching provider call can
  // disambiguate overlapping runs on the same session.
  const runs = Array.from(session.replay.turns.keys()).filter(
    (key) => session.replay.competesForWrite(key),
  );
  // An unfinished timing still competes after expiry or an empty agent_end.
  // Its owner can prevent a misroute even when it cannot accept writes.
  if (message.role === 'assistant') {
    const candidates = new Set(runs);
    const provider = stringField(message, 'provider');
    const model = stringField(message, 'model');
    for (const records of manager.state.modelTimingsByLlmKey.values()) {
      const first = records[0];
      if (first?.sessionOwnerKey !== session.ownerKey || first.provider !== provider || first.model !== model ||
          session.replay.phase(first.runId) === 'completed' || candidates.has(first.runId)) continue;
      if (records.some(record => !record.retired && !record.consumed && record.outcome === 'completed')) {
        candidates.add(first.runId);
        runs.push(first.runId);
      }
    }
  }
  // Evicting an unconsumed completion cannot make a competing run unique.
  let timingGap = false;
  if (message.role === 'assistant' && session.timingGaps) {
    const now = nowMicros() / 1000;
    timingGap = (session.incompleteTimingsUntil ?? 0) > now;
    for (const gap of session.timingGaps.values()) {
      if (gap.provider === message.provider && gap.model === message.model &&
          session.replay.phase(gap.runId) !== 'completed') {
        timingGap = true;
      }
    }
  }
  const eligible = runs.length < 2 ? runs : runs.filter((runId) => {
    if (message.role === 'tool' || message.role === 'toolResult') {
      const id = stringField(message, 'tool_call_id') ?? stringField(message, 'toolCallId');
      return id && session.replay.turns.get(runId)?.history.some((entry) =>
        isRecord(entry) && entry.role === 'assistant' && extractToolCalls(entry).some((call) =>
          isRecord(call) && (stringField(call, 'call_id') ?? stringField(call, 'id') ??
            stringField(call, 'tool_call_id') ?? stringField(call, 'toolCallId')) === id));
    }
    return runId !== null && (manager.state.modelTimingsByLlmKey.get(modelTimingLlmKey({
      sessionId: session.ownerKey, runId,
      provider: stringField(message, 'provider') ?? '',
      model: stringField(message, 'model') ?? '',
    })) ?? []).some((record) => !record.retired && !record.consumed && record.outcome === 'completed');
  });
  // A skipped assistant write leaves an unknown hole in every possible
  // owner's FIFO. Later writes cannot safely consume those calls in order.
  // Keep identity evidence for one additional TTL without the expired payload.
  const expiredCompetitor = message.role === 'assistant' && runs.length <= 1 &&
    Array.from(session.expiredTurns ?? []).some(([id, until]) => id !== runs[0] &&
      session.replay.competesForWrite(id) && until >= nowMicros() / 1000);
  const ambiguous = timingGap || expiredCompetitor || (runs.length > 1 && eligible.length !== 1);
  if (ambiguous && message.role === 'assistant') {
    for (const id of runs) {
      const candidate = session.replay.turns.get(id);
      if (candidate) candidate.fifoIncomplete = true;
    }
  }
  const key = eligible[0] ?? null;
  const phase = session.replay.phase(key);
  if (ambiguous || (message.role === 'assistant' && session.replay.turns.get(key)?.fifoIncomplete) ||
      phase === 'finalizing' || (key !== null && phase === 'recoverable')) {
    manager.state.counters.ambiguousCalls += 1;
    manager.state.counters.skippedEvents += 1;
    return;
  }
  const turn = replayTurn(manager, session, key);
  if (session.pendingRootOpen) session.deferredAtMs = turn.observedAtMs;

  if (message.role === 'assistant') {
    const provider = stringField(message, 'provider');
    const model = stringField(message, 'model');
    const texts = extractTextBlocks(message);
    const assistantTexts = manager.config.capture.includeResponses ? bounded(manager, texts, []) : [];
    const calls = extractToolCalls(message);
    const assistantToolCalls = bounded(manager,
      assistantMessage([], calls, manager.config.capture).tool_calls ?? [], []);
    const usage = mapUsage(message.usage);
    if (provider && model && (texts.length > 0 || calls.length > 0 || usage !== undefined)) {
      turn.pending.push({
        provider,
        model,
        assistantTexts,
        assistantToolCalls,
        hasTools: calls.length > 0,
        hasText: texts.some(Boolean),
        historyMessages: [...turn.history],
        observedAtMs: nowMicros() / 1000,
        ...(usage === undefined ? {} : { usage }),
      });
      while (turn.pending.length > manager.config.correlation.maxRecordsPerKey) {
        manager.state.counters.capacityDrops += 1;
        dropWriteSequence(manager.state, session, key, turn);
      }
    }
  }

  turn.history.push(...bounded(manager, captureHistory([message], manager.config.capture), []));
  while (turn.history.length > manager.config.correlation.maxRecordsPerKey) turn.history.shift();
  while (JSON.stringify(turn.history).length > 65536) {
    manager.state.counters.skippedEvents += 1;
    manager.state.counters.capacityDrops += 1;
    turn.history.shift();
  }
}

/** Record the start of a provider call when OpenClaw supplies a model call id. */
export function recordModelCallStarted(
  manager: SessionManager,
  event: PluginHookModelCallStartedEvent,
  ctx: PluginHookAgentContext,
): void {
  evictExpiredReplayRecords(manager);
  const nowMs = nowMicros() / 1000;
  const session = ensureSession(manager, {
    sessionId: event.sessionId ?? ctx.sessionId,
    sessionKey: event.sessionKey ?? ctx.sessionKey,
    runId: event.runId,
    agentId: ctx.agentId,
    source: 'lazy_session',
    timestamp: nowMs * 1000,
    observedAtMs: nowMs,
  });
  if (!session) {
    return;
  }

  if (findModelCall(manager, session, event)) return;
  insertBoundedRecord(
    manager.state,
    manager.state.modelCallsByCallId,
    modelTimingKey(event),
    {
      sessionOwnerKey: session.ownerKey,
      sessionId: session.sessionId,
      runId: event.runId,
      callId: event.callId,
      provider: event.provider,
      model: event.model,
      consumed: false,
      observedAtMs: nowMs,
      startedAtMs: nowMs,
      ...(event.api === undefined ? {} : { api: event.api }),
      ...(event.transport === undefined ? {} : { transport: event.transport }),
    },
    manager.config.correlation.maxRecordsPerKey,
  );
}

/** Record provider-call timing and byte counters for later LLM span correlation. */
export function recordModelCallEnded(
  manager: SessionManager,
  event: PluginHookModelCallEndedEvent,
  ctx: PluginHookAgentContext,
): void {
  evictExpiredReplayRecords(manager);
  const nowMs = nowMicros() / 1000;
  const startMicros = startMicrosFromDuration(nowMs * 1000, event.durationMs) ?? nowMs * 1000;
  const session = ensureSession(manager, {
    sessionId: event.sessionId ?? ctx.sessionId,
    sessionKey: event.sessionKey ?? ctx.sessionKey,
    runId: event.runId,
    agentId: ctx.agentId,
    source: 'lazy_session',
    timestamp: startMicros,
    observedAtMs: nowMs,
  });
  if (!session) {
    return;
  }

  const byCallKey = modelTimingKey(event);
  const existing = findModelCall(manager, session, event);
  if (existing?.endedAtMs !== undefined) return;
  const record =
    existing ??
    ({
      sessionOwnerKey: session.ownerKey,
      sessionId: session.sessionId,
      runId: event.runId,
      callId: event.callId,
      provider: event.provider,
      model: event.model,
      consumed: false,
      observedAtMs: nowMs,
    } satisfies ModelCallRecord);

  applyModelCallEnd(record, event, nowMs);
  const turn = session.replay.turns.get(event.runId);
  if (turn?.finalization && event.outcome === 'completed') turn.finalization.bind(turn, record);
  // A timing alone must never evict a buffered request, write or receipt.
  // At capacity the timing index still participates in write routing.
  if (event.outcome === 'completed' && session.replay.acceptsTiming(event.runId)) {
    replayTurn(manager, session, event.runId);
  }
  if (!existing) {
    insertBoundedRecord(
      manager.state,
      manager.state.modelCallsByCallId,
      byCallKey,
      record,
      manager.config.correlation.maxRecordsPerKey,
    );
  }
  insertBoundedRecord(
    manager.state,
    manager.state.modelTimingsByLlmKey,
    modelTimingLlmKey({
      sessionId: session.ownerKey,
      runId: event.runId,
      provider: event.provider,
      model: event.model,
    }),
    record,
    manager.config.correlation.maxRecordsPerKey,
    dropped => invalidateTiming(manager.state, dropped, nowMicros() / 1000, manager.config.correlation.recordTtlMs),
  );
}

/** Flush pending llm_output records for a session before the root span closes. */
export function replayPendingLlmOutputsForSession(
  manager: SessionManager,
  session: SessionState,
  options: { allowPlaceholderRequest: boolean },
): void {
  if (!options.allowPlaceholderRequest) {
    return;
  }
  evictExpiredReplayRecords(manager);
  for (const [key, records] of [...manager.state.llmOutputsPendingInput]) {
    const remaining: PendingLlmOutputRecord[] = [];
    for (const record of records) {
      if (record.sessionOwnerKey !== session.ownerKey) {
        remaining.push(record);
        continue;
      }
      clearPendingTimer(record);
      if (hasTrajectoryReplay(session, record.runId)) {
        continue;
      }
      replayLlmOutput({
        manager,
        event: record.event,
        input: placeholderInputRecord(record),
      });
    }
    if (remaining.length === 0) {
      manager.state.llmOutputsPendingInput.delete(key);
    } else {
      manager.state.llmOutputsPendingInput.set(key, remaining);
    }
  }
}

/**
 * Reconstruct final-run LLM spans from agent_end/message-write data when direct
 * llm_output replay did not already produce the trajectory.
 */
export function replayAgentEndMessages(
  manager: SessionManager,
  event: PluginHookAgentEndEvent,
  ctx: PluginHookAgentContext,
  session: SessionState,
): JsonRecord | undefined {
  if (session.replay.turns.size) evictExpiredReplayRecords(manager);
  const runId = event.runId ?? ctx.runId;
  const runKey = runId ?? null;
  if (hasTrajectoryReplay(session, runId)) return undefined;

  const turn = session.replay.turns.get(runKey);
  const messages = (session.turnHistoryIncomplete || session.expiredTurns?.has(runKey)) && !turn?.input
    ? [] : currentRunAgentMessages(turn?.input, event.messages);
  const finalOutput = finalOutputFromAgentEnd(messages, event, runId, manager, session);
  if (!turn?.finalization) return finalOutput;

  // Bind available timings before the shared correlation index can expire.
  // Later timings can still fill gaps while the child waits for its root.
  const job = turn.finalization;
  const models = new Set<string>();
  for (const write of turn.pending) {
    const key = modelTimingLlmKey({ sessionId: session.ownerKey, runId, provider: write.provider, model: write.model });
    if (models.has(key)) continue;
    models.add(key);
    for (const timing of availableWriteTimings(manager, session, runId, write)) job.bind(turn, timing);
  }
  const finish = () => {
    if (session.replay.turns.get(runKey)?.finalization !== job) return;
    replayAssistantMessageWrites(manager, session, runId, turn);
    const answer = turn.deferredAnswer;
    // An untimed copy is not evidence of delivery. Only a successful
    // emission replaces the saved summary. Never borrow a tool timing.
    if (answer && turn.delivery !== 'answer' && turn.pending.every(write =>
        !write.hasTools && write.provider === answer.event.provider && write.model === answer.event.model)) {
      emitAttempt(manager, session, turn, runKey, {
        source: 'openclaw.llm_output', ...answer, timing: selectTimingCandidate(manager, session, answer.event),
      });
    }
    session.replay.finish(runKey, turn);
  };
  const discard = () => session.replay.finish(runKey, turn);
  if (!queueCapturedEmit(manager, session, 'agent_end', finish, discard)) finish();
  return finalOutput;
}

/** Emit diagnostic marks for provider-call timing records that could not pair to an LLM span. */
export function emitUnpairedModelCallTimingMarks(manager: SessionManager, session: SessionState): void {
  for (const records of manager.state.modelCallsByCallId.values()) {
    for (const record of records) {
      if (record.sessionOwnerKey !== session.ownerKey || record.consumed || record.endedAtMs !== undefined) {
        continue;
      }
      emitModelTimingMark(manager, session, 'openclaw.model_call_timing_unpaired', record);
      record.consumed = true;
    }
  }

  const unpairedEnded: ModelCallRecord[] = [];
  for (const records of manager.state.modelTimingsByLlmKey.values()) {
    for (const record of records) {
      if (record.sessionOwnerKey !== session.ownerKey || record.consumed) {
        continue;
      }
      if (record.outcome === 'error') {
        emitModelTimingMark(manager, session, 'openclaw.model_call_failed', record);
      } else {
        unpairedEnded.push(record);
      }
      record.consumed = true;
    }
  }
  if (unpairedEnded.length === 1) {
    const [record] = unpairedEnded;
    if (record) {
      emitModelTimingMark(manager, session, 'openclaw.model_call_timing_unpaired', record);
    }
  } else if (unpairedEnded.length > 1) {
    emitModelTimingSummaryMark(manager, session, unpairedEnded);
  }
}

/** Replay an output whose matching input never arrived before the grace timeout. */
function replayExpiredPendingOutput(manager: SessionManager, key: string, record: PendingLlmOutputRecord): void {
  try {
    evictExpiredReplayRecords(manager);
    if (!removeRecord(manager.state.llmOutputsPendingInput, key, record)) {
      return;
    }
    const session = manager.state.sessions.get(record.sessionOwnerKey);
    if (!session) {
      manager.state.counters.skippedEvents += 1;
      return;
    }
    if (hasTrajectoryReplay(session, record.runId)) {
      return;
    }
    replayLlmOutput({
      manager,
      event: record.event,
      input: placeholderInputRecord(record),
    });
  } catch {
    manager.state.counters.replayErrors += 1;
    manager.logBoundedWarn(
      'llm_grace_timer_failed',
      'nemo-relay failed to replay pending llm_output after grace timer',
    );
  }
}

/** Resolve a direct summary against transcript writes before attempting delivery. */
function replayLlmOutput(params: {
  manager: SessionManager;
  event: ReplayOutput;
  input: LlmInputRecord;
}): void {
  const { manager } = params;
  let { event, input } = params;
  const owner = manager.state.sessions.get(input.sessionOwnerKey);
  if (!owner) return;
  if (!owner.replay.acceptsOutput(event.runId, event.hasTools ?? Boolean(event.assistantToolCalls?.length))) return;
  if (owner.pendingRootOpen) {
    manager.emitCapturedUnderSession('llm_output', owner, () => {
      if (!hasTrajectoryReplay(owner, event.runId)) replayLlmOutput(params);
    });
    return;
  }
  const turn = replayTurn(manager, owner, event.runId);
  let adoptedWrite: ReplayTurn['pending'][number] | undefined;
  if (turn.pending.length) {
    const plan = planSummary(turn, event, attemptTimings(manager, owner, event.runId, event));
    const replayWrites = () => replayAssistantMessageWrites(manager, owner, event.runId, turn);
    switch (plan.kind) {
      case 'direct':
        break;
      case 'adopt': {
        const { write } = plan;
        if (plan.replayEarlier) {
          replayWrites();
          if (!turn.pending.includes(write) || availableWriteTimings(manager, owner, event.runId, event).length) return;
          input = { ...input, prompt: '', historyMessages: write.historyMessages };
        }
        adoptedWrite = write;
        event = {
          ...event, assistantTexts: write.assistantTexts, assistantToolCalls: write.assistantToolCalls,
          hasTools: write.hasTools, usage: event.usage ?? write.usage,
        };
        break;
      }
      case 'transcript':
        if (plan.last) {
          plan.last.provenance = {
            ...(event.resolvedRef ? { resolvedRef: event.resolvedRef } : {}),
            ...(event.harnessId ? { harnessId: event.harnessId } : {}),
          };
        }
        replayWrites();
        return;
      case 'after-writes':
        if (plan.toolLoop) input = { ...input, prompt: '', historyMessages: [...turn.history] };
        replayWrites();
        if (plan.waitForEnd || plan.writes.some(w => turn.pending.includes(w))) {
          turn.deferredAnswer = { event, input };
          return;
        }
        break;
    }
  }
  const timing = selectTimingCandidate(manager, owner, event);
  emitAttempt(manager, owner, turn, event.runId, {
    source: 'openclaw.llm_output', event, input, timing, write: adoptedWrite,
  });
}

type ModelAttempt = {
  source: 'openclaw.llm_output' | 'openclaw.before_message_write';
  input: LlmInputRecord;
  event: ReplayOutput;
  timing?: ModelCallRecord | undefined;
  write?: ReplayTurn['pending'][number] | undefined;
};

/** The sole commit point for either hook path. Until the native end call
 * succeeds, the timing and transcript write are still available for retry. */
function emitAttempt(
  manager: SessionManager, session: SessionState, turn: ReplayTurn, key: string | null,
  { source, event, input, timing, write }: ModelAttempt,
): boolean {
  const endMicros = timing?.endedAtMs === undefined ? nowMicros() : Math.round(timing.endedAtMs * 1000);
  const observedStartMicros = Math.min(Math.round(input.observedAtMs * 1000), endMicros);
  const startMicros =
    timing?.startedAtMs === undefined
      ? (startMicrosFromDuration(endMicros, timing?.durationMs) ?? observedStartMicros)
      : Math.min(Math.round(timing.startedAtMs * 1000), endMicros);
  const request = buildReplayLlmRequest(input, event, manager.config, source);
  const response = buildReplayLlmResponse(event, timing, manager.config);
  const metadata = toJsonRecord({
    source,
    runId: event.runId,
    sessionId: session.sessionId,
    sessionKey: session.sessionKey,
    agentId: session.agentId,
    provider: event.provider,
    model: event.model,
    callId: timing?.callId,
    correlation: source === 'openclaw.before_message_write' ? 'fifo_model_call_timing' : undefined,
  });

  const endMetadata = toJsonRecord({
    ...metadata,
    ...modelCallStatusMetadata(timing),
    assistantTextsCount: event.assistantTexts.length,
    resolvedRef: event.resolvedRef,
    harnessId: event.harnessId,
    durationMs: timing?.durationMs,
    outcome: timing?.outcome,
    errorCategory: timing?.errorCategory,
    failureKind: timing?.failureKind,
    timeToFirstByteMs: timing?.timeToFirstByteMs,
    requestPayloadBytes: timing?.requestPayloadBytes,
    responseStreamBytes: timing?.responseStreamBytes,
    upstreamRequestIdHash: timing?.upstreamRequestIdHash,
  });

  let delivered = false;
  manager.emitCapturedUnderSession('llm_output', session, () => {
    const handle = manager.nf.llmCall(
      event.provider,
      request,
      session.rootHandle,
      null,
      null,
      metadata,
      event.model,
      startMicros,
    );
    manager.nf.llmCallEnd(handle, response, null, endMetadata, endMicros);
    if (timing) timing.consumed = true;
    manager.state.counters.llmSpansReplayed += 1;
    const hasTools = event.hasTools ?? Boolean(event.assistantToolCalls?.length);
    session.replay.delivered(key, turn, hasTools);
    const copy = write ?? turn.pending.find(w => w.provider === event.provider &&
      w.model === event.model && w.hasTools === hasTools);
    if (copy) {
      turn.pending.splice(turn.pending.indexOf(copy), 1);
    } else {
      turn.unmatchedDirect.push({ provider: event.provider, model: event.model, timed: Boolean(timing), hasTools });
      if (turn.unmatchedDirect.length > manager.config.correlation.maxRecordsPerKey) turn.unmatchedDirect.shift();
    }
    delivered = true;
  });
  return delivered;
}

/**
 * End metadata that marks a failed provider call as an error span.
 *
 * Uses OpenClaw's bounded failure kind or error category, never error text.
 * A completed call leaves the status to Relay, which defaults to OK.
 */
function modelCallStatusMetadata(timing: ModelCallRecord | undefined): JsonRecord {
  if (timing?.outcome !== 'error') {
    return {};
  }
  const errorType = timing.failureKind ?? timing.errorCategory ?? '_OTHER';
  return {
    'otel.status_code': 'ERROR',
    'otel.status_description': errorType,
    'error.type': errorType,
  };
}

/** Replay assistant message-write records as ordered LLM spans using FIFO timing candidates. */
function replayAssistantMessageWrites(
  manager: SessionManager,
  session: SessionState,
  turnId: string | undefined,
  turn: ReplayTurn,
): void {
  // Reconcile late transcript copies before pairing remaining writes FIFO.
  // A summary without a call ID cannot claim a timing. Leave unmatched
  // timings available for diagnostics, including when a tool preceded it.
  for (const receipt of [...turn.unmatchedDirect]) {
    const { provider, model, hasTools } = receipt;
    const writes = turn.pending.filter((write) => write.provider === provider && write.model === model);
    const matching = writes.filter((write) => write.hasTools === hasTools);
    const copy = matching[0];
    if (!copy) continue;
    if (receipt.timed) {
      // A new timing may represent another attempt on the same model.
      const timings = availableWriteTimings(manager, session, turnId, receipt);
      if (timings.length >= writes.length) continue;
    } else if (matching.length !== 1) {
      continue;
    }
    turn.pending.splice(turn.pending.indexOf(copy), 1);
    turn.unmatchedDirect.splice(turn.unmatchedDirect.indexOf(receipt), 1);
  }
  for (const record of [...turn.pending]) {
    const timing = availableWriteTimings(manager, session, turnId, record)[0];
    if (!timing) continue;
    const runId = timing.runId || turnId || session.sessionId;
    // Native failures leave this write and its timing available for retry.
    const delivered = emitAttempt(manager, session, turn, turnId ?? null, {
      write: record,
      event: {
        runId,
        sessionId: session.sessionId,
        provider: record.provider,
        model: record.model,
        ...record.provenance,
        assistantTexts: record.assistantTexts,
        assistantToolCalls: record.assistantToolCalls,
        hasTools: record.hasTools,
        usage: record.usage,
      },
      input: {
        sessionOwnerKey: session.ownerKey,
        sessionId: session.sessionId,
        runId,
        provider: record.provider,
        model: record.model,
        prompt: '',
        systemPrompt: turn.input?.systemPrompt,
        historyMessages: record.historyMessages,
        imagesCount: turn.input?.imagesCount ?? 0,
        observedAtMs: record.observedAtMs,
        placeholderRequest: true,
      },
      timing,
      source: 'openclaw.before_message_write',
    });
    if (!delivered) break;
  }
}

// Finalization owns accepted timings. The shared index supplies any late arrivals.
function attemptTimings(
  manager: SessionManager, session: SessionState, runId: string | undefined,
  { provider, model }: { provider: string; model: string },
): ModelCallRecord[] {
  const key = modelTimingLlmKey({ sessionId: session.ownerKey, runId, provider, model });
  const indexed = manager.state.modelTimingsByLlmKey.get(key) ?? [];
  const job = session.replay.turns.get(runId ?? null)?.finalization;
  return job ? job.candidates(provider, model, indexed) : indexed;
}

// A write claims its timing only after successful emission.
function availableWriteTimings(
  manager: SessionManager,
  session: SessionState,
  runId: string | undefined,
  input: { provider: string; model: string },
): ModelCallRecord[] {
  return attemptTimings(manager, session, runId, input).filter(
    (record) => record.sessionOwnerKey === session.ownerKey && !record.retired && !record.consumed && record.outcome !== 'error',
  );
}

/** Select a timing candidate only when the public hook data makes it unambiguous. */
function selectTimingCandidate(
  manager: SessionManager,
  session: SessionState,
  event: ReplayOutput,
): ModelCallRecord | undefined {
  const candidates = attemptTimings(manager, session, event.runId, event).filter(
    (record) => record.sessionOwnerKey === session.ownerKey && !record.retired && !record.consumed,
  );
  const completed = candidates.filter((record) => record.outcome === 'completed');
  if (completed.length === 1) {
    return completed[0];
  }
  if (candidates.length === 1) {
    const candidate = candidates[0];
    if (!candidate) {
      return undefined;
    }
    return candidate;
  }
  if (candidates.length > 1) {
    const shouldEmit = candidates.some((candidate) => candidate.ambiguous !== true);
    for (const candidate of candidates) {
      candidate.ambiguous = true;
    }
    if (shouldEmit) {
      manager.state.counters.ambiguousCalls += 1;
      emitModelTimingAmbiguousMark(manager, session, event, candidates.length);
    }
  }
  return undefined;
}

/** Mark a timing match as ambiguous instead of attaching possibly wrong latency. */
function emitModelTimingAmbiguousMark(
  manager: SessionManager,
  session: SessionState,
  event: ReplayOutput,
  candidateCount: number,
): void {
  manager.emitCapturedUnderSession('model_call_timing_ambiguous', session, () => {
    emitMark({
      nf: manager.nf,
      state: manager.state,
      session,
      name: 'openclaw.model_call_timing_ambiguous',
      data: toJsonRecord({
        runId: event.runId,
        sessionId: event.sessionId,
        provider: event.provider,
        model: event.model,
        candidateCount,
      }),
    });
  });
}

/** Emit one unpaired timing diagnostic mark. */
function emitModelTimingMark(
  manager: SessionManager,
  session: SessionState,
  name: string,
  record: ModelCallRecord,
): void {
  manager.emitCapturedUnderSession(name, session, () => {
    emitMark({
      nf: manager.nf,
      state: manager.state,
      session,
      name,
      data: toJsonRecord({
        runId: record.runId,
        callId: record.callId,
        provider: record.provider,
        model: record.model,
        api: record.api,
        transport: record.transport,
        durationMs: record.durationMs,
        outcome: record.outcome,
        errorCategory: record.errorCategory,
        failureKind: record.failureKind,
        requestPayloadBytes: record.requestPayloadBytes,
        responseStreamBytes: record.responseStreamBytes,
        timeToFirstByteMs: record.timeToFirstByteMs,
        upstreamRequestIdHash: record.upstreamRequestIdHash,
        ambiguous: record.ambiguous,
      }),
    });
  });
}

/** Emit a compact summary when multiple timing records cannot be paired safely. */
function emitModelTimingSummaryMark(manager: SessionManager, session: SessionState, records: ModelCallRecord[]): void {
  manager.emitCapturedUnderSession('model_call_timing_unmatched', session, () => {
    emitMark({
      nf: manager.nf,
      state: manager.state,
      session,
      name: 'openclaw.model_call_timing_unmatched',
      data: toJsonRecord({
        count: records.length,
        sampleCallIds: records.slice(0, 5).map((record) => record.callId),
      }),
    });
  });
}

// Compare compacted transcripts without storing disabled prompt text or
// a reusable digest that could be matched against a prompt dictionary.
const promptKey = randomBytes(32);
function promptTag(text: string): string {
  return createHmac('sha256', promptKey).update(text).digest('hex');
}

/** Convert an OpenClaw llm_input event into the buffered request record. */
function createInputRecord(
  manager: SessionManager,
  session: SessionState,
  event: PluginHookLlmInputEvent,
  observedAtMicros: number,
): LlmInputRecord {
  const prompt = manager.config.capture.includePrompts ? bounded(manager, event.prompt, '') : '';
  return {
    sessionOwnerKey: session.ownerKey,
    sessionId: event.sessionId,
    runId: event.runId,
    provider: event.provider,
    model: event.model,
    prompt,
    historyLength: event.historyMessages.length,
    ...(!prompt && event.prompt && event.historyMessages.length
      ? { promptTag: promptTag(event.prompt) } : {}),
    historyMessages: bounded(manager, captureHistory(
      event.historyMessages.slice(-manager.config.correlation.maxRecordsPerKey), manager.config.capture,
    ), []),
    imagesCount: event.imagesCount,
    observedAtMs: observedAtMicros / 1000,
    ...(manager.config.capture.includePrompts && event.systemPrompt
      ? { systemPrompt: bounded(manager, event.systemPrompt, '') } : {}),
  };
}

/** Resolve an existing session for before_message_write without creating a fake one. */
function existingSessionForMessageWrite(
  manager: SessionManager,
  event: PluginHookBeforeMessageWriteEvent,
  ctx: PluginHookBeforeMessageWriteContext,
): SessionState | undefined {
  const key = existingHookOwner(manager.state, {
    sessionKey: event.sessionKey ?? ctx.sessionKey,
  });
  if (key === undefined) {
    if (event.sessionKey ?? ctx.sessionKey) manager.state.counters.skippedEvents += 1;
    return undefined;
  }
  const session = manager.state.sessions.get(key);
  if (session && !acceptsReplay(session)) {
    manager.state.counters.skippedEvents += 1;
    return undefined;
  }
  const sessionKey = event.sessionKey ?? ctx.sessionKey;
  if (session && session.sessionKey === undefined && sessionKey !== undefined) {
    session.sessionKey = sessionKey;
  }
  return session;
}

/** Build a minimal request placeholder when only an llm_output hook is available. */
function placeholderInputRecord(record: PendingLlmOutputRecord): LlmInputRecord {
  return {
    sessionOwnerKey: record.sessionOwnerKey,
    sessionId: record.sessionId,
    runId: record.runId,
    provider: record.provider,
    model: record.model,
    prompt: '',
    historyMessages: [],
    imagesCount: 0,
    observedAtMs: nowMicros() / 1000,
    placeholderRequest: true,
  };
}

/** Append the current user prompt unless the history snapshot already ends with it. */
function appendPromptIfMissing(historyMessages: unknown[], prompt: string): unknown[] {
  if (!prompt) {
    return historyMessages;
  }
  const last = historyMessages.at(-1);
  if (isRecord(last) && last.role === 'user' && extractTextBlocks(last).join('\n') === prompt) {
    return historyMessages;
  }
  return [...historyMessages, { role: 'user', content: prompt }];
}

/** Return the last assistant text in a message trajectory. */
function lastAssistantText(messages: unknown[]): string | undefined {
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index];
    if (!isRecord(message)) continue;
    // Never use a previous turn's answer when this turn failed before replying.
    if (message.role === 'user') break;
    if (message.role !== 'assistant') continue;
    const text = extractTextBlocks(message).join('\n');
    if (text.trim().length > 0) {
      return text;
    }
  }
  return undefined;
}

/** Build the final root-span output from agent_end messages without using shutdown reasons. */
function finalOutputFromAgentEnd(
  messages: unknown[],
  event: PluginHookAgentEndEvent,
  runId: string | undefined,
  manager: SessionManager,
  session: SessionState,
): JsonRecord | undefined {
  const lastText = manager.config.capture.includeResponses ? lastAssistantText(messages) : undefined;
  if (lastText && lastText.length > 65536) {
    session.replay.replies.reject(runId ?? null);
    manager.state.counters.oversizedPayloads += 1;
    manager.state.counters.skippedEvents += 1;
  }
  if (lastText && lastText.length <= 65536) {
    return toJsonRecord({
      content: lastText,
      source: 'openclaw.agent_end',
      runId,
      success: event.success,
    });
  }
  if (event.error) {
    return toJsonRecord({
      source: 'openclaw.agent_end',
      runId,
      success: event.success,
      hasError: true,
    });
  }
  return undefined;
}

/** Report whether this run already has a replayed LLM trajectory. */
function hasTrajectoryReplay(session: SessionState, runId?: string): boolean {
  return session.replay.phase(runId ?? null) === 'completed';
}

/** A single bounded owner for the input snapshot and both output paths. */
function replayTurn(manager: SessionManager, session: SessionState, key: string | null): ReplayTurn {
  const now = nowMicros() / 1000;
  const turn = session.replay.acquire(key, () => ({
    unmatchedDirect: [], history: [], pending: [], observedAtMs: now,
  }), oldest => {
    manager.state.counters.capacityDrops += 1;
    session.turnHistoryIncomplete = true;
    dropTurn(manager.state, session, oldest, now + manager.config.correlation.recordTtlMs);
  });
  turn.observedAtMs = now;
  return turn;
}

// Discard oversize projections intact. Truncation can split a redaction match.
function bounded<T>(manager: SessionManager, value: T, empty: T): T {
  if (JSON.stringify(value).length <= 65536) return value;
  manager.state.counters.skippedEvents += 1;
  manager.state.counters.oversizedPayloads += 1;
  return empty;
}

/** Trim agent_end messages to only the current run's trajectory when a snapshot exists. */
function currentRunAgentMessages(inputSnapshot: LlmInputRecord | undefined, messages: unknown[]): unknown[] {
  const length = inputSnapshot?.historyLength ?? inputSnapshot?.historyMessages.length ?? 0;
  if (!inputSnapshot || length <= 0) {
    return messages;
  }
  if (length <= messages.length) {
    return messages.slice(length);
  }
  const promptIndex = findCurrentPromptIndex(messages, inputSnapshot);
  return promptIndex === undefined ? [] : messages.slice(promptIndex);
}

/** Find the current prompt in a full message transcript. */
function findCurrentPromptIndex(messages: unknown[], input: LlmInputRecord): number | undefined {
  if (!input.prompt && !input.promptTag) {
    return undefined;
  }
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index];
    if (!isRecord(message) || message.role !== 'user') {
      continue;
    }
    const text = extractTextBlocks(message).join('\n');
    if (input.promptTag ? promptTag(text) === input.promptTag : text === input.prompt) {
      return index;
    }
  }
  return undefined;
}

/** Copy model_call_ended details into a retained timing record. */
function applyModelCallEnd(record: ModelCallRecord, event: PluginHookModelCallEndedEvent, nowMs: number): void {
  record.observedAtMs = nowMs;
  record.endedAtMs = nowMs;
  record.durationMs = event.durationMs;
  record.outcome = event.outcome;
  record.api = event.api;
  record.transport = event.transport;
  record.errorCategory = event.errorCategory;
  record.failureKind = event.failureKind;
  record.requestPayloadBytes = event.requestPayloadBytes;
  record.responseStreamBytes = event.responseStreamBytes;
  record.timeToFirstByteMs = event.timeToFirstByteMs;
  record.upstreamRequestIdHash = event.upstreamRequestIdHash;
}

// A duplicate end or a late start must not create a second timing candidate.
function findModelCall(
  manager: SessionManager,
  session: SessionState,
  event: PluginHookModelCallStartedEvent,
): ModelCallRecord | undefined {
  return manager.state.modelCallsByCallId.get(modelTimingKey(event))?.find((record) =>
    record.sessionOwnerKey === session.ownerKey && record.provider === event.provider && record.model === event.model,
  ) ?? manager.state.modelTimingsByLlmKey.get(modelTimingLlmKey({
    sessionId: session.ownerKey, runId: event.runId, provider: event.provider, model: event.model,
  }))?.find((record) => record.callId === event.callId);
}

/** Insert a pending output and clear timers for any evicted records. */
function insertPendingOutput(manager: SessionManager, key: string, record: PendingLlmOutputRecord): void {
  insertBoundedRecord(
    manager.state, manager.state.llmOutputsPendingInput, key, record,
    manager.config.correlation.maxRecordsPerKey, clearPendingTimer,
  );
}

/** Remove and return the first record matching a predicate from a keyed map. */
function shiftOldest<T>(map: Map<string, T[]>, key: string, predicate: (record: T) => boolean): T | undefined {
  const records = map.get(key);
  if (!records) {
    return undefined;
  }
  const index = records.findIndex(predicate);
  if (index === -1) {
    return undefined;
  }
  const [record] = records.splice(index, 1);
  if (records.length === 0) {
    map.delete(key);
  }
  return record;
}

/** Remove a specific record object from a keyed map. */
function removeRecord<T>(map: Map<string, T[]>, key: string, record: T): boolean {
  const records = map.get(key);
  if (!records) {
    return false;
  }
  const index = records.indexOf(record);
  if (index === -1) {
    return false;
  }
  records.splice(index, 1);
  if (records.length === 0) {
    map.delete(key);
  }
  return true;
}

/** Clear the grace timer owned by a pending llm_output record. */
function clearPendingTimer(record: PendingLlmOutputRecord): void {
  if (record.timer) {
    clearTimeout(record.timer);
    record.timer = undefined;
  }
}

/** Evict stale replay state before accepting another hook event. */
function evictExpiredReplayRecords(manager: SessionManager): void {
  evictExpiredCorrelationRecords(manager.state, nowMicros() / 1000, manager.config.correlation.recordTtlMs);
}
