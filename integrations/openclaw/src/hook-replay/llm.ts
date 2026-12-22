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
  buildReplayLlmRequest,
  buildReplayLlmResponse,
  extractTextBlocks,
  extractToolCalls,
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
import type { JsonObject as JsonRecord } from 'nemo-relay-node/typed';
import { emitMark, isRecord, toJsonRecord, toJsonValue } from './marks.js';
import {
  evictExpiredCorrelationRecords,
  ensureSession,
  insertBoundedRecord,
  resolveSessionOwnerKey,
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
  });
  if (!session) {
    return;
  }

  if (hasTrajectoryReplay(session, event.runId)) {
    return;
  }

  const key = llmKey(event);
  const input = createInputRecord(session, event, observedAtMicros);
  const turn = replayTurn(session, event.runId, manager.config.correlation.maxRecordsPerKey);
  if (!turn.input) {
    turn.input = input;
    if (!turn.pending.length) {
      turn.history = appendPromptIfMissing([...input.historyMessages], input.prompt);
    }
  }
  insertBoundedRecord(manager.state.llmInputs, key, input, manager.config.correlation.maxRecordsPerKey);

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
    ctx: pending.ctx,
    input,
    timing: consumeTimingCandidate(manager, session, pending.event),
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
  });
  if (!session) {
    return;
  }

  // Some providers populate only the final assistant message.
  if (manager.config.capture.includeResponses && !event.assistantTexts.some(Boolean) &&
      isRecord(event.lastAssistant) && event.lastAssistant.role === 'assistant') {
    event = { ...event, assistantTexts: extractTextBlocks(event.lastAssistant) };
  }
  const key = llmKey(event);
  if (hasTrajectoryReplay(session, event.runId)) {
    shiftOldest(manager.state.llmInputs, key, (record) => record.sessionOwnerKey === session.ownerKey);
    return;
  }

  const input = shiftOldest(manager.state.llmInputs, key, (record) => record.sessionOwnerKey === session.ownerKey);
  if (input) {
    replayLlmOutput({
      manager,
      event,
      ctx,
      input,
      timing: consumeTimingCandidate(manager, session, event),
    });
    return;
  }

  const pending: PendingLlmOutputRecord = {
    sessionOwnerKey: session.ownerKey,
    sessionId: event.sessionId,
    runId: event.runId,
    provider: event.provider,
    model: event.model,
    event,
    ctx,
    observedAtMs: observedAtMicros / 1000,
  };
  pending.timer = setTimeout(
    () => replayExpiredPendingOutput(manager, key, pending),
    manager.config.correlation.llmOutputGraceMs,
  );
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
  const runs = Array.from(session.turns?.keys() ?? []);
  // A turn can expire before its latest provider completion. Include live
  // timings in the candidate set without retaining the expired payload.
  if (message.role === 'assistant') {
    const candidates = new Set(runs);
    const provider = stringField(message, 'provider');
    const model = stringField(message, 'model');
    for (const records of manager.state.modelTimingsByLlmKey.values()) {
      const first = records[0];
      if (first?.sessionOwnerKey !== session.ownerKey || first.provider !== provider || first.model !== model ||
          hasTrajectoryReplay(session, first.runId) || candidates.has(first.runId)) continue;
      if (records.some(record => !record.consumed && record.outcome === 'completed')) {
        candidates.add(first.runId);
        runs.push(first.runId);
      }
    }
  }
  const eligible = runs.length < 2 ? runs : runs.filter((runId) => {
    if (message.role === 'tool' || message.role === 'toolResult') {
      const id = stringField(message, 'tool_call_id') ?? stringField(message, 'toolCallId');
      return id && session.turns?.get(runId)?.history.some((entry) =>
        isRecord(entry) && entry.role === 'assistant' && extractToolCalls(entry).some((call) =>
          isRecord(call) && (stringField(call, 'call_id') ?? stringField(call, 'id') ??
            stringField(call, 'tool_call_id') ?? stringField(call, 'toolCallId')) === id));
    }
    return runId !== null && (manager.state.modelTimingsByLlmKey.get(modelTimingLlmKey({
      sessionId: session.ownerKey, runId,
      provider: stringField(message, 'provider') ?? '',
      model: stringField(message, 'model') ?? '',
    })) ?? []).some((record) => !record.consumed && record.outcome === 'completed');
  });
  if (runs.length > 1 && eligible.length !== 1) {
    manager.state.counters.skippedEvents += 1;
    return;
  }
  const key = eligible[0] ?? session.ownerKey;
  const turn = replayTurn(session, key, manager.config.correlation.maxRecordsPerKey);
  if (turn.directOutput) return;

  if (message.role === 'assistant') {
    const provider = stringField(message, 'provider');
    const model = stringField(message, 'model');
    const assistantTexts = extractTextBlocks(message);
    const assistantToolCalls = snapshotMessages(extractToolCalls(message));
    const usage = 'usage' in message ? toJsonValue(message.usage) : undefined;
    if (provider && model && (assistantTexts.length > 0 || assistantToolCalls.length > 0 || usage !== undefined)) {
      turn.pending.push({
        provider,
        model,
        assistantTexts,
        assistantToolCalls,
        historyMessages: [...turn.history],
        observedAtMs: nowMicros() / 1000,
        ...(usage === undefined ? {} : { usage }),
      });
      while (turn.pending.length > manager.config.correlation.maxRecordsPerKey) {
        turn.pending.shift();
      }
    }
  }

  turn.history.push(toJsonValue(message));
  while (turn.history.length > manager.config.correlation.maxRecordsPerKey) {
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
  });
  if (!session) {
    return;
  }

  insertBoundedRecord(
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
  const existing = latestUnendedRecord(manager.state.modelCallsByCallId.get(byCallKey), session);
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
  // A timing alone must never evict a buffered request, write or receipt.
  // At capacity the timing index still participates in write routing.
  if (((session.turns?.size ?? 0) < manager.config.correlation.maxRecordsPerKey ||
       session.turns?.has(session.ownerKey)) &&
      event.outcome === 'completed' && !session.turns?.has(event.runId)) {
    replayTurn(session, event.runId, manager.config.correlation.maxRecordsPerKey);
  }
  if (!existing) {
    insertBoundedRecord(
      manager.state.modelCallsByCallId,
      byCallKey,
      record,
      manager.config.correlation.maxRecordsPerKey,
    );
  }
  insertBoundedRecord(
    manager.state.modelTimingsByLlmKey,
    modelTimingLlmKey({
      sessionId: session.ownerKey,
      runId: event.runId,
      provider: event.provider,
      model: event.model,
    }),
    record,
    manager.config.correlation.maxRecordsPerKey,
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
        ctx: record.ctx,
        input: placeholderInputRecord(record),
        timing: consumeTimingCandidate(manager, session, record.event),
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
  const runId = event.runId ?? ctx.runId;
  const runKey = trajectoryRunKey(session, runId);
  if (hasTrajectoryReplay(session, runId)) return undefined;

  const key = session.turns?.has(runKey) ? runKey : session.ownerKey;
  const turn = session.turns?.get(key);
  const messages = currentRunAgentMessages(turn?.input, event.messages);
  const finalOutput = finalOutputFromAgentEnd(messages, event, runId, manager.config.capture.includeResponses);
  if (turn && (turn.directOutput || replayAssistantMessageWrites(manager, session, event, ctx, turn) > 0)) {
    markTrajectoryReplay(session, runKey, manager.config.correlation.maxRecordsPerKey);
  }
  session.turns?.delete(key);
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
      unpairedEnded.push(record);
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
      ctx: record.ctx,
      input: placeholderInputRecord(record),
      timing: consumeTimingCandidate(manager, session, record.event),
    });
  } catch (error) {
    manager.state.counters.replayErrors += 1;
    manager.logBoundedWarn(
      `llm_grace_timer_failed:${key}`,
      `nemo-relay failed to replay pending llm_output after grace timer`,
    );
  }
}

/** Emit the actual NeMo Relay LLM span from correlated request, output, and timing data. */
function replayLlmOutput(params: {
  manager: SessionManager;
  event: ReplayOutput;
  ctx: PluginHookAgentContext;
  input: LlmInputRecord;
  timing?: ModelCallRecord | undefined;
  source?: 'openclaw.llm_output' | 'openclaw.before_message_write' | undefined;
}): void {
  const { manager, event, ctx, input, timing, source = 'openclaw.llm_output' } = params;
  const endMicros = timing?.endedAtMs === undefined ? nowMicros() : Math.round(timing.endedAtMs * 1000);
  const observedStartMicros = Math.min(Math.round(input.observedAtMs * 1000), endMicros);
  const startMicros =
    timing?.startedAtMs === undefined
      ? (startMicrosFromDuration(endMicros, timing?.durationMs) ?? observedStartMicros)
      : Math.min(Math.round(timing.startedAtMs * 1000), endMicros);
  const session = ensureSession(manager, {
    sessionId: event.sessionId,
    sessionKey: ctx.sessionKey,
    runId: event.runId,
    agentId: ctx.agentId,
    source: 'lazy_session',
    timestamp: startMicros,
  });
  if (!session) {
    return;
  }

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
    manager.state.counters.llmSpansReplayed += 1;
  });
  if (source === 'openclaw.llm_output') {
    const turn = replayTurn(session, event.runId, manager.config.correlation.maxRecordsPerKey);
    turn.directOutput = true;
    turn.pending = [];
    turn.history = [];
  }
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
  event: PluginHookAgentEndEvent,
  ctx: PluginHookAgentContext,
  turn: ReplayTurn,
): number {
  let replayed = 0;
  for (const record of turn.pending) {
    const timing = consumeNextTimingCandidate(manager, session, {
      runId: event.runId ?? ctx.runId,
      provider: record.provider,
      model: record.model,
    });
    if (!timing) {
      continue;
    }

    const runId = timing.runId || event.runId || ctx.runId || session.sessionId;
    replayLlmOutput({
      manager,
      event: {
        runId,
        sessionId: session.sessionId,
        provider: record.provider,
        model: record.model,
        assistantTexts: record.assistantTexts,
        assistantToolCalls: record.assistantToolCalls,
        usage: record.usage,
      },
      ctx,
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
    replayed += 1;
  }

  return replayed;
}

/** Consume the next unpaired timing record for message-write trajectory replay. */
function consumeNextTimingCandidate(
  manager: SessionManager,
  session: SessionState,
  input: { runId?: string | undefined; provider: string; model: string },
): ModelCallRecord | undefined {
  const key = modelTimingLlmKey({
    sessionId: session.ownerKey,
    runId: input.runId,
    provider: input.provider,
    model: input.model,
  });
  const records = manager.state.modelTimingsByLlmKey.get(key) ?? [];
  const candidate = records.find((record) => record.sessionOwnerKey === session.ownerKey && !record.consumed);
  if (!candidate) {
    return undefined;
  }
  candidate.consumed = true;
  return candidate;
}

/** Consume a timing candidate only when the public hook data makes it unambiguous. */
function consumeTimingCandidate(
  manager: SessionManager,
  session: SessionState,
  event: PluginHookLlmOutputEvent,
): ModelCallRecord | undefined {
  const key = modelTimingLlmKey({
    sessionId: session.ownerKey,
    runId: event.runId,
    provider: event.provider,
    model: event.model,
  });
  const candidates = (manager.state.modelTimingsByLlmKey.get(key) ?? []).filter(
    (record) => record.sessionOwnerKey === session.ownerKey && !record.consumed,
  );
  if (candidates.length === 1) {
    const candidate = candidates[0];
    if (!candidate) {
      return undefined;
    }
    candidate.consumed = true;
    return candidate;
  }
  if (candidates.length > 1) {
    const shouldEmit = candidates.some((candidate) => candidate.ambiguous !== true);
    for (const candidate of candidates) {
      candidate.ambiguous = true;
    }
    if (shouldEmit) {
      emitModelTimingAmbiguousMark(manager, session, event, candidates.length);
    }
  }
  return undefined;
}

/** Mark a timing match as ambiguous instead of attaching possibly wrong latency. */
function emitModelTimingAmbiguousMark(
  manager: SessionManager,
  session: SessionState,
  event: PluginHookLlmOutputEvent,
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

/** Convert an OpenClaw llm_input event into the buffered request record. */
function createInputRecord(
  session: SessionState,
  event: PluginHookLlmInputEvent,
  observedAtMicros: number,
): LlmInputRecord {
  return {
    sessionOwnerKey: session.ownerKey,
    sessionId: event.sessionId,
    runId: event.runId,
    provider: event.provider,
    model: event.model,
    prompt: event.prompt,
    historyMessages: snapshotMessages(event.historyMessages),
    imagesCount: event.imagesCount,
    observedAtMs: observedAtMicros / 1000,
    ...(event.systemPrompt === undefined ? {} : { systemPrompt: event.systemPrompt }),
  };
}

/** Resolve an existing session for before_message_write without creating a fake one. */
function existingSessionForMessageWrite(
  manager: SessionManager,
  event: PluginHookBeforeMessageWriteEvent,
  ctx: PluginHookBeforeMessageWriteContext,
): SessionState | undefined {
  const key = resolveSessionOwnerKey(manager.state, {
    sessionKey: event.sessionKey ?? ctx.sessionKey,
  });
  if (key === undefined) {
    return undefined;
  }
  const session = manager.state.sessions.get(key);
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
    if (!isRecord(message) || message.role !== 'assistant') {
      continue;
    }
    const text = extractTextBlocks(message).join('\n').trim();
    if (text.length > 0) {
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
  includeResponses: boolean,
): JsonRecord | undefined {
  const lastText = includeResponses ? lastAssistantText(messages) : undefined;
  if (lastText) {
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
      hasError: event.error ? true : undefined,
    });
  }
  return undefined;
}

/** Report whether this run already has a replayed LLM trajectory. */
function hasTrajectoryReplay(session: SessionState, runId?: string): boolean {
  return session.trajectoryReplayedRuns?.has(trajectoryRunKey(session, runId)) === true;
}

/** A single bounded owner for the input snapshot and both output paths. */
function replayTurn(session: SessionState, key: string, limit: number): ReplayTurn {
  const turns = (session.turns ??= new Map<string, ReplayTurn>());
  // Adopt writes that arrived before the first run-qualified hook.
  const turn = turns.get(key) ?? turns.get(session.ownerKey) ?? { directOutput: false, history: [], pending: [] };
  if (turns.get(session.ownerKey) === turn) turns.delete(session.ownerKey);
  turns.delete(key);
  turns.set(key, turn);
  if (turns.size > limit) {
    const oldest = turns.keys().next().value;
    if (oldest !== undefined) turns.delete(oldest);
  }
  return turn;
}

/** Snapshot messages into JSON-compatible values before storing them for later replay. */
function snapshotMessages(messages: unknown[]): unknown[] {
  const snapshot = toJsonValue(messages);
  return Array.isArray(snapshot) ? snapshot : [];
}

/** Trim agent_end messages to only the current run's trajectory when a snapshot exists. */
function currentRunAgentMessages(inputSnapshot: LlmInputRecord | undefined, messages: unknown[]): unknown[] {
  if (!inputSnapshot || inputSnapshot.historyMessages.length <= 0) {
    return messages;
  }
  if (inputSnapshot.historyMessages.length <= messages.length) {
    return messages.slice(inputSnapshot.historyMessages.length);
  }
  const promptIndex = findCurrentPromptIndex(messages, inputSnapshot.prompt);
  return promptIndex === undefined ? [] : messages.slice(promptIndex);
}

/** Find the current prompt in a full message transcript. */
function findCurrentPromptIndex(messages: unknown[], prompt: string): number | undefined {
  if (!prompt) {
    return undefined;
  }
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index];
    if (!isRecord(message) || message.role !== 'user') {
      continue;
    }
    if (extractTextBlocks(message).join('\n') === prompt) {
      return index;
    }
  }
  return undefined;
}

/** Mark a run as trajectory-replayed while bounding long-lived session memory. */
function markTrajectoryReplay(session: SessionState, runKey: string, maxRuns: number): void {
  session.trajectoryReplayedRuns ??= new Set();
  session.trajectoryReplayedRuns.delete(runKey);
  session.trajectoryReplayedRuns.add(runKey);
  while (session.trajectoryReplayedRuns.size > maxRuns) {
    const oldest = session.trajectoryReplayedRuns.values().next().value;
    if (oldest === undefined) {
      break;
    }
    session.trajectoryReplayedRuns.delete(oldest);
  }
}

/** Build the per-session run key used for trajectory de-duplication. */
function trajectoryRunKey(session: SessionState, runId?: string): string {
  return runId ?? session.ownerKey;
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

/** Find the newest started-but-not-ended timing record for a session. */
function latestUnendedRecord(
  records: ModelCallRecord[] | undefined,
  session: SessionState,
): ModelCallRecord | undefined {
  if (!records) {
    return undefined;
  }
  for (let index = records.length - 1; index >= 0; index -= 1) {
    const record = records[index];
    if (record?.sessionOwnerKey === session.ownerKey && record.endedAtMs === undefined) {
      return record;
    }
  }
  return undefined;
}

/** Insert a pending output and clear timers for any evicted records. */
function insertPendingOutput(manager: SessionManager, key: string, record: PendingLlmOutputRecord): void {
  const records = manager.state.llmOutputsPendingInput.get(key) ?? [];
  records.push(record);
  while (records.length > manager.config.correlation.maxRecordsPerKey) {
    const evicted = records.shift();
    if (evicted) {
      clearPendingTimer(evicted);
    }
  }
  manager.state.llmOutputsPendingInput.set(key, records);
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
