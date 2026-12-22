// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Session identity and root-span management for hook replay.
 *
 * OpenClaw can reference the same conversation by session id, session key, run id,
 * requester key, or child key depending on the hook. This module canonicalizes
 * those identifiers and owns the root `openclaw.session` scope lifecycle.
 */
import { createHash } from 'node:crypto';
import type { ReplayOutput } from './messages.js';
import type { NemoRelayHookBackendConfig } from '../config.js';
import {
  nowMicros,
  evictExpiredRecords,
  modelTimingLlmKey,
  tupleKey as tupleKeyFromCorrelation,
} from './correlation.js';
import type {
  PluginHookLlmOutputEvent,
  PluginHookModelCallEndedEvent,
} from '../openclaw-hook-types.js';
import type { PluginLogger } from '../openclaw-api.js';
import type { JsonObject as JsonRecord } from 'nemo-relay-node/typed';
import type { NemoRelayRuntimeModule } from '../modules.js';
import { type PendingEmission, RunReplay } from './run.js';
import { toJsonRecord } from './marks.js';

export type SessionLookupInput = {
  sessionId?: string | undefined;
  sessionKey?: string | undefined;
  runId?: string | undefined;
  childSessionKey?: string | undefined;
  requesterSessionKey?: string | undefined;
};

export type EnsureSessionInput = SessionLookupInput & {
  agentId?: string | undefined;
  parentHandle?: ReturnType<NemoRelayRuntimeModule['pushScope']> | undefined;
  scopeRole?: 'subagent' | undefined;
  source: 'session_start' | 'lazy_session';
  resumedFrom?: string | undefined;
  timestamp?: number | undefined;
  /** Hook arrival time when the span starts earlier than the hook. */
  observedAtMs?: number;
  deferRootOpen?: boolean | undefined;
};

export type SessionState = {
  /** Immutable internal owner key used for replay buffers and alias lookups. */
  readonly ownerKey: string;
  indexedRuns?: Set<string>;
  explicitSessionId?: string;
  sessionId: string;
  sessionKey?: string;
  agentId?: string;
  source: 'session_start' | 'lazy_session';
  resumedFrom?: string;
  replay: RunReplay;
  // Keep only identity and expiry when timing eviction removes evidence of overlap.
  timingGaps?: Map<string, { runId: string; provider: string; model: string; until: number }>;
  incompleteTimingsUntil?: number;
  expiredTurns?: Map<string | null, number>;
  turnHistoryIncomplete?: boolean;
  stack: ReturnType<NemoRelayRuntimeModule['createScopeStack']>;
  rootHandle?: ReturnType<NemoRelayRuntimeModule['pushScope']>;
  /** Shared closure retained while subscriber delivery is pending. */
  closePromise?: Promise<void>;
  /** Distinguishes a closed root from a deferred root that has not opened yet. */
  rootClosed?: boolean;
  endMarkEmitted?: boolean;
  cleanup?: SessionCleanup;
  overlappingKey?: string;
  scopeRole?: 'subagent';
  pendingRootOpen?: boolean;
  deferredAtMs?: number;
  pendingRootTimestampMicros?: number;
  pendingRootRunId?: string;
  pendingCapturedEmits?: Array<{
    label: string;
    emit: () => void;
    observedAtMs: number;
    discard?: (() => void) | undefined;
  }>;
};

export type PendingLlmOutputRecord = {
  sessionOwnerKey: string;
  sessionId: string;
  runId: string;
  provider: string;
  model: string;
  event: PluginHookLlmOutputEvent & { hasText?: boolean; hasTools?: boolean };
  observedAtMs: number;
  timer?: ReturnType<typeof setTimeout> | undefined;
};

export type LlmInputRecord = {
  sessionOwnerKey: string;
  sessionId: string;
  runId: string;
  provider: string;
  model: string;
  prompt: string;
  historyLength?: number;
  promptTag?: string;
  historyMessages: unknown[];
  imagesCount: number;
  observedAtMs: number;
  systemPrompt?: string | undefined;
  placeholderRequest?: boolean | undefined;
};

export type ReplayTurn = {
  observedAtMs: number;
  input?: LlmInputRecord;
  delivery?: 'tool' | 'answer';
  finalization?: PendingEmission;
  fifoIncomplete?: boolean;
  deferredAnswer?: { event: ReplayOutput; input: LlmInputRecord };
  unmatchedDirect: Array<{ provider: string; model: string; timed: boolean; hasTools: boolean }>;
  history: unknown[];
  pending: AssistantMessageRecord[];
};

export type AssistantMessageRecord = {
  provider: string;
  model: string;
  provenance?: Pick<PluginHookLlmOutputEvent, 'resolvedRef' | 'harnessId'>;
  assistantTexts: string[];
  assistantToolCalls: unknown[];
  hasTools: boolean;
  hasText: boolean;
  historyMessages: unknown[];
  observedAtMs: number;
  usage?: unknown;
};

export type ModelCallRecord = {
  sessionOwnerKey: string;
  runId: string;
  callId: string;
  provider: string;
  model: string;
  consumed: boolean;
  observedAtMs: number;
  sessionId?: string | undefined;
  api?: string | undefined;
  transport?: string | undefined;
  startedAtMs?: number | undefined;
  endedAtMs?: number | undefined;
  durationMs?: number | undefined;
  outcome?: PluginHookModelCallEndedEvent['outcome'] | undefined;
  errorCategory?: string | undefined;
  failureKind?: PluginHookModelCallEndedEvent['failureKind'] | undefined;
  requestPayloadBytes?: number | undefined;
  responseStreamBytes?: number | undefined;
  timeToFirstByteMs?: number | undefined;
  upstreamRequestIdHash?: string | undefined;
  retired?: boolean;
  ambiguous?: boolean | undefined;
};

export type HookReplayCounters = {
  llmSpansReplayed: number;
  toolSpansReplayed: number;
  marksEmitted: number;
  replayErrors: number;
  skippedEvents: number;
  capacityDrops: number;
  oversizedPayloads: number;
  captureSuppressed: number;
  ambiguousCalls: number;
  flushFailures: number;
};

/** Native ownership lasts through subscriber delivery. Only active aliases
 * route replay. A retired owner retains a snapshot for duplicate closes. */
type SessionCleanup = {
  aliases: Set<string>;
  runs: Map<string, 'unique' | 'shared'>;
};

type SessionRegistry = {
  sessions: Map<string, SessionState>;
  sessionAliases: Map<string, string>;
  retiring: Map<string, SessionCleanup>;
};

export type HookReplayBackendState = SessionRegistry & {
  // Once shared, a run stays ambiguous until the last indexed owner leaves.
  runOwners: Map<string, string | { remaining: number }>;
  // Refused IDs cannot safely gain a different owner when active slots reopen.
  refusedRuns: Set<string>;
  runIndexFull?: boolean;
  reclaimedRuns: ReclaimedIds;
  reclaimedKeys: ReclaimedIds;
  draining: boolean;
  llmInputs: Map<string, LlmInputRecord[]>;
  llmOutputsPendingInput: Map<string, PendingLlmOutputRecord[]>;
  modelCallsByCallId: Map<string, ModelCallRecord[]>;
  modelTimingsByLlmKey: Map<string, ModelCallRecord[]>;
  counters: HookReplayCounters;
};

export type SessionManager = {
  nf: NemoRelayRuntimeModule;
  config: NemoRelayHookBackendConfig;
  logger: PluginLogger;
  state: HookReplayBackendState;
  agentVersion: string;
  emitCapturedUnderSession: (label: string, session: SessionState, emit: () => void) => void;
  replayPendingLlmOutputsForSession: (session: SessionState, options: { allowPlaceholderRequest: boolean }) => void;
  emitUnpairedModelCallTimingMarks: (session: SessionState) => void;
  logBoundedWarn: (key: string, message: string) => void;
  resolveSessionRootContext?: (input: EnsureSessionInput) => Partial<EnsureSessionInput> | undefined;
};

/** Merge lineage/root-context defaults without letting undefined hook fields erase them. */
function mergeEnsureSessionInput(
  input: EnsureSessionInput,
  context: Partial<EnsureSessionInput> | undefined,
): EnsureSessionInput {
  if (!context) {
    return input;
  }

  const merged: Record<string, unknown> = { ...context, ...input };
  for (const [key, value] of Object.entries(context)) {
    if (merged[key] === undefined && value !== undefined) {
      merged[key] = value;
    }
  }
  return merged as EnsureSessionInput;
}

/** Return the session key that belongs to the session itself, not a requester alias. */
function ownSessionKey(input: SessionLookupInput): string | undefined {
  return input.sessionKey ?? input.childSessionKey;
}

/** Return all keys that may identify an existing OpenClaw session. */
export function lookupSessionKeys(input: SessionLookupInput): string[] {
  return [input.sessionId, input.sessionKey, input.requesterSessionKey, input.childSessionKey].filter(
    (value): value is string => typeof value === 'string' && value.length > 0,
  );
}

// A shared retirement blocks run-only routing until its delivery finishes.
// Explicit owners can proceed but inherit the ambiguity.
export function retryOwner(state: SessionRegistry, runId: string): string | null | undefined {
  for (const [owner, cleanup] of state.retiring) {
    const ownership = cleanup.runs.get(runId);
    if (ownership) return ownership === 'unique' ? owner : null;
  }
  return undefined;
}

export function acceptsReplay(session: SessionState): boolean {
  return !session.cleanup && !session.closePromise;
}

export function retireSession(state: HookReplayBackendState, session: SessionState): void {
  if (session.cleanup) return;
  const cleanup: SessionCleanup = { aliases: new Set(), runs: new Map() };
  session.cleanup = cleanup;
  state.retiring.set(session.ownerKey, cleanup);
  for (const [alias, owner] of state.sessionAliases) {
    if (owner !== session.ownerKey) continue;
    cleanup.aliases.add(alias);
    state.sessionAliases.delete(alias);
  }
  for (const run of session.indexedRuns ?? []) {
    cleanup.runs.set(run, state.runOwners.get(run) === session.ownerKey ? 'unique' : 'shared');
  }
  releaseRuns(state, session);
}

// A key or run ID cannot distinguish a predecessor from a successor.
// Only an explicit session ID can disambiguate during retirement.
export function retiringOwner(state: SessionRegistry, input: SessionLookupInput): string | undefined {
  const keys = lookupSessionKeys(input);
  for (const [owner, cleanup] of state.retiring) {
    if (input.sessionId) {
      if (input.sessionId === state.sessions.get(owner)?.explicitSessionId || input.sessionId === owner) return owner;
    } else if (keys.some(key => cleanup.aliases.has(key))) return owner;
  }
  return undefined;
}

/** Join the predecessor's close without enriching either session. */
export function cleanupOwner(state: HookReplayBackendState, input: SessionLookupInput): string | undefined {
  return retiringOwner(state, input) ?? existingHookOwner(state, input);
}

/** Resolve a hook's session identity to the stable owner key used in replay state. */
export function resolveSessionOwnerKey(state: HookReplayBackendState, input: SessionLookupInput): string | undefined {
  const retired = retiringOwner(state, input);
  if (retired !== undefined) return retired;
  // Check all supplied identities before enriching a session. Taking the
  // first match could steal another live session's key and redirect cleanup.
  let matched: string | undefined;
  for (const key of lookupSessionKeys(input)) {
    const owner = state.sessionAliases.get(key);
    if (owner === undefined) continue;
    if (matched !== undefined && matched !== owner) return undefined;
    matched = owner;
  }
  if (matched !== undefined) {
    const session = state.sessions.get(matched);
    if (input.sessionId && session?.explicitSessionId && input.sessionId !== session.explicitSessionId) {
      return undefined;
    }
    return matched;
  }

  // Run IDs are weaker than session identifiers and can be reused by
  // independent sessions. Never let a run alias override an explicit ID.
  const explicit = input.sessionId ?? ownSessionKey(input);
  if (!input.runId) return explicit;
  const retry = retryOwner(state, input.runId);
  if (retry !== undefined) return explicit ?? retry ?? undefined;
  if (state.refusedRuns.has(input.runId)) return explicit;
  const owner = state.runOwners.get(input.runId);
  if (typeof owner === 'string') {
    const session = state.sessions.get(owner);
    // A later hook may fill a missing identifier, but it cannot replace one.
    if (session && !(input.sessionId && session.explicitSessionId) &&
        !(ownSessionKey(input) && session.sessionKey)) return owner;
  }
  if (explicit) return explicit;
  if (owner !== undefined) return undefined;
  if (state.runIndexFull) return undefined;
  return tupleKey(['run', input.runId]);
}

function indexRun(state: HookReplayBackendState, session: SessionState, run: string, reused = false): void {
  const runs = session.indexedRuns ??= new Set();
  if (runs.has(run)) return;
  runs.add(run);
  const previous = state.runOwners.get(run);
  if (typeof previous === 'object') previous.remaining += 1;
  else if (previous !== undefined) state.runOwners.set(run, { remaining: 2 });
  else state.runOwners.set(run, reused ? { remaining: 1 } : session.ownerKey);
}

function releaseRuns(state: HookReplayBackendState, session: SessionState): void {
  for (const run of session.indexedRuns ?? []) {
    const owner = state.runOwners.get(run);
    if (typeof owner === 'object' && --owner.remaining > 0) continue;
    state.runOwners.delete(run);
  }
  delete session.indexedRuns;
}

/** Remember equivalent hook identifiers so later events attach to the same owner and root span. */
export function rememberSessionAliases(
  state: HookReplayBackendState,
  session: SessionState,
  input: SessionLookupInput,
): void {
  if (input.sessionId) session.explicitSessionId = input.sessionId;
  const key = ownSessionKey(input);
  if (key && retiringOwner(state, { sessionKey: key }) !== undefined) session.overlappingKey = key;
  if (input.runId && retryOwner(state, input.runId) !== undefined) {
    // Even when routing is saturated, reuse revokes the original retry ID.
    for (const cleanup of state.retiring.values()) {
      if (cleanup.runs.has(input.runId)) cleanup.runs.set(input.runId, 'shared');
    }
    if (state.runOwners.size < 512) indexRun(state, session, input.runId, true);
    else {
      state.runIndexFull = true;
      state.reclaimedRuns.add(input.runId);
    }
  } else if (input.runId && !state.refusedRuns.has(input.runId)) {
    const previous = state.runOwners.get(input.runId);
    // Do not evict a live association. Recreating it later could grant
    // a different session sole ownership of an already shared run.
    if (previous === undefined && (state.runIndexFull || state.runOwners.size >= 512)) {
      // Only fall back to session-key cleanup if the refusal history also fills.
      if (state.refusedRuns.size < 512) state.refusedRuns.add(input.runId);
      else {
        state.runIndexFull = true;
        state.reclaimedRuns.add(input.runId);
      }
      state.counters.capacityDrops += 1;
    } else {
      indexRun(state, session, input.runId);
    }
  }
  for (const alias of lookupSessionKeys(input)) {
    if (!state.sessionAliases.has(alias) && state.sessionAliases.size >= 512) {
      for (const [key, owner] of state.sessionAliases) {
        const active = state.sessions.get(owner);
        if (key === owner || key === active?.sessionId || key === active?.explicitSessionId || key === active?.sessionKey) continue;
        state.sessionAliases.delete(key);
        state.counters.capacityDrops += 1;
        break;
      }
    }
    state.sessionAliases.set(alias, session.ownerKey);
  }
}

/** Create the mutable in-memory state used by the hook replay backend. */
export function createHookReplayState(): HookReplayBackendState {
  return {
    sessions: new Map(),
    retiring: new Map(),
    sessionAliases: new Map(),
    runOwners: new Map(),
    refusedRuns: new Set(),
    reclaimedRuns: new ReclaimedIds(),
    reclaimedKeys: new ReclaimedIds(),
    draining: false,
    llmInputs: new Map(),
    llmOutputsPendingInput: new Map(),
    modelCallsByCallId: new Map(),
    modelTimingsByLlmKey: new Map(),
    counters: {
      llmSpansReplayed: 0,
      toolSpansReplayed: 0,
      marksEmitted: 0,
      replayErrors: 0,
      skippedEvents: 0,
      capacityDrops: 0,
      oversizedPayloads: 0,
      captureSuppressed: 0,
      ambiguousCalls: 0,
      flushFailures: 0,
    },
  };
}

// Late callbacks have no TTL. Keep the common case exact. On overflow a
// fixed 8 KiB Bloom filter may reject fresh IDs, but never forgets a reuse.
class ReclaimedIds {
  private readonly exact = new Set<string>();
  private overflow?: Uint8Array;

  private positions(id: string): number[] {
    const digest = createHash('sha256').update(id).digest();
    return [digest.readUInt16LE(0), digest.readUInt16LE(2), digest.readUInt16LE(4)];
  }

  add(id: string): void {
    if (this.exact.size < 512 || this.exact.has(id)) {
      this.exact.add(id);
      return;
    }
    const bits = (this.overflow ??= new Uint8Array(8192));
    for (const pos of this.positions(id)) bits[pos >> 3]! |= 1 << (pos & 7);
  }

  has(id: string): boolean {
    const bits = this.overflow;
    return this.exact.has(id) || (bits !== undefined &&
      this.positions(id).every(pos => (bits[pos >> 3]! & (1 << (pos & 7))) !== 0));
  }
}

function retirePlaceholderRuns(state: HookReplayBackendState, session: SessionState): void {
  const rememberKey = (key: string) => state.reclaimedKeys.add(key);
  rememberKey(session.ownerKey);
  if (session.sessionKey) rememberKey(session.sessionKey);
  for (const [alias, owner] of state.sessionAliases) {
    if (owner === session.ownerKey) rememberKey(alias);
  }
  for (const alias of session.cleanup?.aliases ?? []) rememberKey(alias);
  const quarantine = (id: string) => state.reclaimedRuns.add(id);
  for (const id of session.indexedRuns ?? []) quarantine(id);
  // A failed close already transferred the live index into retirement.
  for (const id of session.cleanup?.runs.keys() ?? []) quarantine(id);
  releaseRuns(state, session);
  // Refused IDs cannot be attributed to a single placeholder.
  for (const id of state.refusedRuns) quarantine(id);
}

/** Writes and cleanup cannot enrich identity or follow a reclaimed key without corroboration. */
export function existingHookOwner(state: HookReplayBackendState, input: SessionLookupInput): string | undefined {
  if (input.sessionId || input.sessionKey) {
    const owner = resolveSessionOwnerKey(state, { sessionId: input.sessionId, sessionKey: input.sessionKey });
    if (!input.sessionId && input.sessionKey && state.reclaimedKeys.has(input.sessionKey)) {
      const run = input.runId;
      if (!run || state.reclaimedRuns.has(run) || state.runOwners.get(run) !== owner) {
        return undefined;
      }
    }
    // Delivery finishing does not prove a key-only callback belongs to the successor.
    if (owner && !input.sessionId && input.sessionKey && state.sessions.get(owner)?.overlappingKey === input.sessionKey) {
      return undefined;
    }
    return owner;
  }
  if (!input.runId || state.reclaimedRuns.has(input.runId)) return undefined;
  return resolveSessionOwnerKey(state, input);
}

/** Return an existing session or lazily create a root session scope for replay. */
export function ensureSession(manager: SessionManager, input: EnsureSessionInput): SessionState | undefined {
  const resolvedInput = mergeEnsureSessionInput(input, manager.resolveSessionRootContext?.(input));
  const ownerKey = resolveSessionOwnerKey(manager.state, resolvedInput);
  if (!ownerKey) {
    manager.state.counters.skippedEvents += 1;
    manager.logBoundedWarn('missing-session-key', 'nemo-relay skipped replay because no session/run key was available');
    return undefined;
  }

  const existing = manager.state.sessions.get(ownerKey);
  if (existing && !acceptsReplay(existing)) {
    manager.state.counters.skippedEvents += 1;
    return undefined;
  }
  if (existing) {
    if (existing.pendingRootOpen) existing.deferredAtMs = resolvedInput.observedAtMs ?? nowMicros() / 1000;
    enrichSession(existing, resolvedInput);
    rememberSessionAliases(manager.state, existing, resolvedInput);
    if (existing.pendingRootOpen && (existing.rootHandle || resolvedInput.deferRootOpen !== true)) {
      materializeSessionRoot(manager, existing, resolvedInput);
    }
    return existing;
  }

  if (manager.state.draining) {
    manager.state.counters.skippedEvents += 1;
    return undefined;
  }

  // Reclaim idle placeholders under admission pressure. A partially
  // opened root still owns native resources and must drain normally.
  if (manager.state.sessions.size >= 128) {
    const now = nowMicros() / 1000;
    const cutoff = now - manager.config.correlation.recordTtlMs;
    for (const idle of manager.state.sessions.values()) {
      if (idle.rootHandle || idle.closePromise || !idle.pendingRootOpen ||
          idle.deferredAtMs === undefined || idle.deferredAtMs >= cutoff) continue;
      retirePlaceholderRuns(manager.state, idle);
      cancelPendingLlmOutputTimers(manager.state, idle);
      evictSessionCorrelationRecords(manager.state, idle);
      manager.state.counters.skippedEvents += idle.pendingCapturedEmits?.length ?? 0;
      deleteSession(manager.state, idle);
    }
  }
  // Never evict a live root to admit a new session.
  if (manager.state.sessions.size >= 128) {
    manager.state.counters.capacityDrops += 1;
    manager.state.counters.skippedEvents += 1;
    return undefined;
  }
  const stack = manager.nf.createScopeStack();
  const session: SessionState = {
    replay: new RunReplay(manager.config.correlation.maxRecordsPerKey),
    ownerKey,
    sessionId: resolvedInput.sessionId ?? ownSessionKey(resolvedInput) ?? resolvedInput.runId ?? ownerKey,
    source: resolvedInput.source,
    stack,
  };

  const sessionKey = ownSessionKey(resolvedInput);
  if (sessionKey !== undefined) {
    session.sessionKey = sessionKey;
  }
  if (resolvedInput.agentId !== undefined) {
    session.agentId = resolvedInput.agentId;
  }
  if (resolvedInput.resumedFrom !== undefined) {
    session.resumedFrom = resolvedInput.resumedFrom;
  }
  if (resolvedInput.scopeRole !== undefined) {
    session.scopeRole = resolvedInput.scopeRole;
  }

  if (resolvedInput.deferRootOpen === true) {
    session.pendingRootOpen = true;
    session.deferredAtMs = resolvedInput.observedAtMs ?? nowMicros() / 1000;
    if (resolvedInput.timestamp !== undefined) {
      session.pendingRootTimestampMicros = resolvedInput.timestamp;
    }
    if (resolvedInput.runId !== undefined) {
      session.pendingRootRunId = resolvedInput.runId;
    }
    session.pendingCapturedEmits = [];
    manager.state.sessions.set(session.ownerKey, session);
    rememberSessionAliases(manager.state, session, resolvedInput);
  } else {
    materializeSessionRoot(manager, session, resolvedInput);
  }
  return session;
}

/** Fill stable session identifiers from later hooks without clobbering established values. */
function enrichSession(session: SessionState, input: EnsureSessionInput): void {
  const sessionKey = ownSessionKey(input);
  if (session.sessionKey === undefined && sessionKey !== undefined) {
    session.sessionKey = sessionKey;
  }
  if (session.agentId === undefined && input.agentId !== undefined) {
    session.agentId = input.agentId;
  }
  if (session.resumedFrom === undefined && input.resumedFrom !== undefined) {
    session.resumedFrom = input.resumedFrom;
  }
  if (session.scopeRole === undefined && input.scopeRole !== undefined) {
    session.scopeRole = input.scopeRole;
  }
  if (!session.rootHandle && input.sessionId !== undefined) {
    session.sessionId = input.sessionId;
  }
  if (!session.rootHandle && session.source === 'lazy_session' && input.source === 'session_start') {
    session.source = 'session_start';
  }
  if (!session.rootHandle && input.timestamp !== undefined) {
    if (input.source === 'session_start' || session.pendingRootTimestampMicros === undefined) {
      session.pendingRootTimestampMicros = input.timestamp;
    }
  }
  if (!session.rootHandle && session.pendingRootRunId === undefined && input.runId !== undefined) {
    session.pendingRootRunId = input.runId;
  }
}

/** Queue an emit callback until a deferred session root can open with honest lineage. */
export function queueCapturedEmit(
  manager: SessionManager, session: SessionState, label: string, emit: () => void, discard?: () => void,
): boolean {
  if (session.rootHandle || session.pendingRootOpen !== true) {
    return false;
  }

  const queue = (session.pendingCapturedEmits ??= []);
  const observedAtMs = nowMicros() / 1000;
  session.deferredAtMs = observedAtMs;
  while (queue[0] && observedAtMs - queue[0].observedAtMs > manager.config.correlation.recordTtlMs) {
    queue.shift()?.discard?.();
    manager.state.counters.skippedEvents += 1;
  }
  if (queue.length >= manager.config.correlation.maxRecordsPerKey) {
    manager.state.counters.capacityDrops += 1;
    manager.state.counters.skippedEvents += 1;
    discard?.();
    return true;
  }
  queue.push({ label, emit, observedAtMs, discard });
  return true;
}

/** Flush pending LLM output/timing state before the root session closes. */
export function drainSession(manager: SessionManager, session: SessionState): void {
  cancelPendingLlmOutputTimers(manager.state, session);
  manager.replayPendingLlmOutputsForSession(session, { allowPlaceholderRequest: true });
  manager.emitUnpairedModelCallTimingMarks(session);
  evictSessionCorrelationRecords(manager.state, session);
}

/** Close the root session scope with separate lifecycle summary and user-visible output. */
export function closeSessionRoot(
  manager: SessionManager,
  session: SessionState,
  summary: JsonRecord,
  rootOutput: JsonRecord = summary,
  metadata?: JsonRecord | null,
  timestamp?: number,
): void {
  manager.emitCapturedUnderSession('session_end', session, () => {
    if (!session.rootHandle) {
      return;
    }

    if (!session.endMarkEmitted) {
      manager.nf.event('openclaw.session_end', session.rootHandle, summary, metadata ?? null, timestamp ?? null);
      session.endMarkEmitted = true;
      manager.state.counters.marksEmitted += 1;
    }
    manager.nf.popScope(session.rootHandle, rootOutput, timestamp ?? null);
    delete session.rootHandle;
    session.rootClosed = true;
  });
  // Ordinary replay failures are isolated. Losing a live root would make
  // shutdown unrecoverable, so leave it registered for a close retry.
  if (!session.rootClosed) throw new Error('OpenClaw session root remains open');
}

/** Remove a closed session from active replay state. */
export function deleteSession(state: HookReplayBackendState, session: SessionState): void {
  state.sessions.delete(session.ownerKey);
  state.retiring.delete(session.ownerKey);
  if (!state.sessions.size && session.rootClosed) {
    state.runOwners.clear();
    state.refusedRuns.clear();
    delete state.runIndexFull;
  }
  forgetSessionAliases(state, session);
}

/** Insert a correlation record while bounding retained entries per key. */
export function insertBoundedRecord<T>(state: HookReplayBackendState, map: Map<string, T[]>, key: string, record: T, maxRecordsPerKey: number, onDrop?: (record: T) => void): void {
  reserveKey(state, map, key)?.forEach((item) => onDrop?.(item));
  const records = map.get(key) ?? [];
  records.push(record);
  while (records.length > maxRecordsPerKey) {
    state.counters.capacityDrops += 1;
    const dropped = records.shift();
    if (dropped !== undefined) onDrop?.(dropped);
  }
  map.set(key, records);
}

/** Bound distinct keys independently of each queue's record limit. */
export function reserveKey<T>(state: HookReplayBackendState, map: Map<string, T>, key: string, pinned?: (key: string) => boolean): T | undefined {
  if (map.has(key) || map.size < 512) return;
  const oldest = pinned ? [...map.keys()].find(candidate => !pinned(candidate)) : map.keys().next().value;
  if (oldest === undefined) return;
  const evicted = map.get(oldest);
  map.delete(oldest);
  state.counters.capacityDrops += 1;
  return evicted;
}

/** Build a stable tuple key for session alias maps. */
export function tupleKey(parts: Array<string | undefined>): string {
  return tupleKeyFromCorrelation(parts);
}

// If a write was already queued, remove the pair. Otherwise a late write
// could take the next completion, even within a single run.
export function invalidateTiming(state: HookReplayBackendState, timing: ModelCallRecord, nowMs: number, ttlMs: number): void {
  if (timing.retired || timing.consumed || timing.outcome !== 'completed') return;
  const session = state.sessions.get(timing.sessionOwnerKey);
  if (!session) return;
  const { runId, provider, model } = timing;
  const turn = session.replay.turns.get(runId);
  if (turn?.finalization?.owns(timing)) return;
  const index = turn?.pending.findIndex(write => write.provider === provider && write.model === model) ?? -1;
  if (turn && index >= 0) {
    turn.pending.splice(index, 1);
    state.counters.skippedEvents += 1;
    return;
  }
  const gaps = (session.timingGaps ??= new Map());
  const key = modelTimingLlmKey({ sessionId: session.ownerKey, runId, provider, model });
  const until = nowMs + ttlMs;
  if (gaps.size < 512 || gaps.has(key)) gaps.set(key, { runId, provider, model, until });
  else session.incompleteTimingsUntil = Math.max(session.incompleteTimingsUntil ?? 0, until);
}

// Writes have no call ID. Once the head is lost, no remaining position
// in that model's FIFO proves a pairing. Keep timings for diagnostics.
export function dropWriteSequence(
  state: HookReplayBackendState, session: SessionState, run: string | null, turn: ReplayTurn,
): void {
  const first = turn.pending[0];
  if (!first) return;
  const { provider, model } = first;
  const before = turn.pending.length;
  turn.pending = turn.pending.filter(write => write.provider !== provider || write.model !== model);
  state.counters.skippedEvents += before - turn.pending.length;
  turn.fifoIncomplete = true;
  if (run === null) return;
  const key = modelTimingLlmKey({ sessionId: session.ownerKey, runId: run, provider, model });
  for (const timing of state.modelTimingsByLlmKey.get(key) ?? []) {
    if (!timing.consumed && timing.outcome === 'completed') timing.retired = true;
  }
}

export function dropTurn(state: HookReplayBackendState, session: SessionState, key: string | null, until: number): void {
  const turn = session.replay.turns.get(key);
  if (!turn) return;
  const competes = key !== null || turn.pending.length > 0 || turn.fifoIncomplete;
  while (turn.pending.length) dropWriteSequence(state, session, key, turn);
  if (turn.deferredAnswer) state.counters.skippedEvents += 1;
  session.replay.turns.delete(key);
  if (!competes) return;
  const expired = (session.expiredTurns ??= new Map<string | null, number>());
  expired.set(key, until);
  if (expired.size > 512) {
    session.turnHistoryIncomplete = true;
    const oldest = expired.keys().next().value;
    if (oldest !== undefined) expired.delete(oldest);
  }
}

/** Evict stale cross-hook correlation records across all replay maps. */
export function evictExpiredCorrelationRecords(state: HookReplayBackendState, nowMs: number, ttlMs: number): void {
  // Turn snapshots hold a second reference to inputs and assistant writes.
  for (const session of state.sessions.values()) {
    for (const [key, gap] of session.timingGaps ?? []) {
      if (gap.until < nowMs) session.timingGaps?.delete(key);
    }
    for (const [key, turn] of session.replay.turns) {
      if (nowMs - turn.observedAtMs <= ttlMs) continue;
      dropTurn(state, session, key, nowMs + ttlMs);
    }
  }
  evictExpiredRecords(state.llmInputs, nowMs, ttlMs);
  evictExpiredPendingLlmOutputs(state.llmOutputsPendingInput, nowMs, ttlMs);
  evictExpiredRecords(state.modelCallsByCallId, nowMs, ttlMs);
  evictExpiredRecords(state.modelTimingsByLlmKey, nowMs, ttlMs,
    timing => invalidateTiming(state, timing, nowMs, ttlMs));
}

/** Open a deferred or new root session scope and flush queued child emissions. */
export function materializeSessionRoot(manager: SessionManager, session: SessionState, input: EnsureSessionInput): void {
  if ((session.rootHandle && !session.pendingRootOpen) || session.rootClosed) {
    return;
  }

  enrichSession(session, input);

  const timestampMicros = input.timestamp ?? session.pendingRootTimestampMicros ?? null;
  const rootRunId = input.runId ?? session.pendingRootRunId;

  const data: JsonRecord = {
    sessionId: session.sessionId,
    source: session.source,
    ...(session.sessionKey === undefined ? {} : { sessionKey: session.sessionKey }),
    ...(session.agentId === undefined ? {} : { agentId: session.agentId }),
    ...(rootRunId === undefined ? {} : { runId: rootRunId }),
    ...(session.resumedFrom === undefined ? {} : { resumedFrom: session.resumedFrom }),
  };
  const metadata = toJsonRecord({
    source: session.source === 'session_start' ? 'openclaw.session_start' : 'openclaw.lazy_session',
    hook_event_name: session.source === 'session_start' ? 'session_start' : undefined,
    sessionId: session.sessionId,
    sessionKey: session.sessionKey,
    agentId: session.agentId,
    runId: rootRunId,
    nemo_relay_scope_role: session.scopeRole,
  });

  const previousStack = manager.nf.currentScopeStack();
  try {
    manager.nf.setThreadScopeStack(session.stack);
    session.rootHandle ??= manager.nf.pushScope(
      'openclaw.session',
      agentScopeType(manager.nf),
      input.parentHandle ?? null,
      null,
      data,
      metadata,
      data,
      timestampMicros,
    );
    // Once pushScope succeeds we own a live handle even if the start mark
    // fails. Retain it so the next hook can retry without pushing twice.
    session.pendingRootOpen = true;
    if (!manager.state.sessions.has(session.ownerKey)) {
      manager.state.sessions.set(session.ownerKey, session);
      rememberSessionAliases(manager.state, session, input);
    }
    manager.nf.event('openclaw.session_start', session.rootHandle, data, metadata, timestampMicros);
    manager.state.counters.marksEmitted += 1;
  } finally {
    manager.nf.setThreadScopeStack(previousStack);
  }

  delete session.pendingRootOpen;
  delete session.pendingRootTimestampMicros;
  delete session.pendingRootRunId;
  const pendingEmits = session.pendingCapturedEmits ?? [];
  delete session.pendingCapturedEmits;
  for (const pending of pendingEmits) {
    if (nowMicros() / 1000 - pending.observedAtMs > manager.config.correlation.recordTtlMs) {
      pending.discard?.();
      manager.state.counters.skippedEvents += 1;
      continue;
    }
    manager.emitCapturedUnderSession(pending.label, session, pending.emit);
  }
  session.replay.discardUnsent();
}

/** Cancel timers that would otherwise replay late LLM outputs after session close. */
function cancelPendingLlmOutputTimers(state: HookReplayBackendState, session: SessionState): void {
  for (const records of state.llmOutputsPendingInput.values()) {
    for (const record of records) {
      if (record.sessionOwnerKey === session.ownerKey && record.timer) {
        clearTimeout(record.timer);
        record.timer = undefined;
      }
    }
  }
}

/** Remove all correlation records and aliases owned by a closed session. */
function evictSessionCorrelationRecords(state: HookReplayBackendState, session: SessionState): void {
  evictFromRecordMap(state.llmInputs, session.ownerKey);
  evictFromRecordMap(state.llmOutputsPendingInput, session.ownerKey);
  evictFromRecordMap(state.modelCallsByCallId, session.ownerKey);
  evictFromRecordMap(state.modelTimingsByLlmKey, session.ownerKey);
}

function forgetSessionAliases(state: HookReplayBackendState, session: SessionState): void {
  for (const [alias, ownerKey] of state.sessionAliases) {
    if (ownerKey === session.ownerKey) {
      state.sessionAliases.delete(alias);
    }
  }
}

/** Drop records for one session from a single keyed correlation map. */
function evictFromRecordMap<T extends { sessionOwnerKey: string }>(map: Map<string, T[]>, ownerKey: string): void {
  for (const [key, records] of map) {
    const retained = records.filter((record) => record.sessionOwnerKey !== ownerKey);
    if (retained.length === 0) {
      map.delete(key);
    } else {
      map.set(key, retained);
    }
  }
}

/** Evict pending LLM outputs and clear their grace timers when their TTL expires. */
function evictExpiredPendingLlmOutputs(map: Map<string, PendingLlmOutputRecord[]>, nowMs: number, ttlMs: number): void {
  for (const [key, records] of map) {
    const retained: PendingLlmOutputRecord[] = [];
    for (const record of records) {
      if (nowMs - record.observedAtMs <= ttlMs) {
        retained.push(record);
        continue;
      }
      if (record.timer) {
        clearTimeout(record.timer);
        record.timer = undefined;
      }
    }
    if (retained.length === 0) {
      map.delete(key);
    } else {
      map.set(key, retained);
    }
  }
}

/** Resolve the runtime's Agent scope enum while tolerating older Node bindings. */
function agentScopeType(nf: NemoRelayRuntimeModule): Parameters<NemoRelayRuntimeModule['pushScope']>[1] {
  return (nf.ScopeType?.Agent ?? 0) as Parameters<NemoRelayRuntimeModule['pushScope']>[1];
}
