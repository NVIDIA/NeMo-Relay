// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Main OpenClaw hook replay dispatcher.
 *
 * OpenClaw hook callbacks arrive here as lifecycle, LLM, model-timing, tool, and
 * subagent events. This class routes each event to focused replay modules and
 * owns fail-open behavior so observability never breaks the agent runtime.
 */
import type { NemoRelayHookBackendConfig } from './config.js';
import { emitMark, toJsonRecord } from './hook-replay/marks.js';
import { llmKey, nowMicros } from './hook-replay/correlation.js';
import {
  emitUnpairedModelCallTimingMarks,
  recordBeforeMessageWrite,
  recordLlmInput,
  recordLlmOutput,
  recordModelCallEnded,
  recordModelCallStarted,
  replayAgentEndMessages,
  replayPendingLlmOutputsForSession,
} from './hook-replay/llm.js';
import { ExecutionPolicy } from './execution-policy.js';
import { replayAfterToolCall } from './hook-replay/tool.js';
import {
  acceptsReplay,
  createHookReplayState,
  drainSession,
  closeSessionRoot,
  cleanupOwner,
  retireSession,
  retiringOwner,
  retryOwner,
  deleteSession,
  ensureSession,
  materializeSessionRoot,
  queueCapturedEmit,
  resolveSessionOwnerKey,
  type HookReplayBackendState,
  type SessionLookupInput,
  type SessionState,
} from './hook-replay/session.js';
import type { NemoRelayRuntimeModule } from './modules.js';
import type {
  PluginHookAfterToolCallEvent,
  PluginHookAgentContext,
  PluginHookAgentEndEvent,
  PluginHookBeforeAgentFinalizeEvent,
  PluginHookBeforeMessageWriteContext,
  PluginHookBeforeMessageWriteEvent,
  PluginHookBeforeToolCallEvent,
  PluginHookGatewayContext,
  PluginHookGatewayStartEvent,
  PluginHookLlmInputEvent,
  PluginHookLlmOutputEvent,
  PluginHookModelCallEndedEvent,
  PluginHookModelCallStartedEvent,
  PluginHookSessionContext,
  PluginHookSessionEndEvent,
  PluginHookSessionStartEvent,
  PluginHookSubagentContext,
  PluginHookSubagentEndedEvent,
  PluginHookSubagentSpawnedEvent,
  PluginHookToolContext,
} from './openclaw-hook-types.js';
import type { PluginLogger } from './openclaw-api.js';
import type { JsonObject as JsonRecord } from 'nemo-relay-node/typed';

export type HookReplayBackendOptions = {
  nf: NemoRelayRuntimeModule;
  config: NemoRelayHookBackendConfig;
  logger: PluginLogger;
  agentVersion: string;
};

type PendingSubagentLineage = {
  childSessionKey: string;
  requesterSessionKey?: string;
  runId?: string;
  agentId?: string;
  observedAtMs: number;
};

/** Replays OpenClaw public hook events into NeMo Relay scopes, spans, and marks. */
export class HookReplayBackend {
  private readonly nf: NemoRelayRuntimeModule;
  private readonly config: NemoRelayHookBackendConfig;
  private readonly logger: PluginLogger;
  private readonly agentVersion: string;
  private readonly stateValue = createHookReplayState();
  private readonly warningCounts = new Map<string, number>();
  private incompleteLineageUntil = 0;
  // A failed close retires the public child alias. Keep retry identity
  // private to that child without retaining a closed requester or its stack.
  private readonly retryParents = new WeakMap<SessionState, { parent: WeakRef<SessionState>; lineage: PendingSubagentLineage }>();
  private readonly pendingSubagentLineageByChildSessionKey = new Map<string, PendingSubagentLineage>();

  constructor(options: HookReplayBackendOptions) {
    this.nf = options.nf;
    this.config = options.config;
    this.logger = options.logger;
    this.agentVersion = options.agentVersion;
  }

  /** Return mutable replay state for tests and health snapshots. */
  state(): HookReplayBackendState {
    return this.stateValue;
  }

  /** Keep gateway_start registered even though session roots are created lazily. */
  onGatewayStart(_event: PluginHookGatewayStartEvent, _ctx: PluginHookGatewayContext): void {
    // Gateway events have no session root in the hook backend. Keep this hook
    // registered so later telemetry lifecycle can attach without changing the shell.
  }

  /** Open or alias an explicit OpenClaw session root. */
  onSessionStart(event: PluginHookSessionStartEvent, ctx: PluginHookSessionContext): void {
    const observedAtMicros = nowMicros();
    const session = this.ensureSession({
      sessionId: event.sessionId,
      sessionKey: event.sessionKey ?? ctx.sessionKey,
      agentId: ctx.agentId,
      source: 'session_start',
      resumedFrom: event.resumedFrom,
      timestamp: observedAtMicros,
      observedAtMs: observedAtMicros / 1000,
    });

    if (session?.rootHandle) this.promoteDeferredSubagentSessionsForRequester(session);

    // ensureSession opens the root scope and emits openclaw.session_start for both explicit and lazy sessions.
  }

  /** Close one explicit OpenClaw session and export its ATIF artifact. */
  async onSessionEnd(event: PluginHookSessionEndEvent, ctx: PluginHookSessionContext): Promise<void> {
    const owner = cleanupOwner(this.stateValue, { sessionId: event.sessionId, sessionKey: event.sessionKey ?? ctx.sessionKey });
    const closing = owner === undefined ? undefined : this.stateValue.sessions.get(owner);
    if (closing?.closePromise) return closing.closePromise;
    // A failed pop leaves the handle available only for a close retry.
    if (closing?.cleanup) return this.closeSession(closing, sessionEndSummary(event));
    const session = this.ensureSession({
      sessionId: event.sessionId,
      sessionKey: event.sessionKey ?? ctx.sessionKey,
      agentId: ctx.agentId,
      source: 'lazy_session',
    });

    if (!session) {
      return;
    }

    await this.closeSession(
      session,
      sessionEndSummary(event),
      toJsonRecord({
        source: 'openclaw.session_end',
        hook_event_name: 'session_end',
        sessionId: session.sessionId,
        sessionKey: event.sessionKey ?? ctx.sessionKey,
        agentId: ctx.agentId,
      }),
    );
  }

  /** Buffer an LLM request snapshot until a matching response or trajectory replay arrives. */
  onLlmInput(event: PluginHookLlmInputEvent, ctx: PluginHookAgentContext): void {
    if (!this.config.capture.includePrompts) this.stateValue.counters.captureSuppressed += 1;
    recordLlmInput(this.sessionManager(), event, ctx);
  }

  /** Replay an LLM output immediately or keep it briefly for a late input snapshot. */
  onLlmOutput(event: PluginHookLlmOutputEvent, ctx: PluginHookAgentContext): void {
    if (!this.config.capture.includeResponses) this.stateValue.counters.captureSuppressed += 1;
    recordLlmOutput(this.sessionManager(), event, ctx);
  }

  /** Record provider-call start timing when OpenClaw exposes a call id. */
  onModelCallStarted(event: PluginHookModelCallStartedEvent, ctx: PluginHookAgentContext): void {
    recordModelCallStarted(this.sessionManager(), event, ctx);
  }

  /** Record provider-call completion timing for later LLM-span correlation. */
  onModelCallEnded(event: PluginHookModelCallEndedEvent, ctx: PluginHookAgentContext): void {
    recordModelCallEnded(this.sessionManager(), event, ctx);
  }

  /** Replay a finished OpenClaw tool call as a NeMo Relay tool span or blocked mark. */
  onAfterToolCall(event: PluginHookAfterToolCallEvent, ctx: PluginHookToolContext): void {
    replayAfterToolCall(this.sessionManager(), event, ctx);
  }

  private trackedStack(input: SessionLookupInput) {
    const owner = resolveSessionOwnerKey(this.stateValue, input);
    const session = owner === undefined ? undefined : this.stateValue.sessions.get(owner);
    // A fresh stack is safe only for an untracked request. Conflicting
    // identifiers and reused keys can conceal a live session's local rules.
    if ((!owner && (input.sessionId || input.sessionKey || input.runId)) ||
        (input.sessionKey && !input.sessionId && session?.cleanup &&
          this.stateValue.sessionAliases.has(input.sessionKey))) {
      throw new Error('NeMo Relay session ownership is ambiguous');
    }
    if (session?.rootHandle && !acceptsReplay(session)) throw new Error('NeMo Relay session cleanup is incomplete');
    return session?.closePromise || session?.rootClosed ? undefined : session?.stack;
  }

  /** Check the outgoing payload without creating telemetry for policy-only calls. */
  async onBeforeModelRequest(payload: unknown, ctx: PluginHookAgentContext): Promise<() => void> {
    return new ExecutionPolicy(this.nf).model(payload, this.trackedStack(ctx));
  }

  /** Run conditional-execution guardrails before OpenClaw invokes a tool. */
  async onBeforeToolCall(event: PluginHookBeforeToolCallEvent, ctx: PluginHookToolContext): Promise<void> {
    const stack = this.trackedStack({ ...ctx, runId: event.runId ?? ctx.runId });
    await new ExecutionPolicy(this.nf).tool(event, stack);
  }

  /** Capture assistant message writes that may contain the clearest provider output. */
  onBeforeMessageWrite(event: PluginHookBeforeMessageWriteEvent, ctx: PluginHookBeforeMessageWriteContext): void {
    recordBeforeMessageWrite(this.sessionManager(), event, ctx);
  }

  /** Finalize one agent run, replaying message-write trajectory when needed. */
  onAgentEnd(event: PluginHookAgentEndEvent, ctx: PluginHookAgentContext): void {
    const observedAtMicros = nowMicros();
    const session = this.ensureSession({
      sessionId: ctx.sessionId,
      sessionKey: ctx.sessionKey,
      runId: event.runId ?? ctx.runId,
      agentId: ctx.agentId,
      source: 'lazy_session',
      timestamp: observedAtMicros,
      observedAtMs: observedAtMicros / 1000,
    });

    if (!session) {
      return;
    }

    const runId = event.runId ?? ctx.runId;
    const key = runId ?? null;
    if (!session.replay.beginEnd(key)) return;
    const result = replayAgentEndMessages(this.sessionManager(), event, ctx, session);
    session.replay.replies.end(key, result);

    this.emitSessionMark(
      'openclaw.agent_end',
      session,
      toJsonRecord({
        runId: event.runId ?? ctx.runId,
        success: event.success,
        hasError: event.error ? true : undefined,
        durationMs: event.durationMs,
        messageCount: event.messages.length,
      }),
      observedAtMicros,
    );
  }

  /** Remember the last assistant text before OpenClaw finalizes the response. */
  onBeforeAgentFinalize(event: PluginHookBeforeAgentFinalizeEvent, ctx: PluginHookAgentContext): void {
    const observedAtMicros = nowMicros();
    const session = this.ensureSession({
      sessionId: event.sessionId,
      sessionKey: event.sessionKey ?? ctx.sessionKey,
      runId: event.runId ?? ctx.runId,
      agentId: ctx.agentId,
      source: 'lazy_session',
      timestamp: observedAtMicros,
      observedAtMs: observedAtMicros / 1000,
    });

    if (!session) {
      return;
    }

    const runId = event.runId ?? ctx.runId;
    const key = runId ?? null;
    if (!session.replay.canFinalize(key)) return;
    const text = event.lastAssistantMessage;
    if (this.config.capture.includeResponses && text?.trim()) {
      if (text.length > 65536) {
        session.replay.replies.reject(key);
        this.stateValue.counters.oversizedPayloads += 1;
        this.stateValue.counters.skippedEvents += 1;
      } else {
        session.replay.captureReply(key, toJsonRecord({
          content: text,
          source: 'openclaw.before_agent_finalize',
          runId,
        }));
      }
    }

    this.emitSessionMark(
      'openclaw.before_agent_finalize',
      session,
      toJsonRecord({
        runId: event.runId ?? ctx.runId,
        turnId: event.turnId,
        provider: event.provider,
        model: event.model,
        stopHookActive: event.stopHookActive,
        messageCount: event.messages?.length,
      }),
      observedAtMicros,
    );
  }

  /** Attach subagent spawn metadata to the requester session when possible. */
  onSubagentSpawned(event: PluginHookSubagentSpawnedEvent, ctx: PluginHookSubagentContext): void {
    const observedAtMicros = nowMicros();
    const childKey = (ctx.childSessionKey ?? event.childSessionKey)?.trim();
    if (this.stateValue.draining || retiringOwner(this.stateValue, {
      childSessionKey: childKey, requesterSessionKey: ctx.requesterSessionKey?.trim(),
    }) !== undefined) {
      this.stateValue.counters.skippedEvents += 1;
      return;
    }
    this.trackPendingSubagentLineage(event, ctx, Math.trunc(observedAtMicros / 1000));
    const requesterSession = this.ensureRequesterSessionAnchor(ctx.requesterSessionKey, observedAtMicros);
    const childSessionKey = ctx.childSessionKey ?? event.childSessionKey;
    const session =
      requesterSession ??
      this.ensureSession({
        childSessionKey,
        runId: ctx.runId ?? event.runId,
        agentId: event.agentId,
        source: 'lazy_session',
        timestamp: observedAtMicros,
        observedAtMs: observedAtMicros / 1000,
      });

    if (!session) {
      return;
    }

    this.emitSessionMark(
      'openclaw.subagent_spawned',
      session,
      toJsonRecord({
        runId: event.runId,
        childSessionKey: event.childSessionKey,
        agentId: event.agentId,
        label: event.label,
        mode: event.mode,
        threadRequested: event.threadRequested,
      }),
      observedAtMicros,
    );

    if (!ctx.requesterSessionKey || requesterSession?.rootHandle) {
      this.promoteDeferredSubagentSession(event.childSessionKey);
    }
  }

  /** Attach subagent completion metadata to the requester or child session. */
  onSubagentEnded(event: PluginHookSubagentEndedEvent, ctx: PluginHookSubagentContext): void {
    const observedAtMicros = nowMicros();
    const session =
      this.ensureSession({
        requesterSessionKey: ctx.requesterSessionKey,
        source: 'lazy_session',
        timestamp: observedAtMicros,
        observedAtMs: observedAtMicros / 1000,
      }) ??
      this.ensureSession({
        childSessionKey: ctx.childSessionKey ?? event.targetSessionKey,
        runId: ctx.runId ?? event.runId,
        source: 'lazy_session',
        timestamp: observedAtMicros,
        observedAtMs: observedAtMicros / 1000,
      });

    if (!session) {
      return;
    }

    this.materializeDeferredSessionRoot(session);

    this.emitSessionMark(
      'openclaw.subagent_ended',
      session,
      toJsonRecord({
        runId: event.runId ?? ctx.runId,
        targetSessionKey: event.targetSessionKey,
        targetKind: event.targetKind,
        reason: event.reason,
        outcome: event.outcome,
        hasError: event.error ? true : undefined,
        endedAt: event.endedAt,
        sendFarewell: event.sendFarewell,
        accountId: event.accountId,
      }),
      observedAtMicros,
    );
  }

  /** Drain all active sessions when the OpenClaw gateway is stopping. */
  async drainForGatewayStop(reason?: string): Promise<void> {
    await this.closeAllSessions({ reason: reason ?? 'gateway_stop' });
  }

  /** Close one session selected by a runtime lifecycle cleanup hook. */
  async cleanupSession(input: SessionLookupInput & { reason: string }): Promise<void> {
    const ownerKey = cleanupOwner(this.stateValue, input);
    if (!ownerKey) {
      if (input.runId || input.sessionKey) {
        this.stateValue.counters.skippedEvents += 1;
        this.logBoundedWarn('ambiguous-cleanup',
          'nemo-relay skipped ambiguous cleanup. Use a session key and, for reused keys, a fresh unique run. ' +
          'An explicit session_end or gateway shutdown can close the session.');
      }
      return;
    }

    const session = this.stateValue.sessions.get(ownerKey);
    if (!session) {
      return;
    }

    await this.closeSession(session, { reason: input.reason });
  }

  /** Stop the backend and close every active session. */
  async stop(reason: string): Promise<void> {
    await this.closeAllSessions({ reason });
  }

  /** Run replay code with bounded warning logs and no exception escape. */
  safeReplay(label: string, session: SessionState | undefined, emit: () => void): void {
    try {
      emit();
    } catch {
      this.stateValue.counters.replayErrors += 1;
      this.logBoundedWarn(
        `safe-replay:${label}`,
        `nemo-relay replay failed: label=${label}`,
      );
    }
  }

  /** Async variant of safeReplay for hooks that need export or cleanup awaits. */
  async safeReplayAsync(label: string, session: SessionState | undefined, emit: () => Promise<void>): Promise<void> {
    try {
      await emit();
    } catch {
      this.stateValue.counters.replayErrors += 1;
      this.logBoundedWarn(
        `safe-replay:${label}`,
        `nemo-relay async replay failed: label=${label}`,
      );
    }
  }

  /** Emit spans/marks under the stored session scope stack and ATIF capture window. */
  emitCapturedUnderSession(label: string, session: SessionState, emit: () => void): void {
    // A denial is an audit boundary. Open with the lineage already known
    // instead of retaining the decision in an expiring, lossy replay queue.
    if (label === 'openclaw.tool_blocked' && session.pendingRootOpen) {
      this.materializeDeferredSessionRoot(session);
    }
    if (queueCapturedEmit(this.sessionManager(), session, label, emit)) {
      return;
    }

    this.safeReplay(label, session, () => {
      const previousStack = this.nf.currentScopeStack();
      try {
        this.nf.setThreadScopeStack(session.stack);
        emit();
      } finally {
        this.nf.setThreadScopeStack(previousStack);
      }
    });
  }

  /** Force any pending LLM outputs for a session to replay before closure. */
  replayPendingLlmOutputsForSession(session: SessionState, options: { allowPlaceholderRequest: boolean }): void {
    replayPendingLlmOutputsForSession(this.sessionManager(), session, options);
  }

  /** Emit model-call timing diagnostics that could not be paired with an LLM span. */
  emitUnpairedModelCallTimingMarks(session: SessionState): void {
    emitUnpairedModelCallTimingMarks(this.sessionManager(), session);
  }

  /** Create or resolve a session through the shared session manager facade. */
  private ensureSession(input: Parameters<typeof ensureSession>[1]): SessionState | undefined {
    return ensureSession(this.sessionManager(), input);
  }

  /** Share session cleanup across overlapping closes and permit retry after failure. */
  private closeSession(session: SessionState, summary: JsonRecord, metadata?: JsonRecord): Promise<void> {
    if (session.closePromise) {
      return session.closePromise;
    }
    let resolveClose!: () => void;
    let rejectClose!: (reason: unknown) => void;
    // Publish the closure before doing any work so overlapping cleanup joins it.
    session.closePromise = new Promise<void>((resolve, reject) => {
      resolveClose = resolve;
      rejectClose = reject;
    });
    void (async () => {
      try {
        this.materializeDeferredSessionRoot(session);
      } finally {
        if (!session.cleanup) {
          this.forgetPendingSubagentLineage(session);
          retireSession(this.stateValue, session);
        }
      }
      drainSession(this.sessionManager(), session);
      closeSessionRoot(this.sessionManager(), session, summary, session.replay.replies.close() ?? summary, metadata);
      await this.flushSubscriberDelivery('session_close');
      deleteSession(this.stateValue, session);
    })().then(resolveClose, (error: unknown) => {
      // Preserve partial root state, but let the next cleanup retry unfinished work.
      delete session.closePromise;
      rejectClose(error);
    });
    return session.closePromise;
  }

  /** Emit a session-level OpenClaw lifecycle mark. */
  private emitSessionMark(name: string, session: SessionState, data: JsonRecord, timestampMicros?: number): void {
    this.emitCapturedUnderSession(name, session, () => {
      const params: Parameters<typeof emitMark>[0] = {
        nf: this.nf,
        state: this.stateValue,
        session,
        name,
        data,
        metadata: toJsonRecord({
          source: name,
          hook_event_name: name.startsWith('openclaw.') ? name.slice('openclaw.'.length) : undefined,
          sessionId: session.sessionId,
          sessionKey: session.sessionKey,
          agentId: session.agentId,
          runId: typeof data.runId === 'string' ? data.runId : undefined,
        }),
      };

      if (timestampMicros !== undefined) {
        params.timestamp = timestampMicros;
      }

      emitMark(params);
    });
  }

  /** Attempt every active session close before reporting any drain failures. */
  private async closeAllSessions(summary: JsonRecord): Promise<void> {
    // Seal admission before the first await. A drain owns its entire snapshot.
    this.stateValue.draining = true;
    const errors: unknown[] = [];
    for (const session of [...this.stateValue.sessions.values()]) {
      try {
        await this.closeSession(session, summary);
      } catch (error) {
        errors.push(error);
      }
    }
    if (errors.length > 0) {
      throw new AggregateError(errors, 'failed to close OpenClaw sessions');
    }
  }

  /** Wait for native subscriber/exporter delivery after a replay closure boundary. */
  private async flushSubscriberDelivery(label: string): Promise<void> {
    try {
      await this.nf.flushSubscribers?.();
    } catch {
      this.stateValue.counters.flushFailures += 1;
      this.logBoundedWarn(
        `flush-subscribers:${label}`,
        `nemo-relay subscriber flush failed: label=${label}`,
      );
    }
  }

  /** Build the narrow manager interface consumed by focused replay modules. */
  private sessionManager() {
    return {
      nf: this.nf,
      config: this.config,
      logger: this.logger,
      state: this.stateValue,
      agentVersion: this.agentVersion,
      emitCapturedUnderSession: (label: string, session: SessionState, emit: () => void) =>
        this.emitCapturedUnderSession(label, session, emit),
      replayPendingLlmOutputsForSession: (session: SessionState, options: { allowPlaceholderRequest: boolean }) =>
        this.replayPendingLlmOutputsForSession(session, options),
      emitUnpairedModelCallTimingMarks: (session: SessionState) => this.emitUnpairedModelCallTimingMarks(session),
      logBoundedWarn: (key: string, message: string) => this.logBoundedWarn(key, message),
      resolveSessionRootContext: (input: Parameters<typeof ensureSession>[1]) => this.resolveSessionRootContext(input),
    };
  }

  /** Prefer nested child scopes only when the hook surface provides real subagent lineage. */
  private resolveSessionRootContext(input: Parameters<typeof ensureSession>[1]): Partial<Parameters<typeof ensureSession>[1]> | undefined {
    this.pruneExpiredPendingSubagentLineage(input.observedAtMs ?? microsToMs(input.timestamp) ?? nowMicros() / 1000);
    const lineage = this.resolvePendingSubagentLineage(input);
    if (lineage) {
      // The spawn may have arrived at capacity. Give its requester the
      // first free slot, without recursively following requester chains.
      const requesterSessionKey = lineage.requesterSessionKey;
      const parentSession = !requesterSessionKey ? undefined
        : input.requesterSessionKey || this.stateValue.draining
          ? this.replaySession({ requesterSessionKey })
          : this.ensureRequesterSessionAnchor(requesterSessionKey, input.timestamp);
      return {
        childSessionKey: input.childSessionKey ?? lineage.childSessionKey,
        runId: input.runId ?? lineage.runId,
        agentId: input.agentId ?? lineage.agentId,
        scopeRole: 'subagent',
        parentHandle: parentSession?.rootHandle,
        deferRootOpen: input.deferRootOpen ?? Boolean(lineage.requesterSessionKey && !parentSession?.rootHandle),
      };
    }

    if (this.isDocumentedSubagentSessionKey(input.sessionKey ?? input.childSessionKey)) {
      return {
        scopeRole: 'subagent',
        deferRootOpen: input.deferRootOpen ?? true,
      };
    }

    return undefined;
  }

  /** Track stable parent/child lineage from subagent hooks until child session hooks can use it. */
  private trackPendingSubagentLineage(
    event: PluginHookSubagentSpawnedEvent,
    ctx: PluginHookSubagentContext,
    observedAtMs: number,
  ): void {
    this.pruneExpiredPendingSubagentLineage(observedAtMs);
    const requesterSessionKey = ctx.requesterSessionKey?.trim();
    const childSessionKey = (ctx.childSessionKey ?? event.childSessionKey)?.trim();
    if (!requesterSessionKey || !childSessionKey) {
      return;
    }

    // Preserve accepted spawns until expiry, even before the first child
    // hook. Refusing a new key also makes run-only inference uncertain.
    if (!this.pendingSubagentLineageByChildSessionKey.has(childSessionKey) &&
        this.pendingSubagentLineageByChildSessionKey.size >= 512) {
      this.stateValue.counters.capacityDrops += 1;
      this.incompleteLineageUntil = Math.max(this.incompleteLineageUntil,
        observedAtMs + this.config.correlation.recordTtlMs);
      return;
    }
    this.pendingSubagentLineageByChildSessionKey.set(childSessionKey, {
      childSessionKey,
      requesterSessionKey,
      runId: ctx.runId ?? event.runId,
      agentId: event.agentId,
      observedAtMs,
    });
  }

  /** Resolve the requester session if it exists, or seed a deferred lazy root placeholder for later promotion. */
  private ensureRequesterSessionAnchor(requesterSessionKey: string | undefined, timestampMicros?: number): SessionState | undefined {
    const trimmedRequesterSessionKey = requesterSessionKey?.trim();
    if (!trimmedRequesterSessionKey) {
      return undefined;
    }

    return (
      this.replaySession({ requesterSessionKey: trimmedRequesterSessionKey }) ??
      this.ensureSession({
        sessionKey: trimmedRequesterSessionKey,
        requesterSessionKey: trimmedRequesterSessionKey,
        source: 'lazy_session',
        timestamp: timestampMicros,
        observedAtMs: (timestampMicros ?? nowMicros()) / 1000,
        deferRootOpen: true,
      })
    );
  }

  /** Open a deferred child session root once the requester scope is known. */
  private promoteDeferredSubagentSession(childSessionKey: string, requester?: SessionState): void {
    const session = this.replaySession({ sessionKey: childSessionKey, childSessionKey });
    if (!session) {
      return;
    }

    this.materializeDeferredSessionRoot(session, requester);
  }

  /** Promote any deferred child sessions waiting on a requester root once it exists. */
  private promoteDeferredSubagentSessionsForRequester(requester: SessionState): void {
    // session_start already resolved the explicit owner. Looking it up by
    // key again would lose that evidence during an overlapping retirement.
    const trimmedRequesterSessionKey = requester.sessionKey?.trim();
    if (!trimmedRequesterSessionKey) return;
    for (const lineage of this.pendingSubagentLineageByChildSessionKey.values()) {
      if (lineage.requesterSessionKey === trimmedRequesterSessionKey) {
        this.promoteDeferredSubagentSession(lineage.childSessionKey, requester);
      }
    }
  }

  /** Materialize one deferred session root with nested lineage when available. */
  private materializeDeferredSessionRoot(session: SessionState, requester?: SessionState): void {
    if ((session.rootHandle && !session.pendingRootOpen) || session.rootClosed) {
      return;
    }

    const now = nowMicros() / 1000;
    this.pruneExpiredPendingSubagentLineage(now);
    let lineage: PendingSubagentLineage | undefined;
    let parentSession: SessionState | undefined;
    if (session.cleanup) {
      const retry = this.retryParents.get(session);
      const parent = retry?.parent.deref();
      if (retry && parent && now - retry.lineage.observedAtMs <= this.config.correlation.recordTtlMs &&
          this.stateValue.sessions.get(parent.ownerKey) === parent && acceptsReplay(parent)) {
        lineage = retry.lineage;
        parentSession = parent;
      }
    } else {
      lineage = this.resolvePendingSubagentLineage({ sessionId: session.sessionId, sessionKey: session.sessionKey });
      if (lineage?.requesterSessionKey) {
        parentSession = requester ?? this.ensureRequesterSessionAnchor(lineage.requesterSessionKey, session.pendingRootTimestampMicros);
        if (session.closePromise && parentSession) {
          this.retryParents.set(session, { parent: new WeakRef(parentSession), lineage });
        }
      }
    }
    if (parentSession && !parentSession.rootHandle) {
      materializeSessionRoot(this.sessionManager(), parentSession, {
        sessionId: parentSession.sessionId,
        sessionKey: parentSession.sessionKey ?? lineage?.requesterSessionKey,
        source: parentSession.source,
        resumedFrom: parentSession.resumedFrom,
        timestamp: parentSession.pendingRootTimestampMicros,
      });
    }
    const parentHandle = parentSession?.rootHandle;

    materializeSessionRoot(this.sessionManager(), session, {
      sessionId: session.sessionId,
      sessionKey: session.sessionKey,
      runId: lineage?.runId,
      agentId: session.agentId ?? lineage?.agentId,
      source: session.source,
      resumedFrom: session.resumedFrom,
      scopeRole: session.scopeRole,
      parentHandle,
    });
  }

  /** Resolve stable subagent lineage from child session key first, then run id as a fallback. */
  private resolvePendingSubagentLineage(input: SessionLookupInput): PendingSubagentLineage | undefined {
    // An explicit session key takes precedence over a reused child run ID.
    const childSessionKey = (input.sessionKey ?? input.childSessionKey)?.trim();
    if (childSessionKey) {
      return this.pendingSubagentLineageByChildSessionKey.get(childSessionKey);
    }

    // A surviving match is not unique until evicted records have expired.
    if (!input.runId || (this.incompleteLineageUntil > 0 && nowMicros() / 1000 <= this.incompleteLineageUntil)) return undefined;
    // Removing one child's lineage cannot make a shared run unique.
    if (typeof this.stateValue.runOwners.get(input.runId) === 'object' ||
        retryOwner(this.stateValue, input.runId) !== undefined) return undefined;
    // Consult current child records only. A key can be reassigned to a
    // new run, and two live children can share a run ID.
    let match: PendingSubagentLineage | undefined;
    for (const lineage of this.pendingSubagentLineageByChildSessionKey.values()) {
      if (lineage.runId !== input.runId) continue;
      if (match) return undefined;
      match = lineage;
    }
    return match;
  }

  /** Drop stale pending lineage entries so abandoned subagent spawns do not accumulate indefinitely. */
  private pruneExpiredPendingSubagentLineage(nowMs: number): void {
    const ttlMs = this.config.correlation.recordTtlMs;
    for (const [childSessionKey, lineage] of this.pendingSubagentLineageByChildSessionKey) {
      if (nowMs - lineage.observedAtMs > ttlMs) {
        this.pendingSubagentLineageByChildSessionKey.delete(childSessionKey);
      }
    }
  }

  private replaySession(input: SessionLookupInput): SessionState | undefined {
    const session = this.resolveTrackedSession(input);
    return session && acceptsReplay(session) && !session.closePromise ? session : undefined;
  }

  /** Resolve one session through the same alias map used by the replay state. */
  private resolveTrackedSession(input: SessionLookupInput): SessionState | undefined {
    const ownerKey = resolveSessionOwnerKey(this.stateValue, input);
    return ownerKey === undefined ? undefined : this.stateValue.sessions.get(ownerKey);
  }

  /** A new requester with the same key must not inherit unpromoted children. */
  private forgetPendingSubagentLineage(session: SessionState): void {
    for (const [child, lineage] of this.pendingSubagentLineageByChildSessionKey) {
      if (this.stateValue.sessionAliases.get(child) === session.ownerKey) {
        this.pendingSubagentLineageByChildSessionKey.delete(child);
      } else if (lineage.requesterSessionKey &&
          this.stateValue.sessionAliases.get(lineage.requesterSessionKey) === session.ownerKey) {
        // Preserve the child's identity without allowing a successor to adopt it.
        delete lineage.requesterSessionKey;
      }
    }
  }

  /** Match the documented native subagent session key shape without depending on private OpenClaw internals. */
  private isDocumentedSubagentSessionKey(value?: string): value is string {
    return typeof value === 'string' && /^agent:[^:]+:subagent:/.test(value);
  }

  /** Log one warning per key to avoid noisy repeated hook failures. */
  private logBoundedWarn(key: string, message: string): void {
    const count = this.warningCounts.get(key) ?? 0;
    this.warningCounts.set(key, count + 1);
    if (count === 0) {
      this.logger.warn?.(message);
    }
  }
}

export { llmKey };

/** Expose owner-key resolution for tests without exporting the full session module. */
export function resolveBackendSessionOwnerKey(
  state: HookReplayBackendState,
  input: Parameters<typeof resolveSessionOwnerKey>[1],
): string | undefined {
  return resolveSessionOwnerKey(state, input);
}

function microsToMs(timestampMicros: number | undefined): number | undefined {
  return timestampMicros === undefined ? undefined : Math.trunc(timestampMicros / 1000);
}

/** Build the lifecycle summary stored as the session_end mark payload. */
function sessionEndSummary(event: PluginHookSessionEndEvent): JsonRecord {
  return toJsonRecord({
    sessionId: event.sessionId,
    sessionKey: event.sessionKey,
    messageCount: event.messageCount,
    durationMs: event.durationMs,
    reason: event.reason,
    transcriptArchived: event.transcriptArchived,
    nextSessionId: event.nextSessionId,
    nextSessionKey: event.nextSessionKey,
  });
}
