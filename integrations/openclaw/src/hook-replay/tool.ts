// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Tool-call replay from OpenClaw hooks into NeMo Relay spans.
 *
 * Tool payloads can be large or sensitive, so this module applies capture policy
 * before exporting arguments/results while keeping enough metadata for debugging.
 */
import type {
  PluginHookAfterToolCallEvent,
  PluginHookToolContext,
} from '../openclaw-hook-types.js';
import { blockedToolDetails, emitMark, errorToJson, isRecord, toJsonRecord, toJsonValue } from './marks.js';
import { ensureSession, type SessionManager } from './session.js';
import { nowMicros, startMicrosFromDuration } from './correlation.js';

/** Convert one OpenClaw after_tool_call event into a NeMo Relay tool span or blocked-tool mark. */
export function replayAfterToolCall(
  manager: SessionManager,
  event: PluginHookAfterToolCallEvent,
  ctx: PluginHookToolContext,
): void {
  const endMicros = nowMicros();
  const sessionTimestamp = startMicrosFromDuration(endMicros, event.durationMs) ?? endMicros;
  const session = ensureSession(manager, {
    sessionId: ctx.sessionId,
    sessionKey: ctx.sessionKey,
    runId: event.runId ?? ctx.runId,
    agentId: ctx.agentId,
    source: 'lazy_session',
    timestamp: sessionTimestamp,
    observedAtMs: endMicros / 1000,
  });

  const { toolName, durationMs } = event;
  const toolCallId = event.toolCallId ?? ctx.toolCallId;
  const runId = event.runId ?? ctx.runId;
  const blockedDetails = blockedToolDetails(event, { runId, toolCallId });
  if (session && blockedDetails) {
    manager.emitCapturedUnderSession('openclaw.tool_blocked', session, () => {
      emitMark({
        nf: manager.nf,
        state: manager.state,
        session,
        name: 'openclaw.tool_blocked',
        data: blockedDetails,
        metadata: toJsonRecord({
          source: 'openclaw.after_tool_call',
          hook_event_name: 'after_tool_call',
          sessionId: session.sessionId,
          sessionKey: session.sessionKey,
          agentId: session.agentId,
          runId,
          toolCallId,
        }),
        timestamp: endMicros,
      });
    });
    return;
  }

  if (!session) {
    return;
  }

  const metadata = toJsonRecord({
    source: 'openclaw.after_tool_call',
    runId,
    sessionId: session.sessionId,
    sessionKey: session.sessionKey,
    agentId: session.agentId,
    toolCallId,
    durationMs,
  });
  if (manager.config.capture.stripToolArgs || manager.config.capture.stripToolResults) {
    manager.state.counters.captureSuppressed += 1;
  }
  const result = isRecord(event.result) ? event.result : undefined;
  const details = isRecord(result?.details) ? result.details : undefined;
  const nonzeroExit = toolName === 'exec' && details?.status === 'completed' &&
    typeof details.exitCode === 'number' && details.exitCode !== 0;
  const failed = nonzeroExit || event.error !== undefined || result?.isError === true ||
    details?.status === 'error' || details?.status === 'failed' || details?.status === 'approval-unavailable';
  const endMetadata = failed
    ? { ...metadata, 'otel.status_code': 'ERROR', 'error.type': 'tool_error' }
    : metadata;
  const argsPayload = toJsonValue(
    manager.config.capture.stripToolArgs
      ? { stripped: true }
      : (event.params ?? {}),
  );
  const endPayload = toJsonValue(
    manager.config.capture.stripToolResults
      ? toolDisplayPayload(event, true, failed, toolCallId)
      : event.error
        ? { ...toolDisplayPayload(event, false, failed, toolCallId), error: errorToJson(event.error), result: event.result ?? null }
        : { ...toolDisplayPayload(event, false, failed, toolCallId), result: event.result ?? null },
  );

  if (JSON.stringify([argsPayload, endPayload]).length > 65536) {
    manager.state.counters.oversizedPayloads += 1;
    manager.state.counters.skippedEvents += 1;
    return;
  }
  manager.emitCapturedUnderSession('after_tool_call', session, () => {
    const handle = manager.nf.toolCall(
      toolName,
      argsPayload,
      session.rootHandle,
      null,
      null,
      metadata,
      toolCallId ?? null,
      sessionTimestamp,
    );
    manager.nf.toolCallEnd(handle, { result: endPayload }, null, endMetadata, endMicros);
    manager.state.counters.toolSpansReplayed += 1;
  });
}

/** Build the compact default tool output shown in trace UIs. */
function toolDisplayPayload(
  event: PluginHookAfterToolCallEvent,
  stripped: boolean,
  hasError: boolean,
  toolCallId: string | undefined,
): Record<string, unknown> {
  const details = isRecord(event.result) ? event.result.details : undefined;
  const status = isRecord(details) ? details.status : undefined;
  let outcome = event.result == null ? 'outcome unknown' : 'completed';
  if (hasError) outcome = 'failed';
  else if (status === 'running') outcome = 'running';
  else if (status === 'approval-pending') outcome = 'awaiting approval';
  return {
    content: `Tool ${event.toolName} ${outcome}.`,
    openclaw: {
      toolName: event.toolName,
      toolCallId,
      durationMs: event.durationMs,
      hasError,
      stripped,
      resultKeys: stripped ? undefined : resultKeys(event.result),
    },
  };
}

/** Include result keys as a low-noise hint for opted-in tool results. */
function resultKeys(result: unknown): string[] | undefined {
  return result && typeof result === 'object' && !Array.isArray(result) ? Object.keys(result) : undefined;
}
