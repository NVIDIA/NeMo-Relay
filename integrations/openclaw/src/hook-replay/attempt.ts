// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { ReplayOutput } from './messages.js';
import type { AssistantMessageRecord, ModelCallRecord, ReplayTurn } from './session.js';

type SummaryPlan =
  | { kind: 'direct' }
  | { kind: 'adopt'; write: AssistantMessageRecord; replayEarlier: boolean }
  | { kind: 'transcript'; last?: AssistantMessageRecord }
  | { kind: 'after-writes'; writes: AssistantMessageRecord[]; toolLoop: boolean; waitForEnd: boolean };

/** Decide which evidence represents the current attempt before touching the
 * native stack. A summary may describe one call or an entire tool loop. */
export function planSummary(turn: ReplayTurn, event: ReplayOutput, timings: ModelCallRecord[]): SummaryPlan {
  const writes = turn.pending.filter(w => w.model === event.model && w.provider === event.provider);
  const last = writes.at(-1);
  if (!last) return { kind: 'direct' };
  const text = event.hasText ?? event.assistantTexts.some(Boolean);
  const tools = event.hasTools ?? Boolean(event.assistantToolCalls?.length);
  const available = timings.filter(t => !t.consumed && t.outcome !== 'error');
  const final = last === turn.pending.at(-1);
  if (!text && !tools && final) {
    if (turn.pending.length === 1 && !timings.length) {
      return { kind: 'adopt', write: last, replayEarlier: false };
    }
    if (turn.pending.length > 1 && !last.hasTools && last.assistantTexts.some(Boolean) &&
        available.length !== writes.length) {
      return { kind: 'adopt', write: last, replayEarlier: true };
    }
  }
  const complete = available.every(t => t.outcome === 'completed');
  if (text && !tools && writes.every(w => w.hasTools) && complete && available.length >= writes.length) {
    return { kind: 'after-writes', writes, toolLoop: true, waitForEnd: available.length === writes.length };
  }
  if ((turn.pending.length > 1 || !text) && available.length === writes.length) {
    return final ? { kind: 'transcript', last } : { kind: 'transcript' };
  }
  if (text && complete && available.length === writes.length + 1) {
    return { kind: 'after-writes', writes, toolLoop: false, waitForEnd: false };
  }
  return { kind: 'direct' };
}
