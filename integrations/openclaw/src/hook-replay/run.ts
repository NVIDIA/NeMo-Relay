// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { JsonObject as JsonRecord } from 'nemo-relay-node/typed';
import type { ModelCallRecord, ReplayTurn } from './session.js';

type RunKey = string | null;
type Phase = 'open' | 'finalizing' | 'completed' | 'recoverable';

/** Each kind of evidence has its own budget. Empty ends cannot age out
 * successful deliveries, and neither map retains model payloads. */
class Recent<K, V> extends Map<K, V> {
  constructor(private readonly limit: number) { super(); }

  override set(key: K, value: V): this {
    this.delete(key);
    super.set(key, value);
    const oldest = this.keys().next();
    if (this.size > this.limit && !oldest.done) this.delete(oldest.value);
    return this;
  }
}

/** A session reply is independent of span delivery. Keep the run's metadata
 * with its text, even when another run ends empty or sends a late reply. */
class SessionOutput {
  private readonly provisional: Recent<RunKey, JsonRecord>;
  private lastAnswer?: JsonRecord;
  private rejected = false;
  current: JsonRecord | undefined;

  constructor(limit: number) {
    this.provisional = new Recent(limit);
  }

  reject(key: RunKey): void {
    this.provisional.delete(key);
    this.rejected = true;
    delete this.lastAnswer;
    this.current = undefined;
  }

  capture(key: RunKey, value: JsonRecord, late: boolean): void {
    this.rejected = false;
    if (late) {
      this.current = { ...this.current, ...value };
      this.lastAnswer = this.current;
    } else {
      this.current = value;
      this.provisional.set(key, value);
    }
  }

  end(key: RunKey, result: JsonRecord | undefined): void {
    const pending = this.rejected ? undefined : this.provisional.get(key);
    this.provisional.delete(key);
    this.current = result?.content ? result : pending ?? result;
    // A failed next request supersedes an earlier successful turn.
    if (result?.hasError && !pending) delete this.lastAnswer;
    if (this.current?.content) {
      this.lastAnswer = this.current;
      this.rejected = false;
    }
  }

  close(): JsonRecord | undefined {
    if (this.rejected || this.current?.content) return this.current;
    return this.lastAnswer ?? Array.from(this.provisional.values()).at(-1) ?? this.current;
  }
}

/** A finalizer owns the turn and its already matched timings until delivery.
 * The index may expire independently. Shared records acknowledge native
 * success exactly once, including when a queued direct output runs first. */
export class PendingEmission {
  private readonly timings = new Set<ModelCallRecord>();

  owns(timing: ModelCallRecord): boolean {
    return this.timings.has(timing);
  }

  bind(turn: ReplayTurn, timing: ModelCallRecord): void {
    const sameModel = (item: { provider: string; model: string }) =>
      item.provider === timing.provider && item.model === timing.model;
    const owned = [...this.timings].filter(sameModel);
    if (owned.some(record => record.callId === timing.callId)) return;
    if (owned.length < turn.pending.filter(sameModel).length) this.timings.add(timing);
  }

  candidates(provider: string, model: string, indexed: ModelCallRecord[]): ModelCallRecord[] {
    const owned = [...this.timings].filter(t => t.provider === provider && t.model === model);
    return owned.concat(indexed.filter(t => !owned.some(old => old.callId === t.callId)));
  }
}

/** Only live turns consume turn slots. Finalizing turns are pinned until
 * delivery or explicit expiry. Successful and recoverable ends keep only IDs. */
export class RunReplay {
  readonly turns = new Map<RunKey, ReplayTurn>();
  readonly replies: SessionOutput;
  private readonly ended: Recent<RunKey, true>;
  readonly receipts: Recent<RunKey, 'tool' | 'answer'>;
  private latest?: RunKey;

  constructor(private readonly limit: number) {
    this.replies = new SessionOutput(limit);
    this.ended = new Recent(limit);
    this.receipts = new Recent(limit);
  }

  phase(key: RunKey): Phase {
    if (this.turns.get(key)?.finalization) return 'finalizing';
    if (this.receipts.get(key) === 'answer') return 'completed';
    if (this.receipts.has(key)) return 'recoverable';
    return this.ended.has(key) ? 'recoverable' : 'open';
  }

  competesForWrite(key: RunKey): boolean {
    const phase = this.phase(key);
    return phase === 'open' || phase === 'finalizing' || key === null;
  }

  private canAdopt(key: RunKey): boolean {
    return key !== null && this.phase(key) === 'open' && !this.turns.has(key) &&
      this.turns.has(null) && this.phase(null) !== 'finalizing';
  }

  acceptsTiming(key: RunKey): boolean {
    return this.phase(key) === 'open' && !this.turns.has(key) &&
      (this.turns.size < this.limit || this.canAdopt(key));
  }

  private adopt(key: RunKey): void {
    if (!this.canAdopt(key)) return;
    const anonymous = this.turns.get(null)!;
    this.turns.delete(null);
    this.turns.set(key, anonymous);
  }

  acquire(key: RunKey, create: () => ReplayTurn, evict: (oldest: RunKey) => void): ReplayTurn {
    this.adopt(key);
    const turn = this.turns.get(key) ?? create();
    this.turns.delete(key);
    this.turns.set(key, turn);
    if (this.turns.size > this.limit) {
      for (const [oldest, candidate] of this.turns) {
        if (candidate.finalization) continue;
        evict(oldest);
        break;
      }
    }
    return turn;
  }

  beginEnd(key: RunKey): boolean {
    const phase = this.phase(key);
    if (phase === 'finalizing') return false;
    if (key !== null && phase !== 'open' &&
        !(phase === 'recoverable' && this.replies.current?.runId === key && this.latest === key)) return false;
    this.adopt(key);
    this.latest = key;
    this.ended.set(key, true);
    const turn = this.turns.get(key);
    if (turn) turn.finalization = new PendingEmission();
    return true;
  }

  /** A tool call is an intermediate attempt. Only an emitted answer can
   * suppress recovery of a missing final response. */
  delivered(key: RunKey, turn: ReplayTurn, hasTools: boolean): void {
    turn.delivery = hasTools ? 'tool' : 'answer';
    if (this.phase(key) === 'recoverable') this.receipts.set(key, turn.delivery);
  }

  acceptsOutput(key: RunKey, tools: boolean): boolean {
    const receipt = this.receipts.get(key);
    return receipt === undefined || (receipt === 'tool' && !tools);
  }

  finish(key: RunKey, turn: ReplayTurn): void {
    if (this.turns.get(key) !== turn || !turn.finalization) return;
    this.turns.delete(key);
    this.ended.set(key, true);
    if (turn.delivery) this.receipts.set(key, turn.delivery);
  }

  /** A dropped or expired callback cannot acknowledge pending work. */
  discardUnsent(): void {
    for (const [key, turn] of this.turns) {
      if (turn.finalization) this.finish(key, turn);
    }
  }

  captureReply(key: RunKey, value: JsonRecord): void {
    this.replies.capture(key, value, this.phase(key) !== 'open');
  }

  canFinalize(key: RunKey): boolean {
    const current = this.replies.current;
    return this.phase(key) === 'open' || (key === this.latest &&
      (!current || ((current.runId ?? null) === key && !current.content)));
  }
}
