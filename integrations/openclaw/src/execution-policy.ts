// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { isDeepStrictEqual } from 'node:util';
import type { JsonValue } from 'nemo-relay-node/typed';
import type { NemoRelayRuntimeModule } from './modules.js';
import type { PluginHookBeforeToolCallEvent } from './openclaw-hook-types.js';

type Stack = ReturnType<NemoRelayRuntimeModule['createScopeStack']>;

/** Keep optional object fields out of the wire payload, but never authorize
 * a lossy telemetry placeholder such as "[Circular]" or a stringified bigint.
 */
function policyInput(value: unknown, ancestors = new Set<object>()): JsonValue {
  if (value === null || typeof value === 'string' || typeof value === 'boolean') return value;
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  if (typeof value !== 'object' || ancestors.has(value)) throw new Error('Invalid policy input');
  // A serializer can replace even a plain object's entire wire value.
  if (typeof (value as { toJSON?: unknown }).toJSON === 'function') throw new Error('Custom JSON serializer');
  ancestors.add(value);
  try {
    // JSON serialization reads array indexes, not a custom iterator.
    if (Array.isArray(value)) {
      const items: JsonValue[] = [];
      for (let index = 0; index < value.length; index++) items.push(policyInput(value[index], ancestors));
      return items;
    }
    const prototype = Object.getPrototypeOf(value);
    if (prototype !== Object.prototype && prototype !== null) throw new Error('Invalid policy object');
    return Object.fromEntries(Object.entries(value)
      .filter(([, item]) => item !== undefined)
      .map(([key, item]) => [key, policyInput(item, ancestors)]));
  } finally {
    ancestors.delete(value);
  }
}

/** Check original inputs independently of capture, replay and subscriber delivery.
 * Reuse an existing scope when available. Policy-only calls get an isolated
 * stack without opening a telemetry session, including in incognito mode.
 */
export class ExecutionPolicy {
  constructor(private readonly nf: NemoRelayRuntimeModule) {}

  async model(payload: unknown, stack?: Stack): Promise<() => void> {
    const request = { headers: {}, content: policyInput(payload) };
    await this.nf.withScopeStack(stack ?? this.nf.createScopeStack(), () =>
      this.nf.llmConditionalExecution(request),
    );
    // Compare at the hook boundary, after the last asynchronous handoff.
    return () => {
      if (!isDeepStrictEqual(request.content, policyInput(payload))) {
        throw new Error('Model input changed during check');
      }
    };
  }

  async tool(event: PluginHookBeforeToolCallEvent, stack?: Stack): Promise<void> {
    const name = event.toolName;
    if (typeof name !== 'string' || !name.trim() || !event.params ||
        typeof event.params !== 'object' || Array.isArray(event.params)) {
      throw new Error('Invalid tool check input');
    }
    const args = policyInput(event.params);
    await this.nf.withScopeStack(stack ?? this.nf.createScopeStack(), () =>
      this.nf.toolConditionalExecution(name, args),
    );
    if (name !== event.toolName || !isDeepStrictEqual(args, policyInput(event.params))) {
      throw new Error('Tool input changed during check');
    }
  }
}
