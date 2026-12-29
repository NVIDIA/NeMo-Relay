// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Health snapshot construction for the plugin gateway status method.
 *
 * Runtime state owns status transitions; this file turns that state into a
 * stable, JSON-friendly status payload for operators and tests.
 */
import type { NemoRelayHookBackendConfig } from './config.js';
import type { HookReplayBackendState } from './hook-replay/session.js';

export type HookReplayBackendStatus =
  | { state: 'not_initialized'; reason?: string }
  | { state: 'disabled'; reason?: string }
  | { state: 'ready' }
  | { state: 'degraded'; reason: string }
  | { state: 'stopping' }
  | { state: 'stopped'; reason?: string };

export type OutputHealthState = 'enabled' | 'disabled' | 'degraded';

export type NemoRelayHealthSnapshot = {
  id: 'nemo-relay';
  backend: 'hooks';
  status: HookReplayBackendStatus;
  initializedPluginHost: boolean;
  state: HookReplayBackendStatus['state'];
  modelChecks: {
    permission: 'disabled' | 'missing' | 'granted';
    registered: boolean;
    ready: boolean;
    checks: number;
    blocked: number;
  };
  toolChecks: { registered: boolean; required: boolean; ready: boolean; checks: number; blocked: number };
  outputs: {
    atof: OutputHealthState;
    atif: OutputHealthState;
    otel: OutputHealthState;
    openInference: OutputHealthState;
  };
  counters: HookReplayBackendState['counters'];
  lastError?: string;
};

/** Build a complete health payload from runtime status, configured outputs, and counters. */
export function createHealthSnapshot(params: {
  status: HookReplayBackendStatus;
  initializedPluginHost: boolean;
  pluginHostOutputsHealthy: boolean;
  config: NemoRelayHookBackendConfig;
  resolvedConfig: unknown;
  modelChecks: NemoRelayHealthSnapshot['modelChecks'];
  toolChecks: NemoRelayHealthSnapshot['toolChecks'];
  counters?: HookReplayBackendState['counters'];
}): NemoRelayHealthSnapshot {
  const resolved = asRecord(params.resolvedConfig)?.components;
  const outputs = configuredObservabilityOutputs(Array.isArray(resolved) ? resolved : params.config.plugins.components);
  const flushFailed = Boolean(params.counters?.flushFailures);
  const status: HookReplayBackendStatus = flushFailed && params.status.state === 'ready'
    ? { state: 'degraded', reason: 'Subscriber flush failed during this runtime' } : params.status;
  const lastError = status.state === 'degraded' ? status.reason : undefined;
  const pluginHostFailed = flushFailed || (params.status.state === 'degraded' && !params.pluginHostOutputsHealthy);
  return {
    id: 'nemo-relay',
    backend: 'hooks',
    status: { ...status },
    modelChecks: params.modelChecks,
    toolChecks: params.toolChecks,
    initializedPluginHost: params.initializedPluginHost,
    state: status.state,
    outputs: {
      atof: outputHealth(outputs.atof, pluginHostFailed),
      atif: outputHealth(outputs.atif, pluginHostFailed),
      otel: outputHealth(outputs.otel, pluginHostFailed),
      openInference: outputHealth(outputs.openInference, pluginHostFailed),
    },
    counters: params.counters ? { ...params.counters } : emptyCounters(),
    ...(lastError === undefined ? {} : { lastError }),
  };
}

function outputHealth(enabled: boolean, pluginHostFailed: boolean): OutputHealthState {
  if (!enabled) {
    return 'disabled';
  }
  return pluginHostFailed ? 'degraded' : 'enabled';
}

/** Inspect generic PluginConfig components for configured observability outputs. */
function configuredObservabilityOutputs(components: unknown[]): {
  atof: boolean;
  atif: boolean;
  otel: boolean;
  openInference: boolean;
} {
  const outputs = { atof: false, atif: false, otel: false, openInference: false };

  for (const component of components) {
    const record = asRecord(component);
    if (record?.kind !== 'observability' || record.enabled === false) {
      continue;
    }

    const componentConfig = asRecord(record.config);
    outputs.atof ||= sectionEnabled(componentConfig?.atof);
    outputs.atif ||= sectionEnabled(componentConfig?.atif);
    const opentelemetry = asRecord(componentConfig?.opentelemetry);
    const traces = opentelemetry?.traces ?? opentelemetry?.endpoints;
    const opentelemetryEnabled = sectionEnabled(opentelemetry);
    outputs.otel ||= opentelemetryEnabled;
    outputs.openInference ||=
      opentelemetryEnabled &&
      Array.isArray(traces) &&
      traces.some((endpoint) => asRecord(endpoint)?.type === 'openinference');
  }

  return outputs;
}

function sectionEnabled(value: unknown): boolean {
  const section = asRecord(value);
  return section?.enabled === true;
}

function asRecord(value: unknown): Record<string, unknown> | undefined {
  if (value !== null && typeof value === 'object' && !Array.isArray(value)) {
    return value as Record<string, unknown>;
  }
  return undefined;
}

/** Provide zero counters before hook replay has initialized. */
function emptyCounters(): HookReplayBackendState['counters'] {
  return {
    llmSpansReplayed: 0,
    toolSpansReplayed: 0,
    marksEmitted: 0,
    replayErrors: 0,
    skippedEvents: 0,
    capacityDrops: 0,
    oversizedPayloads: 0,
    captureSuppressed: 0,
    flushFailures: 0,
    ambiguousCalls: 0,
  };
}
