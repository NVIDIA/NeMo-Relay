// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * OpenClaw plugin entry point.
 *
 * This file should stay small: it declares the public plugin metadata and hands
 * registration to the runtime-state module, where lifecycle and hook wiring live.
 */
import type { OpenClawPluginEntry } from './src/openclaw-api.js';

import { nemoRelayConfigSchema } from './src/config.js';
import { registerNemoRelayPlugin } from './src/runtime-state.js';

const nemoRelayPluginEntry: OpenClawPluginEntry = {
  id: 'nemo-relay',
  name: 'NeMo Relay Observability',
  description: 'ATIF and typed OpenTelemetry telemetry through NeMo Relay',
  configSchema: nemoRelayConfigSchema,
  register(api) {
    registerNemoRelayPlugin(api);
  },
};

export default nemoRelayPluginEntry;
