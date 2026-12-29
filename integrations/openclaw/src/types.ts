// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Shared runtime option and context types.
 */
import type { OpenClawPluginApi, OpenClawPluginServiceContext } from './openclaw-api.js';

import type { NemoRelayHookBackendConfig } from './config.js';
import type { HookReplayBackendStatus } from './health.js';
import type { NemoRelayModuleLoader } from './modules.js';

export type RuntimeStateOptions = {
  api: OpenClawPluginApi;
  config: NemoRelayHookBackendConfig;
  moduleLoader?: NemoRelayModuleLoader;
};

export type StartContext = {
  stateDir: string;
  workspaceDir?: string;
  logger: OpenClawPluginServiceContext['logger'];
  resolvePath: OpenClawPluginApi['resolvePath'];
  agentVersion: string;
};

export type RuntimeStateSnapshot = {
  status: HookReplayBackendStatus;
  initializedPluginHost: boolean;
  unavailableReason?: string;
};
