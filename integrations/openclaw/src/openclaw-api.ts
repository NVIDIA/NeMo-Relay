// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** Structural subset of the host API used by Relay. OpenClaw loads the plain entry object. */
import type * as Hooks from './openclaw-hook-types.js';

export type PluginLogger = {
  info(message: string): void;
  warn(message: string): void;
  error(message: string): void;
};

export type OpenClawPluginConfigSchema = {
  jsonSchema: Record<string, unknown>;
  safeParse(value: unknown):
    | { success: true; data: unknown }
    | { success: false; error: { issues: Array<{ path: string[]; message: string }> } };
};

export type OpenClawPluginServiceContext = {
  stateDir: string;
  workspaceDir?: string;
  logger: PluginLogger;
  config: unknown;
};

type HookPermissions = {
  allowModelRequest?: boolean | undefined;
  allowConversationAccess?: boolean | undefined;
  allowPromptModification?: boolean | undefined;
};

type Service = {
  id: string;
  start(context: OpenClawPluginServiceContext): Promise<void>;
  stop(context: OpenClawPluginServiceContext): Promise<void>;
};

export type PluginRuntimeLifecycleRegistration = {
  id: string;
  description: string;
  cleanup(context: { reason: string; sessionKey?: string; runId?: string }): Promise<void>;
};

type Observe<Event, Context> = (event: Event, context: Context) => void | Promise<void>;

type GatewayHandler = (request: {
  respond(ok: boolean, payload: unknown, error?: unknown): void;
}) => void;

export type OpenClawPluginApi = {
  version?: string;
  registrationMode: string;
  pluginConfig?: Record<string, unknown>;
  config?: {
    plugins?: {
      entries?: Record<string, { hooks?: HookPermissions | undefined }> | undefined;
    };
  };
  logger: PluginLogger;
  runtime: { state: { resolveStateDir(): string } };
  resolvePath(input: string): string;
  registerService(service: Service): void;
  registerRuntimeLifecycle(lifecycle: PluginRuntimeLifecycleRegistration): void;
  registerGatewayMethod(method: string, handler: GatewayHandler, options: { scope: 'operator.admin' }): void;
  on(name: 'gateway_start', handler: Observe<Hooks.PluginHookGatewayStartEvent, Hooks.PluginHookGatewayContext>): void;
  on(name: 'gateway_stop', handler: Observe<Hooks.PluginHookGatewayStopEvent, Hooks.PluginHookGatewayContext>): void;
  on(name: 'session_start', handler: Observe<Hooks.PluginHookSessionStartEvent, Hooks.PluginHookSessionContext>): void;
  on(name: 'session_end', handler: Observe<Hooks.PluginHookSessionEndEvent, Hooks.PluginHookSessionContext>): void;
  on(name: 'llm_input', handler: Observe<Hooks.PluginHookLlmInputEvent, Hooks.PluginHookAgentContext>): void;
  on(name: 'llm_output', handler: Observe<Hooks.PluginHookLlmOutputEvent, Hooks.PluginHookAgentContext>): void;
  on(name: 'model_call_started', handler: Observe<Hooks.PluginHookModelCallStartedEvent, Hooks.PluginHookAgentContext>): void;
  on(name: 'model_call_ended', handler: Observe<Hooks.PluginHookModelCallEndedEvent, Hooks.PluginHookAgentContext>): void;
  on(
    name: 'before_model_request',
    handler: (event: { payload: unknown }, context: Hooks.PluginHookAgentContext) => Promise<void>,
    options?: { priority: number },
  ): void;
  on(name: 'before_tool_call', handler: (
    event: Hooks.PluginHookBeforeToolCallEvent,
    context: Hooks.PluginHookToolContext,
  ) => Promise<{ block: boolean; blockReason: string } | undefined>): void;
  on(name: 'after_tool_call', handler: Observe<Hooks.PluginHookAfterToolCallEvent, Hooks.PluginHookToolContext>): void;
  // The host runs this hook synchronously during transcript persistence.
  on(name: 'before_message_write', handler: (
    event: Hooks.PluginHookBeforeMessageWriteEvent,
    context: Hooks.PluginHookBeforeMessageWriteContext,
  ) => undefined): void;
  on(name: 'agent_end', handler: Observe<Hooks.PluginHookAgentEndEvent, Hooks.PluginHookAgentContext>): void;
  on(name: 'before_agent_finalize', handler: Observe<Hooks.PluginHookBeforeAgentFinalizeEvent, Hooks.PluginHookAgentContext>): void;
  on(name: 'subagent_spawned', handler: Observe<Hooks.PluginHookSubagentSpawnedEvent, Hooks.PluginHookSubagentContext>): void;
  on(name: 'subagent_ended', handler: Observe<Hooks.PluginHookSubagentEndedEvent, Hooks.PluginHookSubagentContext>): void;
};

export type OpenClawPluginEntry = {
  id: string;
  name: string;
  description: string;
  configSchema: OpenClawPluginConfigSchema;
  register(api: OpenClawPluginApi): void;
};
