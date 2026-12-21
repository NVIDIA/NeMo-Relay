// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Runtime lifecycle coordinator for the OpenClaw plugin.
 *
 * This module validates config, lazy-loads NeMo Relay Node bindings, registers
 * OpenClaw service/lifecycle/gateway surfaces, and forwards hooks to the replay
 * backend once runtime state is ready.
 */
import type {
  OpenClawPluginApi,
  OpenClawPluginServiceContext,
  PluginLogger,
  PluginRuntimeLifecycleRegistration,
} from './openclaw-api.js';

import { parseConfig } from './config.js';
import type { NemoRelayHookBackendConfig } from './config.js';
import { createHealthSnapshot, type HookReplayBackendStatus } from './health.js';
import type { HookReplayCounters } from './hook-replay/session.js';
import { HookReplayBackend } from './hooks-backend.js';
import {
  defaultNemoRelayModuleLoader,
  type ConfigDiagnostic,
  type NemoRelayModules,
  type NemoRelayModuleLoader,
  type PluginHostActivation,
} from './modules.js';
import type { RuntimeStateOptions, StartContext } from './types.js';

const SERVICE_ID = 'nemo-relay-observability';
const LIFECYCLE_ID = 'nemo-relay-observability-cleanup';
const STATUS_METHOD = 'nemoRelay.status';
type RuntimeCleanupContext = Parameters<NonNullable<PluginRuntimeLifecycleRegistration['cleanup']>>[0];
/** Owns one plugin runtime instance across OpenClaw service start/stop cycles. */
export class NemoRelayRuntimeState {
  private readonly api: OpenClawPluginApi;
  private readonly config: NemoRelayHookBackendConfig;
  private readonly moduleLoader: NemoRelayModuleLoader;
  private loadPromise: Promise<NemoRelayModules> | undefined;
  private startPromise: Promise<void> | undefined;
  private statusValue: HookReplayBackendStatus = { state: 'not_initialized' };
  private pluginHostActivation: PluginHostActivation | undefined;
  private backendValue: HookReplayBackend | undefined;
  private initializedPluginHost = false;
  private pluginHostOutputsHealthy = false;
  private get modelPermission(): 'disabled' | 'missing' | 'granted' {
    const hooks = this.api.config?.plugins?.entries?.['nemo-relay']?.hooks;
    if (hooks?.allowModelRequest !== true) return 'disabled';
    return hooks.allowConversationAccess === true && hooks.allowPromptModification !== false ? 'granted' : 'missing';
  }
  private modelChecks = 0;
  private modelBlocks = 0;
  private started = false;
  private hookStartupAllowed = true;
  private beforeExitListener?: () => void;
  private unavailableLogged = false;
  private missingStartContextLogged = false;
  private lastStartContext?: StartContext;
  private lastCounters?: HookReplayCounters;

  constructor(options: RuntimeStateOptions) {
    this.api = options.api;
    this.config = options.config;
    this.moduleLoader = options.moduleLoader ?? defaultNemoRelayModuleLoader;
  }

  /** Return the current coarse backend status. */
  status(): HookReplayBackendStatus {
    return this.statusValue;
  }

  /** Build the operator-facing health payload served through the gateway method. */
  health() {
    const backendState = this.backendValue?.state();
    return createHealthSnapshot({
      status: this.statusValue,
      modelChecks: { checks: this.modelChecks, blocked: this.modelBlocks },
      initializedPluginHost: this.initializedPluginHost,
      pluginHostOutputsHealthy: this.pluginHostOutputsHealthy,
      config: this.config,
      ...(backendState === undefined
        ? this.lastCounters === undefined
          ? {}
          : { counters: this.lastCounters }
        : {
            counters: backendState.counters,
          }),
    });
  }

  /** Start NeMo Relay modules, generic plugins, and the hook replay backend. */
  async start(ctx: StartContext): Promise<void> {
    this.hookStartupAllowed = true;
    this.lastStartContext = copyStartContext(ctx);
    this.missingStartContextLogged = false;

    if (this.started || this.statusValue.state === 'ready' || this.statusValue.state === 'degraded') {
      return;
    }

    if (this.startPromise) {
      await this.startPromise;
      return;
    }

    this.startPromise = this.startInternal(ctx);
    try {
      await this.startPromise;
    } finally {
      this.startPromise = undefined;
    }
  }

  /** Do the startup work behind a single-flight guard. */
  private async startInternal(ctx: StartContext): Promise<void> {
    delete this.lastCounters;
    if (this.statusValue.state === 'stopped' || (this.statusValue.state === 'not_initialized' && this.statusValue.reason === 'restart')) {
      this.modelChecks = this.modelBlocks = 0;
    }
    this.initializedPluginHost = false;
    this.pluginHostOutputsHealthy = false;

    let modules: NemoRelayModules;
    try {
      this.loadPromise ??= this.moduleLoader();
      modules = await this.loadPromise;
    } catch {
      this.loadPromise = undefined;
      this.statusValue = { state: 'degraded', reason: 'failed to load nemo-relay-node' };
      if (!this.unavailableLogged) {
        ctx.logger.warn?.(this.statusValue.reason);
        this.unavailableLogged = true;
      }
      return;
    }

    const hostConfig = this.config.plugins as Parameters<NemoRelayModules['pluginHost']['validate']>[0];
    let degradedReason;

    const validationReport = validatePluginHostConfig(modules, hostConfig, ctx.logger);

    if (!validationReport.ok) {
      degradedReason = validationReport.reason;
      ctx.logger.warn?.(degradedReason);
    } else if (validationReport.report.config.diagnostics.some((diagnostic) => diagnostic.level === 'error')) {
      degradedReason = 'NeMo Relay plugin host config validation failed';
    } else {
      if (
        validationReport.report.config.diagnostics.some((diagnostic) => diagnostic.level === 'warning') &&
        degradedReason === undefined
      ) {
        degradedReason = 'NeMo Relay plugin host config validation produced warnings';
      }

      try {
        this.pluginHostActivation = await modules.pluginHost.initialize(hostConfig);
        const activationDiagnostics = this.pluginHostActivation.report.config.diagnostics;
        logDiagnostics(ctx.logger, activationDiagnostics);
        this.initializedPluginHost = true;
        const hasInitializationErrors = activationDiagnostics.some((diagnostic) => diagnostic.level === 'error');
        this.pluginHostOutputsHealthy = !hasInitializationErrors;
        if (hasInitializationErrors) {
          degradedReason = 'NeMo Relay plugin host initialization reported errors';
        }
      } catch {
        degradedReason = 'failed to initialize NeMo Relay plugin host';
        ctx.logger.warn?.(degradedReason);
      }
    }

    // Never replay unfiltered telemetry when a configured policy failed to start.
    if (!this.pluginHostOutputsHealthy) {
      this.statusValue = { state: 'degraded', reason: degradedReason ?? 'Plugin host unavailable' };
      if (this.pluginHostActivation) this.registerBeforeExit(ctx.logger);
      return;
    }

    this.backendValue = new HookReplayBackend({
      nf: modules.nf,
      config: this.config,
      logger: ctx.logger,
      agentVersion: ctx.agentVersion,
    });
    this.registerBeforeExit(ctx.logger);
    this.started = true;
    this.statusValue =
      degradedReason === undefined ? { state: 'ready' } : { state: 'degraded', reason: degradedReason };
  }

  /** Finalize the runtime at service stop or process exit. */
  async stop(reason: string, logger?: PluginLogger): Promise<void> {
    await this.stopWithStatus(reason, logger, { state: 'stopped', reason });
  }

  /** Shared stop implementation that controls the final health status. */
  private async stopWithStatus(
    reason: string,
    logger: PluginLogger | undefined,
    finalStatus: HookReplayBackendStatus,
  ): Promise<void> {
    this.hookStartupAllowed = false;
    if (
      this.statusValue.state === 'stopped' ||
      this.statusValue.state === 'disabled' ||
      this.statusValue.state === 'stopping'
    ) {
      return;
    }

    if (this.startPromise) {
      await this.startPromise.catch(() => {
        const log = logger ?? this.api.logger;
        log.warn?.('failed to finish NeMo Relay startup before stop');
      });
    }

    this.statusValue = { state: 'stopping' };
    const log = logger ?? this.api.logger;
    this.removeBeforeExitListener();

    try {
      await this.backendValue?.drainForGatewayStop(reason);
    } catch {
      log.warn?.('failed to stop NeMo Relay hook backend');
    }
    const backendState = this.backendValue?.state();
    if (backendState) {
      this.lastCounters = { ...backendState.counters };
    }
    this.backendValue = undefined;

    let pluginHostCloseFailure: string | undefined;
    if (this.pluginHostActivation) {
      try {
        await this.pluginHostActivation.close();
      } catch {
        pluginHostCloseFailure = 'failed to close NeMo Relay plugin host';
        log.warn?.(pluginHostCloseFailure);
      }
      if (pluginHostCloseFailure === undefined) {
        this.pluginHostActivation = undefined;
        this.initializedPluginHost = false;
        this.pluginHostOutputsHealthy = false;
      }
    }

    this.started = false;
    this.statusValue =
      pluginHostCloseFailure === undefined ? finalStatus : { state: 'degraded', reason: pluginHostCloseFailure };
  }

  /** Handle OpenClaw runtime lifecycle cleanup for either a session or the backend. */
  async cleanup(ctx: RuntimeCleanupContext): Promise<void> {
    if (ctx.sessionKey !== undefined || ctx.runId !== undefined) {
      await this.backendValue?.cleanupSession({
        reason: ctx.reason,
        ...(ctx.sessionKey === undefined ? {} : { sessionKey: ctx.sessionKey }),
        ...(ctx.runId === undefined ? {} : { runId: ctx.runId }),
      });
      return;
    }

    await this.stopWithStatus(
      ctx.reason,
      this.api.logger,
      ctx.reason === 'restart'
        ? { state: 'not_initialized', reason: 'restart' }
        : { state: 'stopped', reason: ctx.reason },
    );
    if (ctx.reason === 'restart' && this.statusValue.state === 'not_initialized') {
      this.hookStartupAllowed = true;
    }
  }

  /** Return a backend for a hook, lazily starting from runtime context if needed. */
  private async backendForHook(workspaceDir?: string): Promise<HookReplayBackend | undefined> {
    if (this.backendValue) {
      return this.backendValue;
    }

    // During gateway shutdown, only the existing backend may accept final hooks.
    if (
      !this.hookStartupAllowed ||
      this.statusValue.state === 'disabled' ||
      this.statusValue.state === 'stopping' ||
      this.statusValue.state === 'stopped'
    ) {
      return undefined;
    }

    const startContext = this.lastStartContext ?? this.startContextFromRuntime(workspaceDir);
    if (!startContext) {
      if (!this.missingStartContextLogged) {
        this.api.logger.warn?.('nemo-relay skipped hook replay because OpenClaw service start context is unavailable');
        this.missingStartContextLogged = true;
      }
      return undefined;
    }

    await this.start(startContext);
    return this.backendValue;
  }

  /** Run a synchronous hook against the backend with fail-open replay handling. */
  private async replayWithBackend(
    label: string,
    workspaceDir: string | undefined,
    emit: (backend: HookReplayBackend) => void,
  ): Promise<void> {
    const backend = await this.backendForHook(workspaceDir);
    if (!backend) {
      return;
    }

    backend.safeReplay(label, undefined, () => emit(backend));
  }

  /** Run an asynchronous hook against the backend with fail-open replay handling. */
  private async replayWithBackendAsync(
    label: string,
    workspaceDir: string | undefined,
    emit: (backend: HookReplayBackend) => Promise<void>,
  ): Promise<void> {
    const backend = await this.backendForHook(workspaceDir);
    if (!backend) {
      return;
    }

    await backend.safeReplayAsync(label, undefined, () => emit(backend));
  }

  /** Register every OpenClaw hook used by the observability backend. */
  registerHooks(): void {
    this.api.on('gateway_start', async (event, ctx) => {
      await this.replayWithBackend('gateway_start', ctx.workspaceDir, (backend) => backend.onGatewayStart(event, ctx));
    });

    this.api.on('gateway_stop', () => {
      // OpenClaw emits final session hooks before stopping plugin services.
      // Keep this backend and its exporters alive until service stop drains them.
      this.hookStartupAllowed = false;
    });

    this.api.on('session_start', async (event, ctx) => {
      await this.replayWithBackend('session_start', undefined, (backend) => backend.onSessionStart(event, ctx));
    });

    this.api.on('session_end', async (event, ctx) => {
      await this.replayWithBackendAsync('session_end', undefined, (backend) => backend.onSessionEnd(event, ctx));
    });

    this.api.on('llm_input', async (event, ctx) => {
      await this.replayWithBackend('llm_input', ctx.workspaceDir, (backend) => backend.onLlmInput(event, ctx));
    });

    this.api.on('llm_output', async (event, ctx) => {
      await this.replayWithBackend('llm_output', ctx.workspaceDir, (backend) => backend.onLlmOutput(event, ctx));
    });

    this.api.on('model_call_started', async (event, ctx) => {
      await this.replayWithBackend('model_call_started', ctx.workspaceDir, (backend) =>
        backend.onModelCallStarted(event, ctx),
      );
    });

    this.api.on('model_call_ended', async (event, ctx) => {
      await this.replayWithBackend('model_call_ended', ctx.workspaceDir, (backend) =>
        backend.onModelCallEnded(event, ctx),
      );
    });

    // This policy hook also runs for incognito requests. Never route its
    // payload through the observational hooks or return a replacement.
    if (this.modelPermission === 'granted') {
      this.api.on('before_model_request', async (event, ctx) => {
        try {
          // A previously registered hook can outlive its conversation grant.
          if (this.modelPermission !== 'granted') throw new Error('Model permission withdrawn');
          // A missing payload cannot be checked. Never turn it into a string
          // that a content-based guardrail could mistake for valid input.
          const payload = event.payload;
          if (payload == null) throw new Error('Missing model payload');
          const backend = await this.backendForHook(ctx.workspaceDir);
          if (!backend || !this.pluginHostOutputsHealthy) throw new Error('Model checks unavailable');
          // Permission can change while lazy initialization is pending.
          if (this.modelPermission !== 'granted') throw new Error('Model permission withdrawn');
          if (event.payload !== payload) throw new Error('Model payload replaced during startup');
          this.modelChecks += 1;
          const verifyInput = await backend.onBeforeModelRequest(payload, ctx);
          if (backend !== this.backendValue || this.modelPermission !== 'granted' || event.payload !== payload) {
            throw new Error('Model policy changed during check');
          }
          verifyInput();
        } catch {
          this.modelBlocks += 1;
          // OpenClaw stops dispatch when this awaited hook rejects.
          throw new Error('NeMo Relay model check unavailable or denied execution');
        }
      }, { priority: Number.MIN_SAFE_INTEGER });
    }

    this.api.on('before_tool_call', async (event, ctx) => {
      try {
        const backend = await this.backendForHook(undefined);
        if (!backend || !this.pluginHostOutputsHealthy) {
          if (this.config.requireToolChecks) {
            return { block: true, blockReason: 'NeMo Relay guardrails unavailable' };
          }
          return;
        }
        await backend.onBeforeToolCall(event, ctx);
        if (backend !== this.backendValue) throw new Error('Tool policy changed during check');
      } catch {
        return { block: true, blockReason: 'NeMo Relay tool check failed or denied execution' };
      }
    });

    this.api.on('after_tool_call', async (event, ctx) => {
      await this.replayWithBackend('after_tool_call', undefined, (backend) => backend.onAfterToolCall(event, ctx));
    });

    this.api.on('before_message_write', (event, ctx) => {
      const backend = this.backendValue;
      if (!backend) {
        return;
      }
      backend.safeReplay('before_message_write', undefined, () => backend.onBeforeMessageWrite(event, ctx));
    });

    this.api.on('agent_end', async (event, ctx) => {
      await this.replayWithBackend('agent_end', ctx.workspaceDir, (backend) => backend.onAgentEnd(event, ctx));
    });

    this.api.on('before_agent_finalize', async (event, ctx) => {
      await this.replayWithBackend('before_agent_finalize', ctx.workspaceDir, (backend) =>
        backend.onBeforeAgentFinalize(event, ctx),
      );
    });

    this.api.on('subagent_spawned', async (event, ctx) => {
      await this.replayWithBackend('subagent_spawned', undefined, (backend) => backend.onSubagentSpawned(event, ctx));
    });

    this.api.on('subagent_ended', async (event, ctx) => {
      await this.replayWithBackend('subagent_ended', undefined, (backend) => backend.onSubagentEnded(event, ctx));
    });
  }

  /** Reconstruct enough service-start context for hooks that arrive before service start. */
  private startContextFromRuntime(workspaceDir?: string): StartContext | undefined {
    try {
      const stateDir = this.api.runtime.state.resolveStateDir();
      return {
        stateDir,
        logger: this.api.logger,
        resolvePath: this.api.resolvePath,
        agentVersion: this.api.version ?? 'unknown',
        ...(workspaceDir === undefined ? {} : { workspaceDir }),
      };
    } catch {
      this.api.logger.warn?.('nemo-relay could not resolve OpenClaw runtime state dir');
      return undefined;
    }
  }

  /** Register a process beforeExit cleanup guard for local OpenClaw shutdown paths. */
  private registerBeforeExit(logger: PluginLogger): void {
    if (this.beforeExitListener) {
      return;
    }
    const listener = () => {
      void this.stop('beforeExit', logger).catch(() => {
        logger.warn?.('nemo-relay beforeExit cleanup failed');
      });
    };
    process.on('beforeExit', listener);
    this.beforeExitListener = listener;
  }

  /** Remove the beforeExit listener once normal shutdown begins. */
  private removeBeforeExitListener(): void {
    if (!this.beforeExitListener) {
      return;
    }
    process.removeListener('beforeExit', this.beforeExitListener);
    delete this.beforeExitListener;
  }
}

/** Register the NeMo Relay observability plugin with the OpenClaw plugin API. */
export function registerNemoRelayPlugin(api: OpenClawPluginApi, moduleLoader?: NemoRelayModuleLoader): void {
  if (api.registrationMode !== 'full') {
    return;
  }

  let config;
  try {
    config = parseConfig(api.pluginConfig);
  } catch {
    api.logger.warn?.('nemo-relay observability disabled because plugin config is invalid');
    return;
  }

  if (!config.enabled) {
    api.logger.info?.('nemo-relay observability disabled by plugin config');
    return;
  }

  const runtime = new NemoRelayRuntimeState(
    moduleLoader === undefined ? { api, config } : { api, config, moduleLoader },
  );

  api.registerService({
    id: SERVICE_ID,
    start: (ctx: OpenClawPluginServiceContext) =>
      runtime.start({
        stateDir: ctx.stateDir,
        logger: ctx.logger,
        resolvePath: api.resolvePath,
        agentVersion: api.version ?? 'unknown',
        ...(ctx.workspaceDir === undefined ? {} : { workspaceDir: ctx.workspaceDir }),
      }),
    stop: (ctx: OpenClawPluginServiceContext) => runtime.stop('service_stop', ctx.logger),
  });

  api.registerRuntimeLifecycle({
    id: LIFECYCLE_ID,
    description: 'Clean up NeMo Relay OpenClaw observability plugin state',
    cleanup: (ctx) => runtime.cleanup(ctx),
  });

  api.registerGatewayMethod?.(
    STATUS_METHOD,
    ({ respond }) => {
      respond(true, runtime.health());
    },
    {
      scope: 'operator.admin',
    },
  );

  runtime.registerHooks();
}

/** Validate the NeMo Relay plugin-host config and log diagnostics. */
function validatePluginHostConfig(
  modules: NemoRelayModules,
  config: Parameters<NemoRelayModules['pluginHost']['validate']>[0],
  logger: PluginLogger,
): { ok: true; report: ReturnType<NemoRelayModules['pluginHost']['validate']> } | { ok: false; reason: string } {
  try {
    const report = modules.pluginHost.validate(config);
    logDiagnostics(logger, report.config.diagnostics);
    return { ok: true, report };
  } catch {
    return {
      ok: false,
      reason: 'failed to validate NeMo Relay plugin host config',
    };
  }
}

/** Log plugin-host diagnostics at warning or info level based on severity. */
function logDiagnostics(logger: PluginLogger, diagnostics: ConfigDiagnostic[]): void {
  for (const diagnostic of diagnostics) {
    const prefix = diagnostic.component ? `${diagnostic.component}: ` : '';
    const message = `${prefix}${diagnostic.code}`;
    if (diagnostic.level === 'error') {
      logger.warn?.(message);
    } else {
      logger.info?.(message);
    }
  }
}

/** Copy service-start context so later lazy hook startup cannot mutate it. */
function copyStartContext(ctx: StartContext): StartContext {
  return {
    stateDir: ctx.stateDir,
    logger: ctx.logger,
    resolvePath: ctx.resolvePath,
    agentVersion: ctx.agentVersion,
    ...(ctx.workspaceDir === undefined ? {} : { workspaceDir: ctx.workspaceDir }),
  };
}
