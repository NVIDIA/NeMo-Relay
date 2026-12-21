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

import { ExecutionPolicy } from './execution-policy.js';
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
type Running = { kind: 'running'; backend: HookReplayBackend; policy: ExecutionPolicy };
type Drain = {
  kind: 'stopping';
  backend: HookReplayBackend | undefined;
  target: HookReplayBackendStatus;
  promise: Promise<void>;
};
type Lifecycle =
  | { kind: 'idle' | 'stopped' }
  | { kind: 'starting'; promise: Promise<Running | undefined> }
  | Running
  | Drain
  | { kind: 'cleanupFailed'; backend: HookReplayBackend | undefined; target: HookReplayBackendStatus };

/** Owns one plugin runtime instance across OpenClaw service start/stop cycles. */
export class NemoRelayRuntimeState {
  private readonly api: OpenClawPluginApi;
  private readonly config: NemoRelayHookBackendConfig;
  private readonly moduleLoader: NemoRelayModuleLoader;
  private loadPromise: Promise<NemoRelayModules> | undefined;
  private lifecycle: Lifecycle = { kind: 'idle' };
  private get backendValue(): HookReplayBackend | undefined {
    return this.lifecycle.kind === 'running' ? this.lifecycle.backend : undefined;
  }

  private statusValue: HookReplayBackendStatus = { state: 'not_initialized' };
  private pluginHostActivation: PluginHostActivation | undefined;
  private get policy(): ExecutionPolicy | undefined {
    return this.lifecycle.kind === 'running' ? this.lifecycle.policy : undefined;
  }
  private initializedPluginHost = false;
  private pluginHostOutputsHealthy = false;
  private toolHookRegistered = false;
  private modelHookRegistered = false;
  private get modelPermission(): 'disabled' | 'missing' | 'granted' {
    const hooks = this.api.config?.plugins?.entries?.['nemo-relay']?.hooks;
    if (hooks?.allowModelRequest !== true) return 'disabled';
    return hooks.allowConversationAccess === true && hooks.allowPromptModification !== false ? 'granted' : 'missing';
  }
  private modelChecks = 0;
  private modelBlocks = 0;
  private checks = 0;
  private blocked = 0;
  // gateway_stop precedes the final hooks and service stop.
  private gatewayStopping = false;
  private beforeExitListener?: () => void;
  private unavailableLogged = false;
  private missingStartContextLogged = false;
  private lastStartContext?: StartContext;
  private lastCounters?: HookReplayCounters;
  private lastOutputs?: ReturnType<typeof createHealthSnapshot>['outputs'];
  private stopGeneration = 0;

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
    const backendState = 'backend' in this.lifecycle ? this.lifecycle.backend?.state() : undefined;
    const snapshot = createHealthSnapshot({
      status: this.statusValue,
      resolvedConfig: this.pluginHostActivation?.report.resolved_config,
      modelChecks: {
        permission: this.modelPermission,
        registered: this.modelHookRegistered,
        ready: this.modelHookRegistered && this.modelPermission === 'granted' && this.policy !== undefined,
        checks: this.modelChecks,
        blocked: this.modelBlocks,
      },
      toolChecks: {
        registered: this.toolHookRegistered,
        required: this.config.requireToolChecks,
        ready: this.toolHookRegistered && this.policy !== undefined,
        checks: this.checks,
        blocked: this.blocked,
      },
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
    if (!this.pluginHostActivation && this.lastOutputs) snapshot.outputs = { ...this.lastOutputs };
    return snapshot;
  }

  /** Start NeMo Relay modules, generic plugins, and the hook replay backend. */
  async start(ctx: StartContext): Promise<void> {
    const generation = this.stopGeneration;
    if (this.lifecycle.kind === 'stopping') await this.lifecycle.promise;
    if (generation !== this.stopGeneration) return;
    if (this.lifecycle.kind === 'cleanupFailed') {
      // Preserve lazy restart eligibility even if this explicit retry fails.
      await this.stopWithStatus('retry_teardown', ctx.logger, this.lifecycle.target);
      if (generation !== this.stopGeneration) return;
      if (this.lifecycle.kind === 'cleanupFailed') throw new Error('NeMo Relay teardown is incomplete');
    }
    this.gatewayStopping = false;
    this.lastStartContext = copyStartContext(ctx);
    this.missingStartContextLogged = false;
    if (this.lifecycle.kind === 'starting') {
      await this.lifecycle.promise;
      return;
    }
    if (this.lifecycle.kind === 'running' || this.pluginHostActivation) return;
    const starting = { kind: 'starting' as const, promise: this.startInternal(ctx) };
    this.lifecycle = starting;
    try {
      const running = await starting.promise;
      if (this.lifecycle === starting) this.lifecycle = running ?? { kind: 'idle' };
    } finally {
      if (this.lifecycle === starting) this.lifecycle = { kind: 'idle' };
    }
  }

  /** Do the startup work behind a single-flight guard. */
  private async startInternal(ctx: StartContext): Promise<Running | undefined> {
    delete this.lastCounters;
    delete this.lastOutputs;
    // A transient load failure can trigger a retry within the same runtime.
    if (this.statusValue.state === 'stopped' ||
        (this.statusValue.state === 'not_initialized' && this.statusValue.reason === 'restart')) {
      this.checks = this.blocked = 0;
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

    const backend = new HookReplayBackend({
      nf: modules.nf,
      config: this.config,
      logger: ctx.logger,
      agentVersion: ctx.agentVersion,
    });
    this.registerBeforeExit(ctx.logger);
    this.statusValue =
      degradedReason === undefined ? { state: 'ready' } : { state: 'degraded', reason: degradedReason };
    return { kind: 'running', backend, policy: new ExecutionPolicy(modules.nf) };
  }

  /** Finalize the runtime at service stop or process exit. */
  async stop(reason: string, logger?: PluginLogger): Promise<void> {
    // A later explicit stop supersedes starts queued behind an earlier drain.
    this.stopGeneration += 1;
    await this.stopWithStatus(reason, logger, { state: 'stopped', reason });
  }

  /** Shared stop implementation that controls the final health status. */
  private async stopWithStatus(
    reason: string,
    logger: PluginLogger | undefined,
    finalStatus: HookReplayBackendStatus,
  ): Promise<void> {
    const prior = this.lifecycle;
    if (prior.kind === 'stopping') {
      if (finalStatus.state === 'stopped') prior.target = finalStatus;
      return prior.promise;
    }
    if (prior.kind === 'stopped') return;
    const drain: Drain = {
      kind: 'stopping', target: finalStatus, promise: Promise.resolve(),
      backend: 'backend' in prior ? prior.backend : undefined,
    };
    this.lifecycle = drain;
    drain.promise = this.drainRuntime(drain, prior, reason, logger ?? this.api.logger);
    return drain.promise;
  }

  private async drainRuntime(drain: Drain, prior: Lifecycle, reason: string, log: PluginLogger): Promise<void> {
    if (prior.kind === 'starting') {
      const running = await prior.promise.catch(() => {
        log.warn?.('failed to finish NeMo Relay startup before stop');
        return undefined;
      });
      drain.backend = running?.backend;
    }
    this.statusValue = { state: 'stopping' };
    this.removeBeforeExitListener();
    if (drain.backend) {
      try {
        try {
          await drain.backend.drainForGatewayStop(reason);
        } catch (error) {
          // Restart may receive no subsequent service start. Retry once.
          if (drain.target.state !== 'not_initialized' || prior.kind === 'cleanupFailed') throw error;
          await drain.backend.drainForGatewayStop(reason);
        }
      } catch {
        this.pluginHostOutputsHealthy = false;
        this.statusValue = { state: 'degraded', reason: 'failed to stop NeMo Relay hook backend' };
        this.lifecycle = { kind: 'cleanupFailed', backend: drain.backend, target: drain.target };
        log.warn?.(this.statusValue.reason);
        return;
      } finally {
        this.lastCounters = { ...drain.backend.state().counters };
      }
      drain.backend = undefined;
    }

    let pluginHostCloseFailure: string | undefined;
    if (this.pluginHostActivation) {
      try {
        // Keep only the four public output states across host disposal.
        this.lastOutputs = this.health().outputs;
        await this.pluginHostActivation.close();
      } catch {
        this.pluginHostOutputsHealthy = false;
        pluginHostCloseFailure = 'failed to close NeMo Relay plugin host';
        log.warn?.(pluginHostCloseFailure);
      }
      if (pluginHostCloseFailure === undefined) {
        this.pluginHostActivation = undefined;
        this.initializedPluginHost = false;
        this.pluginHostOutputsHealthy = false;
      }
    }

    if (pluginHostCloseFailure) {
      this.statusValue = { state: 'degraded', reason: pluginHostCloseFailure };
      this.lifecycle = { kind: 'cleanupFailed', backend: undefined, target: drain.target };
    } else {
      this.statusValue = drain.target;
      this.lifecycle = { kind: drain.target.state === 'stopped' ? 'stopped' : 'idle' };
    }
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

    // Restart cleanup permits lazy startup. Terminal cleanup cancels queued starts.
    if (ctx.reason !== 'restart') this.stopGeneration += 1;
    else this.gatewayStopping = false;
    await this.stopWithStatus(
      ctx.reason,
      this.api.logger,
      ctx.reason === 'restart'
        ? { state: 'not_initialized', reason: 'restart' }
        : { state: 'stopped', reason: ctx.reason },
    );
  }

  private async resumeRestartDrain(): Promise<void> {
    const state = this.lifecycle;
    if (state.kind === 'cleanupFailed' && state.target.state === 'not_initialized' && !this.gatewayStopping) {
      await this.stopWithStatus('restart', this.api.logger, state.target);
    } else if (state.kind === 'stopping' && state.target.state === 'not_initialized') {
      await state.promise;
    }
  }

  private async backendForHook(workspaceDir?: string): Promise<HookReplayBackend | undefined> {
    await this.ensureStarted(workspaceDir);
    return this.backendValue;
  }

  private async ensureStarted(workspaceDir?: string): Promise<void> {
    if (this.lifecycle.kind === 'cleanupFailed' || this.lifecycle.kind === 'stopping') await this.resumeRestartDrain();
    if (this.backendValue) return;

    // During gateway shutdown, only the existing backend may accept final hooks.
    if (this.gatewayStopping || (this.lifecycle.kind !== 'idle' && this.lifecycle.kind !== 'starting')) return;

    const startContext = this.lastStartContext ?? this.startContextFromRuntime(workspaceDir);
    if (!startContext) {
      if (!this.missingStartContextLogged) {
        this.api.logger.warn?.('nemo-relay skipped hook replay because OpenClaw service start context is unavailable');
        this.missingStartContextLogged = true;
      }
      return undefined;
    }

    // Retry transient load failures at service start, never on every hook.
    if (this.statusValue.state === 'degraded') return undefined;
    await this.start(startContext);
  }

  /** Run a synchronous hook against the backend with fail-open replay handling. */
  private async replayWithBackend(
    label: string,
    workspaceDir: string | undefined,
    emit: (backend: HookReplayBackend) => void,
  ): Promise<void> {
    const backend = await this.backendForHook(workspaceDir);
    if (!backend || backend !== this.backendValue) {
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
    if (!backend || backend !== this.backendValue) {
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
      this.gatewayStopping = true;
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
        let policy: ExecutionPolicy | undefined;
        try {
          // A previously registered hook can outlive its conversation grant.
          if (this.modelPermission !== 'granted') throw new Error('Model permission withdrawn');
          // A missing payload cannot be checked. Never turn it into a string
          // that a content-based guardrail could mistake for valid input.
          const payload = event.payload;
          if (payload == null) throw new Error('Missing model payload');
          await this.ensureStarted(ctx.workspaceDir);
          policy = this.policy;
          if (!policy) throw new Error('Model checks unavailable');
          // Permission can change while lazy initialization is pending.
          if (this.modelPermission !== 'granted') throw new Error('Model permission withdrawn');
          if (event.payload !== payload) throw new Error('Model payload replaced during startup');
          this.modelChecks += 1;
          const verifyInput = await policy.model(payload, this.backendValue?.trackedStack(ctx));
          if (policy !== this.policy || this.modelPermission !== 'granted' || event.payload !== payload) {
            throw new Error('Model policy changed during check');
          }
          verifyInput();
        } catch {
          if (!policy || policy === this.policy) this.modelBlocks += 1;
          // OpenClaw stops dispatch when this awaited hook rejects.
          throw new Error('NeMo Relay model check unavailable or denied execution');
        }
      }, { priority: Number.MIN_SAFE_INTEGER });
      this.modelHookRegistered = true;
    }

    this.api.on('before_tool_call', async (event, ctx) => {
      // Pin active enforcement before teardown can detach it at an await.
      let policy = this.policy;
      try {
        if (!policy) {
          await this.ensureStarted(undefined);
          policy = this.policy;
        }
        if (!policy) {
          if (this.config.requireToolChecks || this.gatewayStopping || this.lifecycle.kind === 'cleanupFailed' ||
              this.lifecycle.kind === 'stopping') {
            this.blocked += 1;
            return { block: true, blockReason: 'NeMo Relay guardrails unavailable' };
          }
          return;
        }
        this.checks += 1;
        await policy.tool(event, this.backendValue?.trackedStack({
          sessionId: ctx.sessionId, sessionKey: ctx.sessionKey, runId: event.runId ?? ctx.runId,
        }));
        if (policy !== this.policy) throw new Error('Tool policy changed during check');
      } catch {
        if (!policy || policy === this.policy) this.blocked += 1;
        return { block: true, blockReason: 'NeMo Relay tool check failed or denied execution' };
      }
    });

    this.toolHookRegistered = true;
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
