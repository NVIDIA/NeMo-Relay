// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { JsonValue, LlmRequestShape } from 'nemo-relay-node/typed';
import type { CaptureConfig, NemoRelayHookBackendConfig } from '../config.js';
import type { PluginHookLlmOutputEvent } from '../openclaw-hook-types.js';
import { isRecord, toJsonValue } from './marks.js';
import type { LlmInputRecord, ModelCallRecord } from './session.js';

// Message writes carry provider-native usage, while llm_output supplies
// OpenClaw counters. Usage is normalized at ingestion.
export type ReplayOutput = Omit<PluginHookLlmOutputEvent, 'usage'> & { usage?: unknown; hasText?: boolean; hasTools?: boolean };

/** Build the request payload passed to NeMo Relay for a replayed LLM span. */
export function buildReplayLlmRequest(
  input: LlmInputRecord,
  output: ReplayOutput,
  config: NemoRelayHookBackendConfig,
  source: string,
): LlmRequestShape {
  const messages = config.capture.includePrompts ? chatHistory(input, config.capture) : [];
  return {
    headers: {},
    content: toJsonValue({
      provider: output.provider,
      model: output.model,
      messages,
      imagesCount: input.imagesCount,
      placeholderRequest: input.placeholderRequest === true,
      source,
    }),
  };
}

export function outputToolCalls(event: ReplayOutput): unknown[] {
  const explicit = event.assistantToolCalls;
  return explicit?.length ? explicit :
    isRecord(event.lastAssistant) && event.lastAssistant.role === 'assistant' ? extractToolCalls(event.lastAssistant) : [];
}

/** Build the response payload passed to NeMo Relay for a replayed LLM span. */
export function buildReplayLlmResponse(
  event: ReplayOutput,
  timing: ModelCallRecord | undefined,
  config: NemoRelayHookBackendConfig,
): JsonValue {
  const usage = event.usage;
  const calls = outputToolCalls(event);
  const message = assistantMessage(event.assistantTexts, calls, config.capture);
  return toJsonValue({
    model: event.model,
    choices: [
      {
        index: 0,
        message,
        finish_reason: timing?.outcome === 'error' ? null : (event.hasTools || message.tool_calls) ? 'tool_calls' : 'stop',
      },
    ],
    usage,
  });
}

/** Extract textual content blocks from OpenClaw/OpenAI/Anthropic-like messages. */
export function extractTextBlocks(message: Record<string, unknown>): string[] {
  const content = message.content;
  if (typeof content === 'string' && content.length > 0) {
    return [content];
  }
  if (!Array.isArray(content)) {
    return [];
  }
  const texts: string[] = [];
  for (const item of content) {
    if (typeof item === 'string') {
      texts.push(item);
    } else if (
      isRecord(item) &&
      (item.type === undefined || item.type === 'text' || item.type === 'output_text' || item.type === 'input_text') &&
      typeof item.text === 'string'
    ) {
      texts.push(item.text);
    }
  }
  return texts;
}

/** Extract assistant tool calls from common OpenClaw/OpenAI/Anthropic message shapes. */
export function extractToolCalls(message: Record<string, unknown>): unknown[] {
  if (Array.isArray(message.toolCalls) && message.toolCalls.length) {
    return message.toolCalls;
  }
  if (Array.isArray(message.tool_calls) && message.tool_calls.length) {
    return message.tool_calls;
  }
  const content = message.content;
  if (!Array.isArray(content)) {
    return [];
  }
  return content.filter(isToolCallLike);
}

/** Identify likely tool-call content blocks across provider-specific shapes. */
function isToolCallLike(value: unknown): boolean {
  return (
    isRecord(value) &&
    (value.type === 'toolCall' ||
      value.type === 'toolcall' ||
      value.type === 'function_call' ||
      value.type === 'tool_use' ||
      value.type === 'tool-call' ||
      (value.type === undefined && (value.toolName !== undefined ||
        (value.name !== undefined && (value.arguments !== undefined || value.args !== undefined ||
          value.input !== undefined || value.params !== undefined)))))
  );
}

/** Read a non-empty string field from a generic hook record. */
export function stringField(record: Record<string, unknown>, key: string): string | undefined {
  const value = record[key];
  return typeof value === 'string' && value.length > 0 ? value : undefined;
}

/** Project only known message fields. Native hook objects may contain unfiltered copies. */
export function captureHistory(history: unknown[], capture: CaptureConfig): unknown[] {
  if (!capture.includePrompts) return [];
  const messages: unknown[] = [];

  for (const entry of history) {
    if (!isRecord(entry)) continue;
    const role = entry.role;
    const texts = extractTextBlocks(entry);
    const content = texts.join('\n');

    if (role === 'assistant') {
      messages.push(assistantMessage(texts, extractToolCalls(entry), capture));
    } else if (role === 'tool' || role === 'toolResult') {
      messages.push({
        role: 'tool',
        tool_call_id: stringField(entry, 'tool_call_id') ?? stringField(entry, 'toolCallId') ?? '',
        content: capture.stripToolResults
          ? '{"stripped":true}'
          : isRecord(entry.content) ? JSON.stringify(toJsonValue(entry.content)) : content,
      });
    } else if (role === 'user' || role === 'system' || role === 'developer') {
      messages.push({ role, content });
    }
  }
  return messages;
}

function chatHistory(input: LlmInputRecord, capture: CaptureConfig): unknown[] {
  const messages = captureHistory(input.historyMessages, capture);
  const last = messages.at(-1);
  const lastUser = isRecord(last) && last.role === 'user' ? last.content : undefined;
  const first = messages[0];
  if (input.systemPrompt && !(isRecord(first) && first.role === 'system' && first.content === input.systemPrompt)) {
    messages.unshift({ role: 'system', content: input.systemPrompt });
  }
  if (input.prompt && lastUser !== input.prompt) {
    messages.push({ role: 'user', content: input.prompt });
  }
  return messages;
}

/** Use the same allowlist and capture decisions for a completion and its later history. */
export function assistantMessage(texts: string[], calls: unknown[], capture: CaptureConfig) {
  const toolCalls = calls.flatMap((call) => {
    if (!isRecord(call)) return [];
    const fn = isRecord(call.function) ? call.function : call;
    const name = stringField(fn, 'name') ?? stringField(call, 'toolName') ?? stringField(call, 'functionName');
    if (!name) return [];
    const args = capture.stripToolArgs
      ? { stripped: true }
      : fn.arguments ?? call.arguments ?? call.args ?? call.input ?? call.params ?? {};
    return [{
      id: stringField(call, 'call_id') ?? stringField(call, 'id') ??
        stringField(call, 'tool_call_id') ?? stringField(call, 'toolCallId') ?? '',
      type: 'function',
      function: { name, arguments: typeof args === 'string' ? args : JSON.stringify(toJsonValue(args)) },
    }];
  });
  return {
    role: 'assistant',
    content: capture.includeResponses ? texts.join('\n') || null : null,
    tool_calls: toolCalls.length ? toolCalls : undefined,
  };
}
