// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { isRecord } from './marks.js';

type ReplayUsage = Record<string, number | { cached_tokens: number }>;

/** Normalize provider usage into NeMo Relay token and cost fields. */
export function mapUsage(usage: unknown): ReplayUsage | undefined {
  if (!isRecord(usage)) {
    return undefined;
  }
  const mapped: ReplayUsage = {};
  const input =
    numberField(usage, 'input') ??
    numberField(usage, 'prompt_tokens') ??
    numberField(usage, 'input_tokens') ??
    numberField(usage, 'inputTokens');
  const output =
    numberField(usage, 'output') ??
    numberField(usage, 'completion_tokens') ??
    numberField(usage, 'output_tokens') ??
    numberField(usage, 'outputTokens');
  const cacheRead =
    numberField(usage, 'cacheRead') ??
    numberField(usage, 'cache_read_tokens') ??
    numberField(usage, 'cache_read_input_tokens') ??
    nestedNumberField(usage, 'input_tokens_details', 'cached_tokens') ??
    nestedNumberField(usage, 'prompt_tokens_details', 'cached_tokens');
  const cacheWrite =
    numberField(usage, 'cacheWrite') ??
    numberField(usage, 'cache_write_tokens') ??
    numberField(usage, 'cache_creation_input_tokens');
  const total =
    numberField(usage, 'total') ??
    numberField(usage, 'totalTokens') ??
    numberField(usage, 'total_tokens');
  // OpenClaw and Anthropic report uncached input separately. OpenAI's
  // prompt count already includes the nested cached-token detail.
  const separateCache = numberField(usage, 'input') !== undefined ||
    numberField(usage, 'cache_read_input_tokens') !== undefined ||
    numberField(usage, 'cache_creation_input_tokens') !== undefined;
  const reportedPrompt = input === undefined ? undefined :
    input + (separateCache ? (cacheRead ?? 0) + (cacheWrite ?? 0) : 0);
  // A provider may include other usage in its total. Only infer missing
  // input from the total when no explicit prompt count was supplied.
  const normalizedTotal = total !== undefined && total >= (reportedPrompt ?? 0) + (output ?? 0)
    ? total : undefined;
  const prompt = reportedPrompt ?? (normalizedTotal !== undefined && output !== undefined
    ? normalizedTotal - output : undefined);
  const costTotal = isRecord(usage.cost) ? usage.cost.total : usage.cost_usd;
  if (prompt !== undefined && Number.isSafeInteger(prompt)) {
    mapped.prompt_tokens = prompt;
  }
  if (output !== undefined) {
    mapped.completion_tokens = output;
  }
  if (cacheRead !== undefined) {
    // Chat decoding and model pricing read the nested count. Preserve the
    // flat fields for consumers of the original replay usage.
    mapped.prompt_tokens_details = { cached_tokens: cacheRead };
    mapped.cached_tokens = cacheRead;
    mapped.cache_read_tokens = cacheRead;
  }
  if (cacheWrite !== undefined) {
    mapped.cache_write_tokens = cacheWrite;
  }
  if (normalizedTotal !== undefined) {
    mapped.total_tokens = normalizedTotal;
  } else if (total === undefined && (prompt !== undefined || output !== undefined)) {
    const inferred = (prompt ?? 0) + (output ?? 0);
    if (Number.isSafeInteger(inferred)) mapped.total_tokens = inferred;
  }
  if (typeof costTotal === 'number' && Number.isFinite(costTotal) && costTotal >= 0) {
    mapped.cost_usd = costTotal;
  }
  return Object.keys(mapped).length > 0 ? mapped : undefined;
}

/** Read a nonnegative token count from a generic hook record. */
function numberField(record: Record<string, unknown>, key: string): number | undefined {
  const value = record[key];
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 ? value : undefined;
}

/** Read a finite numeric field nested one object deep from a generic hook record. */
function nestedNumberField(record: Record<string, unknown>, objectKey: string, fieldKey: string): number | undefined {
  const value = record[objectKey];
  return isRecord(value) ? numberField(value, fieldKey) : undefined;
}
