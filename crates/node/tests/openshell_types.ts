// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { openshell, type Json } from '../dist/index.js';

export function registerChecks(name: string): void {
  openshell.registerCheck(name, (input: Json): Json => ({ decision: { action: 'allow' }, input }));
  openshell.registerCheck(
    `${name}-async`,
    async (input: Json): Promise<Json> => ({ decision: { action: 'allow' }, input }),
  );
  const removed: boolean = openshell.deregisterCheck(name);
  void removed;
}

export async function startService(name: string): Promise<openshell.Service> {
  const service: openshell.Service = await openshell.start('127.0.0.1:0', { http_request: name });
  const address: string = service.address;
  const closed: Promise<void> = service.close();
  void address;
  await closed;
  return service;
}

// @ts-expect-error The registration name must be a string.
openshell.registerCheck(123, () => ({ decision: { action: 'allow' } }));
// @ts-expect-error A callback result must be JSON-compatible.
openshell.registerCheck('invalid-result', () => undefined);
// @ts-expect-error Starting a listener requires its configuration argument.
openshell.start('127.0.0.1:0');
