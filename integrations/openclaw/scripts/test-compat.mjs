// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { execFileSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import path from 'node:path';

const { openclaw } = JSON.parse(readFileSync('package.json', 'utf8'));
const tsc = createRequire(import.meta.url).resolve('typescript/bin/tsc');
const modelHost = process.env.OPENCLAW_TEST_MODEL_HOST || 'latest';
for (const version of [openclaw.compat.minGatewayVersion, modelHost]) {
  const dir = mkdtempSync(path.join(tmpdir(), 'relay-host-'));
  try {
    execFileSync('npm', ['install', '--prefix', dir, '--ignore-scripts', '--no-audit', '--no-fund', 'openclaw@' + version], {
      stdio: 'inherit',
    });
    const host = path.join(dir, 'node_modules/openclaw');
    console.log('Testing OpenClaw', JSON.parse(readFileSync(path.join(host, 'package.json'), 'utf8')).version);
    // Type-check the public package export from the same tarball the gateway loads.
    const packed = execFileSync('npm', ['pack', '--ignore-scripts', '--json', '--pack-destination', dir],
      { encoding: 'utf8' });
    const archive = path.join(dir, JSON.parse(packed)[0].filename);
    const plugin = path.join(dir, 'node_modules/nemo-relay-openclaw');
    mkdirSync(plugin);
    execFileSync('tar', ['-xzf', archive, '-C', plugin, '--strip-components=1']);
    const contract = path.join(dir, 'contract.mts');
    writeFileSync(contract, `
      import type { OpenClawPluginApi, OpenClawPluginDefinition } from 'openclaw/plugin-sdk/plugin-entry';
      import entry from 'nemo-relay-openclaw';
      declare const api: OpenClawPluginApi;
      entry.register(api);
      const plugin: OpenClawPluginDefinition = entry;
    `);
    execFileSync(process.execPath, [
      tsc, '--strict', '--module', 'nodenext', '--target', 'es2022', '--noEmit',
      '--skipLibCheck', '--exactOptionalPropertyTypes', contract,
    ], { stdio: 'inherit' });
    for (const canary of ['0', '1']) {
      console.log(canary === '1' ? 'Testing policy entry' : 'Testing packaged entry');
      execFileSync(process.execPath, ['scripts/test-gateway.mjs'], {
        stdio: 'inherit',
        env: {
          ...process.env,
          OPENCLAW_TEST_ARCHIVE: archive,
          OPENCLAW_CLI: path.join(host, 'openclaw.mjs'),
          OPENCLAW_TEST_MODEL_CHECKS: version === modelHost ? '1' : '0',
          OPENCLAW_TEST_CANARY: canary,
        },
      });
    }
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}
