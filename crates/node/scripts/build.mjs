// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { spawnSync } from 'node:child_process';
import { readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';

const require = createRequire(import.meta.url);
const cliPackagePath = require.resolve('@napi-rs/cli/package.json');
const napiCli = path.join(path.dirname(cliPackagePath), require(cliPackagePath).bin.napi);
const tsc = require.resolve('typescript/bin/tsc');

function run(args) {
  const result = spawnSync(process.execPath, args, { stdio: 'inherit' });
  if (result.error) {
    throw result.error;
  }
  if (result.status !== 0) {
    process.exit(result.status ?? 1);
  }
}

run([napiCli, 'build', '--platform', '--js', 'binding.js', '--dts', 'binding.d.ts', ...process.argv.slice(2)]);

// Keep napi-rs platform selection and static exports. Record native attempts separately from WASI probes.
const bindingPath = 'binding.js';
const binding = readFileSync(bindingPath, 'utf8');
const nativeLoader = /^function requireNative\(\) \{[\s\S]*?^\}/m;
const terminalFailure = /^if \(!nativeBinding\) \{[\s\S]*?^\}/m;
const nativeSource = binding.match(nativeLoader)?.[0];
if (
  !nativeSource?.includes('loadErrors.push(') ||
  !nativeSource.includes('require(') ||
  !binding.match(terminalFailure)?.[0].includes('createLoadErrorChain(loadErrors)')
) {
  throw new Error('The generated napi-rs loader changed. Update the NeMo Relay native loader hooks.');
}

const relaySetup =
  "const relayNative = require('./dist/native_load.js').prepareNativeLoad(require, require('./package.json'), process)";
const instrumentedNative = nativeSource
  .replaceAll(/\brequire\(/g, 'relayNative.load(')
  .replaceAll('loadErrors.push(', 'relayNative.recordFailure(');
writeFileSync(
  bindingPath,
  binding
    .replace(nativeLoader, () => `${relaySetup}\n\n${instrumentedNative}`)
    .replace(terminalFailure, 'if (!nativeBinding) {\n  throw relayNative.failure()\n}'),
);

run([tsc, '-p', 'tsconfig.json']);
