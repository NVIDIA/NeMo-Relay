// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import vm from 'node:vm';

const require = createRequire(import.meta.url);
const realLib = require('../binding.js');
const indexFilename = new URL('../binding.js', import.meta.url);
const indexDir = path.dirname(fileURLToPath(indexFilename));
const indexSource = readFileSync(indexFilename, 'utf8');

const PACKAGE = 'nemo-relay-node';
const BINARY = 'nemo-relay';
const manifest = require('../package.json');
const PACKAGE_VERSION = manifest.version;
const PUBLISHED_NATIVE_PACKAGES = Object.fromEntries(
  ['linux-x64-gnu', 'linux-x64-musl', 'darwin-arm64', 'win32-x64-msvc'].map((tuple) => [
    `${PACKAGE}-${tuple}`,
    PACKAGE_VERSION,
  ]),
);

function loadIndexForTest({
  platform,
  arch,
  env = {},
  config = undefined,
  providedModules = {},
  lddFile = undefined,
  lddCommand = undefined,
  processReport = undefined,
  packageVersion = PACKAGE_VERSION,
  nodeVersion = process.version,
  packageManifest = { ...manifest, optionalDependencies: PUBLISHED_NATIVE_PACKAGES },
}) {
  const module = { exports: {} };
  const calls = [];

  function fakeRequire(specifier) {
    calls.push(specifier);
    if (specifier === './package.json') {
      return packageManifest;
    }
    if (specifier === './dist/native_load.js') {
      return require('../dist/native_load.js');
    }
    if (specifier === 'fs') {
      return {
        readFileSync(target) {
          if (target === '/usr/bin/ldd' && lddFile !== undefined) {
            return lddFile;
          }
          throw Object.assign(new Error(`ENOENT: ${target}`), { code: 'ENOENT' });
        },
      };
    }
    if (specifier === 'child_process') {
      return {
        execSync() {
          if (lddCommand instanceof Error) {
            throw lddCommand;
          }
          if (lddCommand === undefined) {
            throw new Error('ldd unavailable');
          }
          return lddCommand;
        },
      };
    }
    if (specifier.endsWith('/package.json')) {
      const owner = specifier.slice(0, -'/package.json'.length);
      if (Object.hasOwn(providedModules, owner) && !(providedModules[owner] instanceof Error)) {
        return { version: packageVersion };
      }
      throw new Error(`Cannot find module '${specifier}'`);
    }
    if (Object.hasOwn(providedModules, specifier)) {
      const value = providedModules[specifier];
      if (value instanceof Error) {
        throw value;
      }
      return value;
    }
    throw Object.assign(new Error(`Cannot find module '${specifier}'`), {
      code: 'MODULE_NOT_FOUND',
    });
  }

  const fakeProcess = {
    platform,
    arch,
    env,
    config,
    version: nodeVersion,
    report:
      processReport === undefined
        ? undefined
        : {
            getReport() {
              return processReport;
            },
          },
  };

  vm.runInNewContext(
    indexSource,
    {
      module,
      exports: module.exports,
      require: fakeRequire,
      __dirname: indexDir,
      process: fakeProcess,
    },
    { filename: indexFilename.pathname },
  );

  return { exports: module.exports, calls };
}

/** @type {Array<[string, string, string, object?]>} */
const TUPLES = [
  ['android', 'arm64', 'android-arm64'],
  ['android', 'arm', 'android-arm-eabi'],
  ['win32', 'x64', 'win32-x64-msvc'],
  ['win32', 'x64', 'win32-x64-gnu', { config: { variables: { shlib_suffix: 'dll.a' } } }],
  ['win32', 'ia32', 'win32-ia32-msvc'],
  ['win32', 'arm64', 'win32-arm64-msvc'],
  ['darwin', 'x64', 'darwin-x64'],
  ['darwin', 'arm64', 'darwin-arm64'],
  ['freebsd', 'x64', 'freebsd-x64'],
  ['freebsd', 'arm64', 'freebsd-arm64'],
  ['freebsd', 'ppc64', 'freebsd-ppc64'],
  ['linux', 'x64', 'linux-x64-gnu', { lddFile: 'glibc' }],
  ['linux', 'x64', 'linux-x64-musl', { lddFile: 'musl libc' }],
  ['linux', 'arm64', 'linux-arm64-gnu', { lddFile: 'glibc' }],
  ['linux', 'arm64', 'linux-arm64-musl', { lddFile: 'musl libc' }],
  ['linux', 'arm', 'linux-arm-gnueabihf', { lddFile: 'glibc' }],
  ['linux', 'arm', 'linux-arm-musleabihf', { lddFile: 'musl libc' }],
  ['linux', 'loong64', 'linux-loong64-gnu', { lddFile: 'glibc' }],
  ['linux', 'loong64', 'linux-loong64-musl', { lddFile: 'musl libc' }],
  ['linux', 'riscv64', 'linux-riscv64-gnu', { lddFile: 'glibc' }],
  ['linux', 'riscv64', 'linux-riscv64-musl', { lddFile: 'musl libc' }],
  ['linux', 'ppc64', 'linux-ppc64-gnu', { lddFile: 'glibc' }],
  ['linux', 's390x', 'linux-s390x-gnu', { lddFile: 'glibc' }],
  ['openharmony', 'arm64', 'openharmony-arm64'],
  ['openharmony', 'x64', 'openharmony-x64'],
  ['openharmony', 'arm', 'openharmony-arm'],
];

describe('index.js loader', () => {
  const binding = realLib;

  it('loads the local binary for every supported platform', () => {
    for (const [platform, arch, tuple, extra = {}] of TUPLES) {
      const specifier = `./${BINARY}.${tuple}.node`;
      const { exports, calls } = loadIndexForTest({
        platform,
        arch,
        ...extra,
        providedModules: { [specifier]: binding },
      });
      assert.equal(exports.toolCall, binding.toolCall, `${tuple} local binary`);
      assert.equal(exports.__napiBindingTarget, 'native');
      assert.ok(calls.includes(specifier), `${tuple} should require ${specifier}`);
    }
  });

  it('falls back to the platform package for every supported platform', () => {
    for (const [platform, arch, tuple, extra = {}] of TUPLES) {
      const specifier = `${PACKAGE}-${tuple}`;
      const { exports, calls } = loadIndexForTest({
        platform,
        arch,
        ...extra,
        providedModules: { [specifier]: binding },
      });
      assert.equal(exports.toolCall, binding.toolCall, `${tuple} platform package`);
      assert.ok(calls.includes(`./${BINARY}.${tuple}.node`), `${tuple} tries the local binary first`);
      assert.ok(calls.includes(specifier), `${tuple} should require ${specifier}`);
    }
  });

  it('prefers the darwin universal binary and package over arch-specific ones', () => {
    const local = loadIndexForTest({
      platform: 'darwin',
      arch: 'arm64',
      providedModules: {
        [`./${BINARY}.darwin-universal.node`]: binding,
        [`./${BINARY}.darwin-arm64.node`]: new Error('arch-specific binary must not load'),
      },
    });
    assert.equal(local.exports.toolCall, binding.toolCall);

    const pkg = loadIndexForTest({
      platform: 'darwin',
      arch: 'x64',
      providedModules: {
        [`${PACKAGE}-darwin-universal`]: binding,
        [`${PACKAGE}-darwin-x64`]: new Error('arch-specific package must not load'),
      },
    });
    assert.equal(pkg.exports.toolCall, binding.toolCall);
    assert.ok(pkg.calls.includes(`./${BINARY}.darwin-universal.node`));
  });

  it('detects musl through the ldd file, then process.report, then ldd --version', () => {
    const viaReport = loadIndexForTest({
      platform: 'linux',
      arch: 'x64',
      processReport: {
        header: {},
        sharedObjects: ['/lib/ld-musl-x86_64.so.1'],
      },
      providedModules: { [`${PACKAGE}-linux-x64-musl`]: binding },
    });
    assert.equal(viaReport.exports.toolCall, binding.toolCall);

    const glibcReport = loadIndexForTest({
      platform: 'linux',
      arch: 'x64',
      processReport: { header: { glibcVersionRuntime: '2.31' } },
      providedModules: { [`${PACKAGE}-linux-x64-gnu`]: binding },
    });
    assert.equal(glibcReport.exports.toolCall, binding.toolCall);

    const viaCommand = loadIndexForTest({
      platform: 'linux',
      arch: 'arm64',
      lddCommand: 'musl libc (aarch64)',
      providedModules: { [`${PACKAGE}-linux-arm64-musl`]: binding },
    });
    assert.equal(viaCommand.exports.toolCall, binding.toolCall);
    assert.ok(viaCommand.calls.includes('child_process'));

    const commandFailure = loadIndexForTest({
      platform: 'linux',
      arch: 'arm',
      lddCommand: new Error('which ldd failed'),
      providedModules: { [`${PACKAGE}-linux-arm-gnueabihf`]: binding },
    });
    assert.equal(commandFailure.exports.toolCall, binding.toolCall);
  });

  it('honors NAPI_RS_NATIVE_LIBRARY_PATH', () => {
    const { exports, calls } = loadIndexForTest({
      platform: 'linux',
      arch: 'x64',
      env: { NAPI_RS_NATIVE_LIBRARY_PATH: '/opt/override.node' },
      providedModules: { '/opt/override.node': binding },
    });
    assert.equal(exports.toolCall, binding.toolCall);
    assert.ok(calls.includes('/opt/override.node'));
    assert.ok(!calls.includes(`./${BINARY}.linux-x64-gnu.node`));
  });

  it('enforces the platform package version when asked', () => {
    assert.throws(
      () =>
        loadIndexForTest({
          platform: 'linux',
          arch: 'x64',
          lddFile: 'glibc',
          env: { NAPI_RS_ENFORCE_VERSION_CHECK: '1' },
          packageVersion: '0.0.1',
          providedModules: { [`${PACKAGE}-linux-x64-gnu`]: binding },
        }),
      {
        message: new RegExp(
          String.raw`failed to load 'nemo-relay-node-linux-x64-gnu'.*version mismatch, expected ${RegExp.escape(PACKAGE_VERSION)} but got 0\.0\.1`,
        ),
      },
    );
  });

  it('checks the minimum Node version before loading even an available binary', () => {
    const options = {
      platform: 'linux',
      arch: 'x64',
      lddFile: 'glibc',
      providedModules: { [`./${BINARY}.linux-x64-gnu.node`]: binding },
    };
    const minimum = manifest.engines.node.slice(2);
    for (const nodeVersion of ['v22.18.0', 'v24.13.0', `v${minimum}-rc.1`]) {
      assert.throws(() => loadIndexForTest({ ...options, nodeVersion }), {
        message: `${PACKAGE} requires Node.js ${minimum} or newer. Detected ${nodeVersion}.`,
      });
    }
    const { exports } = loadIndexForTest({ ...options, nodeVersion: `v${minimum}` });
    assert.equal(exports.toolCall, binding.toolCall);
  });

  it('reports when no compatible native package is published', () => {
    /** @type {Array<[string, string, object?]>} */
    const cases = [
      ['linux', 'ppc64'],
      ['linux', 'mips'],
      ['darwin', 'x64'],
      ['darwin', 'ia32'],
      ['win32', 'x64', { config: { variables: { shlib_suffix: 'dll.a' } } }],
      ['aix', 'x64'],
    ];
    for (const [platform, arch, extra = {}] of cases) {
      assert.throws(() => loadIndexForTest({ platform, arch, lddFile: 'glibc', ...extra }), {
        message: `${PACKAGE} publishes no compatible native package for ${platform}-${arch}.`,
      });
    }
  });

  it('names the missing published package and makes it the immediate cause', () => {
    /** @type {Array<[string, string, string, object]>} */
    const cases = [
      ['linux', 'x64', 'linux-x64-gnu', { lddFile: 'glibc' }],
      ['linux', 'x64', 'linux-x64-musl', { lddFile: 'musl libc' }],
      ['darwin', 'arm64', 'darwin-arm64', {}],
    ];
    for (const [platform, arch, tuple, extra] of cases) {
      const specifier = `${PACKAGE}-${tuple}`;
      assert.throws(
        () => loadIndexForTest({ platform, arch, ...extra }),
        (error) => {
          assert.ok(error.message.includes(`optional native package '${specifier}' is missing`));
          assert.match(error.message, /npm install --include=optional/);
          assert.equal(error.cause.code, 'MODULE_NOT_FOUND');
          assert.equal(error.cause.message, `Cannot find module '${specifier}'`);
          return true;
        },
      );
    }
  });

  it('shows why a local or installed binary failed to load', () => {
    const cases = [
      [`./${BINARY}.linux-x64-gnu.node`, 'ERR_DLOPEN_FAILED', 'invalid ELF header'],
      [`${PACKAGE}-linux-x64-gnu`, 'ERR_DLOPEN_FAILED', 'GLIBC_2.38 not found'],
      [`${PACKAGE}-linux-x64-gnu`, 'MODULE_NOT_FOUND', "Cannot find module '/package/invalid-main.node'"],
    ];
    for (const [specifier, code, message] of cases) {
      const cause = Object.assign(new Error(message), { code });
      assert.throws(
        () =>
          loadIndexForTest({
            platform: 'linux',
            arch: 'x64',
            lddFile: 'glibc',
            providedModules: { [specifier]: cause },
          }),
        (error) => {
          assert.equal(error.message, `${PACKAGE} failed to load '${specifier}' on linux-x64. ${message}`);
          assert.equal(error.cause, cause);
          return true;
        },
      );
    }
  });

  it('identifies an invalid explicit library override', () => {
    assert.throws(
      () =>
        loadIndexForTest({
          platform: 'linux',
          arch: 'x64',
          env: { NAPI_RS_NATIVE_LIBRARY_PATH: '/opt/missing.node' },
        }),
      { message: /failed to load NAPI_RS_NATIVE_LIBRARY_PATH \(\/opt\/missing.node\).*Cannot find module/ },
    );
  });

  it('directs an unbuilt source checkout to build the SDK', () => {
    assert.throws(
      () => loadIndexForTest({ platform: 'linux', arch: 'x64', lddFile: 'glibc', packageManifest: manifest }),
      { message: /could not find a native binding for linux-x64\. Build the Node\.js SDK from source/ },
    );
  });

  it('propagates loader failures through the public entry point', () => {
    const projectRoot = mkdtempSync(path.join(tmpdir(), 'nemo-relay-node-'));
    const packageRoot = path.join(projectRoot, 'node_modules', PACKAGE);
    try {
      mkdirSync(path.join(packageRoot, 'dist'), { recursive: true });
      for (const file of ['binding.js', 'dist/index.js', 'dist/native_load.js']) {
        copyFileSync(path.join(indexDir, file), path.join(packageRoot, file));
      }
      writeFileSync(
        path.join(packageRoot, 'package.json'),
        JSON.stringify({ ...manifest, optionalDependencies: PUBLISHED_NATIVE_PACKAGES }),
      );
      const script = `
        Object.defineProperty(process, 'platform', { value: 'linux' });
        Object.defineProperty(process, 'arch', { value: 'x64' });
        try {
          require(${JSON.stringify(PACKAGE)});
        } catch (error) {
          process.stdout.write(JSON.stringify({message: error.message, cause: error.cause?.message}));
          process.exitCode = 1;
        }
      `;
      const result = spawnSync(process.execPath, ['--eval', script], { cwd: projectRoot, encoding: 'utf8' });
      assert.equal(result.status, 1, result.stderr);
      const { message, cause } = JSON.parse(result.stdout);
      assert.match(message, /optional native package 'nemo-relay-node-linux-x64-(gnu|musl)' is missing/);
      assert.match(cause, /^Cannot find module 'nemo-relay-node-linux-x64-(gnu|musl)'/);
    } finally {
      rmSync(projectRoot, { recursive: true, force: true });
    }
  });
});
