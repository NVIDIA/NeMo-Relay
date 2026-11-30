// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

type Manifest = {
  name: string;
  engines: { node: string };
  optionalDependencies?: Record<string, string>;
};

type Attempt = { specifier: string | undefined; error: unknown };

function checkNodeVersion(manifest: Manifest, version: string): void {
  const minimum = /^>=(\d+)\.(\d+)\.(\d+)$/.exec(manifest.engines.node);
  if (!minimum) {
    throw new Error(`Expected a minimum Node.js version in engines.node, got ${manifest.engines.node}.`);
  }

  const current = /^v(\d+)\.(\d+)\.(\d+)(?:\+[\w.-]+)?$/.exec(version);
  const difference = current?.slice(1).map((part, i) => Number(part) - Number(minimum[i + 1]));
  if (!current || (difference?.find((part) => part !== 0) ?? 0) < 0) {
    throw new Error(
      `${manifest.name} requires Node.js ${manifest.engines.node.slice(2)} or newer. Detected ${version}.`,
    );
  }
}

function firstLine(error: unknown): string {
  const message = typeof error === 'object' && error !== null && 'message' in error ? error.message : error;
  return String(message).split('\n', 1)[0] ?? '';
}

function isMissing({ specifier, error }: Attempt): boolean {
  return (
    typeof error === 'object' &&
    error !== null &&
    'code' in error &&
    error.code === 'MODULE_NOT_FOUND' &&
    firstLine(error) === `Cannot find module '${specifier}'`
  );
}

/** Supply diagnostics for the native attempts in the generated napi-rs loader. */
export function prepareNativeLoad(
  requireBinding: NodeRequire,
  manifest: Manifest,
  runtime: Pick<NodeJS.Process, 'version' | 'platform' | 'arch' | 'env'>,
): { load: (specifier: string) => unknown; recordFailure: (error: unknown) => void; failure: () => Error } {
  checkNodeVersion(manifest, runtime.version);

  const attempts: Attempt[] = [];
  let specifier: string | undefined;
  return {
    load(request) {
      // napi-rs may read package.json after loading a candidate to verify its version.
      specifier ??= request;
      return requireBinding(request);
    },
    recordFailure(error) {
      attempts.push({ specifier, error });
      specifier = undefined;
    },
    failure() {
      const target = `${runtime.platform}-${runtime.arch}`;
      const override = runtime.env.NAPI_RS_NATIVE_LIBRARY_PATH;
      const failed = override ? attempts[0] : attempts.find((attempt) => attempt.specifier && !isMissing(attempt));
      if (failed) {
        const candidate = override ? `NAPI_RS_NATIVE_LIBRARY_PATH (${override})` : `'${failed.specifier}'`;
        return new Error(`${manifest.name} failed to load ${candidate} on ${target}. ${firstLine(failed.error)}`, {
          cause: failed.error,
        });
      }

      const published = manifest.optionalDependencies;
      const missing = attempts.find(
        (attempt) => attempt.specifier && published && Object.hasOwn(published, attempt.specifier),
      );
      if (missing) {
        return new Error(
          `The optional native package '${missing.specifier}' is missing. Install ${manifest.name} with optional dependencies enabled (npm install --include=optional).`,
          { cause: missing.error },
        );
      }

      const message = published
        ? `${manifest.name} publishes no compatible native package for ${target}.`
        : `${manifest.name} could not find a native binding for ${target}. Build the Node.js SDK from source before importing it.`;
      return new Error(message, { cause: attempts.at(-1)?.error });
    },
  };
}
