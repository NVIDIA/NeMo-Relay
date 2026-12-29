// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Custom OpenClaw entry. Install both packages in this extension's node_modules
// so the policy and Relay use the same native registry after gateway staging.
import relay from 'nemo-relay-openclaw';
import { register } from 'nemo-relay-node/plugin';

// Emit only fixed markers. Unavailable checks never enter these callbacks.
function deny(rule) {
  process.stderr.write(`relay-canary denied ${rule}\n`);
  return 'Canary ' + rule + ' denied';
}

register('deny_canary', {
  register(_config, context) {
    context.registerToolConditionalExecutionGuardrail('deny-canary-read', 10, (name, args) =>
      name === 'read' && typeof args?.path === 'string' && args.path.endsWith('relay-denied.txt')
        ? deny('read')
        : null,
    );
    context.registerLlmConditionalExecutionGuardrail('deny-canary-model', 10, (request) =>
      JSON.stringify(request.content).includes('RELAY_DENY_MODEL') ? deny('model') : null,
    );
  },
});

export default relay;
