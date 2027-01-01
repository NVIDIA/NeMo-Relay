---
name: nemo-relay-deploy-daemon
description: Install, configure, verify, or operate a managed NeMo Relay daemon service for local or remote clients. Covers client registration, worker readiness, restart, and service removal. For personal Relay setup without a daemon service, use nemo-relay-install.
license: Apache-2.0
metadata:
  author: NVIDIA Corporation and Affiliates
---

# Deploy the NeMo Relay Daemon

Start with the [daemon overview](https://docs.nvidia.com/nemo/relay/latest/daemon/about).
Identify the daemon host, service account, client machine and user, and daemon URL.
Prefer a daemon on the same host as the client when that meets the user's needs.
Use the version selector or the corresponding repository tag for guides that
match the selected Relay release. The links below point to `latest`.

| Deployment | Maintained guide |
| --- | --- |
| Local Linux user or system service | [Linux runbook](https://docs.nvidia.com/nemo/relay/latest/daemon/linux) ([User Service](https://docs.nvidia.com/nemo/relay/latest/daemon/linux#user-service) or [System Service](https://docs.nvidia.com/nemo/relay/latest/daemon/linux#system-service)) |
| Local macOS LaunchAgent or LaunchDaemon | [macOS runbook](https://docs.nvidia.com/nemo/relay/latest/daemon/macos) ([User LaunchAgent](https://docs.nvidia.com/nemo/relay/latest/daemon/macos#user-launchagent) or [System LaunchDaemon](https://docs.nvidia.com/nemo/relay/latest/daemon/macos#system-launchdaemon)) |
| Local Windows task or service | [Windows](https://docs.nvidia.com/nemo/relay/latest/daemon/windows) |
| Remote Linux daemon on a private network | [Server](https://docs.nvidia.com/nemo/relay/latest/daemon/remote-server) and [clients](https://docs.nvidia.com/nemo/relay/latest/daemon/remote-clients) |
| Kubernetes | [Deployment guidance](https://docs.nvidia.com/nemo/relay/latest/daemon/kubernetes) |

For remote deployments, confirm clients can reach the daemon over trusted
HTTPS and that the daemon can open a separate connection to workers on the
private IPv4 network. Workers and their plugin configuration stay on client
hosts. Use the Kubernetes guide to assess the need for a cluster and plan
state and networking.

## Install and Start

1. Check the existing service, listener, binary version, and effective service
   and client configuration before making changes. If a personal gateway uses
   the default port, plan a switch or select another fixed port. Configure the
   listener as directed by the platform guide. Use the advertised client URL in
   the managed bundle, harness, and client checks. Identify the files the
   deployment will create or replace. Locate the daemon state directory from
   the actual service environment using the
   [state path rules](https://docs.nvidia.com/nemo/relay/latest/daemon/operations#keep-identity-state).
2. Follow [CLI installation](https://docs.nvidia.com/nemo/relay/latest/getting-started/installation/cli)
   and the platform guide. Verify the CLI includes `nemo-relay daemon managed-bundle`.
   Follow [Configuration and Managed Clients](https://docs.nvidia.com/nemo/relay/latest/daemon/configuration)
   to prepare the service and client settings, then generate and distribute the
   immutable managed bundle for the chosen endpoint. Provision the trusted
   digest separately from the bundle.
   Enable info-level lifecycle logs in `[daemon.logging]` for verification and
   confirm where the service writes them.
   Configure an approved event exporter for the client workers and confirm that
   its destination is writable by the worker or reachable from the client.
3. Provision one route credential per client machine and user. For a file-based
   setup, run `nemo-relay daemon token ensure --json` as the client user. It
   reports the path to `.client-token` without printing the token and reuses a
   valid existing file. For enterprise provisioning, follow the configuration guide.
   Configure the harness to send the same credential in
   `x-nemo-relay-client-token` on model requests. Configure this header even
   when MCP and hooks use a token file.
4. Start the daemon using the selected platform workflow. As the target client
   user, validate the installed bundle and trusted digest with `nemo-relay doctor
   --managed-bundle <path> --managed-bundle-sha256 <digest>`. Follow
   [Load a Managed Harness](https://docs.nvidia.com/nemo/relay/latest/daemon/configuration#load-a-managed-harness)
   to enable only the managed Relay integration for this deployment and start
   it in the prepared client environment.

## Verify a Request, Then Restart

Follow [worker-backed verification](https://docs.nvidia.com/nemo/relay/latest/daemon/operations#verify-worker-backed-operation)
from the intended client. Check `/healthz` and the harness MCP handshake. Use
the [daemon lifecycle logs](https://docs.nvidia.com/nemo/relay/latest/daemon/operations#find-logs)
to confirm `mcp_added` for the test session. Match its `fingerprint` to a
`worker_added` record and take that record's `worker_id`. While the harness is
open, check `/_nemo_relay/v1/workers/status` for that ID with `state = "ready"`
and `control_available = true`. A reused worker can have an earlier
`worker_added` record. Use a dedicated test client or deployment if the records
cannot be matched reliably. The handshake can succeed without
registration, and the status list can show workers from other sessions.

Confirm that the harness sends model traffic to the daemon URL. Send one
non-sensitive request and match it to a new event in the configured Relay
sink. This verifies worker execution even when pass-through could return a
successful model response. When the harness supports managed hooks, trigger
a harmless tool action and check its event as well.

If the worker or event is missing, use the
[operations troubleshooting table](https://docs.nvidia.com/nemo/relay/latest/daemon/operations#diagnose-common-failures)
and the service and client logs. For `missing_credential`, check the route
credential source and the model header separately. For `unbound_credential` or
`no_live_session`, check that the managed harness is running and its MCP has
registered with the current daemon.
Reproduce credential or session failures only in an isolated test deployment.

Before a planned restart or stop, close affected harnesses and let workers drain. Use
the platform's restart procedure and retain daemon state and client identity.
Restart clears route bindings. Until MCP registers again and a worker is ready,
requests can pass through without worker plugins by default. With
`--require-worker`, Relay rejects requests during that gap. Reopen the harness
and repeat the registration, worker status, and request-to-event checks.
For VPN deployments, use the [remote client checks](https://docs.nvidia.com/nemo/relay/latest/daemon/remote-clients#verify-the-return-path)
after a test client reconnects to the VPN. Match `mcp_control_reconnected` to the
existing `mcp_session_id`, then verify the worker and a fresh request event. If
the session cannot recover, open a fresh harness and verify registration again.

Stop the daemon using the platform runbook and confirm its listener has closed.
A stop leaves the service definition, client settings, and private state in
place. For service-only removal, remove the service definition and retain the
client settings and private state. For full retirement, follow
[Remove a Deployment](https://docs.nvidia.com/nemo/relay/latest/daemon/operations#remove-a-deployment)
to remove only the managed settings and artifacts that belong to that deployment.

Report the platform, service method, Relay version, and observed results.
List the service definition, configuration, managed bundle and digest, and
private state that the deployment leaves in place. Report only the credential
source or path.
Identify the platforms that were exercised and which guides were used for planning.
