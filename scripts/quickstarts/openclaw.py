# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a single OpenClaw turn through a private foreground gateway."""

from __future__ import annotations

import copy
import json
import os
import secrets
import socket
import subprocess
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from quickstarts import shell
from quickstarts.provider import Fixture


def bind_inputs(scenario, work: Path):
    """Use the same paths in the patch, both shell checks, and the evidence contract."""
    scenario = copy.deepcopy(scenario)
    inputs = scenario["inputs"]
    logs = inputs["RELAY_LOG_DIR"]["token"]
    workspace = inputs["AGENT_WORKSPACE"]["token"]

    def relative(path):
        return path.replace(logs, "logs").replace(workspace, "workspace")

    scenario["fresh"] = [relative(path) for path in scenario["fresh"]]
    for check in scenario["checks"]:
        check["path"] = relative(check["path"])
    for block in scenario["blocks"]:
        if block["id"] == "config":
            block["content"] = block["content"].replace(json.dumps(logs), json.dumps((work / "logs").as_posix()))
        else:
            block["content"] = relative(block["content"]).replace(inputs["AGENT_ID"]["token"], "main")
    return scenario


def prepare(work: Path, environment, resolved, fixture: Fixture, run, version: str):
    home = work / "profile"
    home.mkdir(mode=0o700)
    (work / "workspace").mkdir()
    (work / "logs").mkdir()
    config = home / "openclaw.json"
    environment.update(
        OPENCLAW_HOME=str(home),
        OPENCLAW_STATE_DIR=str(home),
        OPENCLAW_CONFIG_PATH=str(config),
        OPENCLAW_NO_RESPAWN="1",
        OPENCLAW_DISABLE_BONJOUR="1",
    )
    run("host-install", shell.command("npm", "install", "--ignore-scripts", "--prefix", "host", f"openclaw@{version}"))
    environment["PATH"] = str(work / "host/node_modules/.bin") + os.pathsep + environment["PATH"]
    # Load the selected plugin and native binding together without touching the user's plugin registry.
    run(
        "plugin-install",
        shell.command(
            "npm",
            "install",
            "--prefix",
            "plugin",
            "--ignore-scripts",
            "--omit=optional",
            *resolved["nodejs"],
            resolved["openclaw"],
        ),
    )
    plugin = work / "plugin/node_modules/nemo-relay-openclaw"
    manifest = json.loads((plugin / "package.json").read_text(encoding="utf-8"))
    if manifest["dependencies"]["nemo-relay-node"] != manifest["version"]:
        raise ValueError("OpenClaw plugin must use the matching Relay Node.js binding")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    model = "relay-quickstart"
    settings = {
        "gateway": {
            "mode": "local",
            "bind": "loopback",
            "port": port,
            "auth": {"mode": "token", "token": secrets.token_hex(24)},
        },
        "update": {"checkOnStart": False},
        "cron": {"enabled": False},
        "tools": {"allow": ["write"]},
        "plugins": {"allow": ["nemo-relay"], "load": {"paths": [str(plugin)]}},
        "agents": {
            "defaults": {
                "workspace": str(work / "workspace"),
                "skipBootstrap": True,
                "model": {"primary": f"fixture/{model}"},
            }
        },
        "models": {
            "catalogRefresh": {"enabled": False},
            "providers": {
                "fixture": {
                    "baseUrl": fixture.url + "/v1",
                    "apiKey": "fixture",
                    "api": "openai-completions",
                    "models": [{"id": model, "name": model, "contextWindow": 64000, "maxTokens": 2048}],
                }
            },
        },
    }
    config.write_text(json.dumps(settings), encoding="utf-8")
    return {"version": version, "port": port, "provider": "local-chat-completions"}


@contextmanager
def gateway(work: Path, folder: Path, environment, port: int):
    # Windows terminate() skips shutdown hooks. Deliver Ctrl+C through a private
    # pipe on every host and wait for a clean exit before reading ATOF.
    interrupt = "data:text/javascript,process.stdin.once('end',()=>process.emit('SIGINT')).resume()"
    cli = work / "host/node_modules/openclaw/openclaw.mjs"
    with (
        (folder / "gateway.log").open("wb") as log,
        subprocess.Popen(
            ["node", "--import", interrupt, str(cli), "gateway", "run"],
            cwd=work,
            env=environment,
            stdin=subprocess.PIPE,
            stdout=log,
            stderr=subprocess.STDOUT,
        ) as process,
    ):
        try:
            deadline = time.monotonic() + 120
            while True:
                if process.poll() is not None or time.monotonic() >= deadline:
                    raise ValueError(f"OpenClaw gateway failed to start; see {log.name}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/readyz", timeout=2):
                        break
                except OSError:
                    time.sleep(0.2)
            yield
            if process.poll() is not None:
                raise ValueError("OpenClaw gateway exited before shutdown")
        finally:
            assert process.stdin is not None
            process.stdin.close()
            try:
                process.wait(timeout=45)
            except subprocess.TimeoutExpired:
                process.kill()
                raise
        if process.returncode:
            raise ValueError(f"OpenClaw gateway shutdown failed; see {log.name}")
