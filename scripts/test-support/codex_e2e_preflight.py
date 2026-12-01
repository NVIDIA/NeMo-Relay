# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the machine-wide settings used by the Codex plugin E2E harness."""

import errno
import socket
import sys
import tomllib
from pathlib import Path


def check_runner(port: int, policy: Path) -> list[str]:
    problems = []
    try:
        with policy.open("rb") as source:
            config = tomllib.load(source)
    except FileNotFoundError:
        pass
    except (OSError, tomllib.TOMLDecodeError) as exc:
        problems.append(f"Could not read Codex policy {policy}: {exc}")
    else:
        if config.get("model_provider"):
            problems.append(f"{policy} pins model_provider. The test must select its own Codex provider.")
        base_url = config.get("openai_base_url")
        if base_url is not None and str(base_url).rstrip("/") != f"http://127.0.0.1:{port}/v1":
            problems.append(f"{policy} redirects openai_base_url away from the test gateway.")

    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
            probe.listen()
        except OSError as exc:
            if exc.errno == errno.EADDRINUSE:
                problems.append(f"The required Relay gateway port 127.0.0.1:{port} is already in use.")
            else:
                problems.append(f"Could not listen on 127.0.0.1:{port}: {exc}")
    return problems


if __name__ == "__main__":
    problems = check_runner(int(sys.argv[1]), Path("/etc/codex/managed_config.toml"))
    if problems:
        raise SystemExit(
            "\n".join(["Codex E2E preflight failed:", *problems, "Run on a clean runner with the gateway port free."])
        )
