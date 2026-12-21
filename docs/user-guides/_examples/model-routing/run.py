# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare fixed and routed Claude Code or Codex tasks through Relay's Switchyard plugin."""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

from summarize import summarize

TASKS = {
    "ticket-id": (
        "Implement normalize_ticket_id(value) in service.py. Strip surrounding whitespace, accept "
        "case-insensitive INC- followed by exactly four ASCII digits, return the uppercase canonical "
        "ID, and raise ValueError for any other input including non-string values. Write and run "
        "your own tests, including full-width INC-１２３４, Arabic-digit INC-١٢٣٤, and non-string "
        "inputs. The prefix letters must be ASCII I/N/C in either case; reject dotless-i ınc-1234 "
        "and dotted-I İNC-1234. Do not transliterate Unicode digits or letters. "
        "Leave every other function unchanged."
    ),
    "retry-policy": (
        "Implement retry_delays(attempts, base, cap) in service.py. Return a list with attempts "
        "delays: min(base * 2**i, cap) for i starting at zero. attempts must be a nonnegative "
        "integer (not bool); base and cap must be positive numbers. Raise ValueError for invalid "
        "inputs. Support fractional base and cap. Write and run your own tests. "
        "Leave every other function unchanged."
    ),
    "dependency-plan": (
        "Implement deployment_plan(graph, blocked=()) in service.py. graph is a dict mapping nonempty "
        "string service names to lists of dependency names; every dependency must be a graph key. "
        "Allow duplicate edges. blocked is a list or tuple of known service names. Reject all malformed "
        "input with ValueError. Reject cycles anywhere in the original graph, including self-cycles "
        "and cycles in a blocked component. Exclude blocked services AND all services that transitively "
        "depend on them. Return remaining services in topological order, choosing the lexicographically "
        "smallest available name at EACH step (not just sorting levels). Do not mutate inputs. Handle "
        "a 10000-node chain without recursion failure or quadratic rescanning. Write and run tests "
        "for all these boundaries. Leave every other function unchanged."
    ),
}


def stop_task(process):
    """Stop the wrapper and detached descendants created by harness launchers."""
    try:
        listing = subprocess.check_output(["ps", "-axo", "pid=,ppid=,pgid="], text=True, timeout=5)
        rows = [tuple(map(int, line.split())) for line in listing.splitlines() if line.strip()]
        owned = {process.pid}
        while True:
            descendants = {pid for pid, parent, _ in rows if parent in owned}
            expanded = owned | descendants
            if expanded == owned:
                break
            owned = expanded
        # Relay can start a harness in another process group. Kill those groups too, but
        # never signal a group whose snapshot includes an unrelated process.
        groups = {group for pid, _, group in rows if pid in owned}
        for group in groups:
            members = {pid for pid, _, candidate in rows if candidate == group}
            if group != os.getpgrp() and members <= owned:
                try:
                    os.killpg(group, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        for pid in owned:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    except (OSError, ValueError, subprocess.SubprocessError):
        # Stop the wrapper, then stop the comparison: starting another task
        # without confirming descendant cleanup would contaminate its timing.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        raise ValueError(
            "Task cleanup could not enumerate/stop descendants; check ps permissions and task processes"
        ) from None
    process.wait()


def run_task(command, *, cwd, env, log, timeout):
    process = subprocess.Popen(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        return process.wait(timeout=timeout)
    except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
        stop_task(process)
        if isinstance(error, KeyboardInterrupt):
            raise
        return "timeout"


def check_acceptance(task_dir, task):
    """Check generated code without giving it provider or installation tokens."""
    source = Path(__file__).resolve().parent
    environment = {key: os.environ[key] for key in ("PATH", "LANG", "LC_ALL", "TMPDIR") if key in os.environ}
    with (task_dir / "acceptance.log").open("w") as log:
        # Isolated Python avoids ambient import paths and user site packages.
        # This is still host execution; the disposable VM is the trust boundary.
        status = run_task(
            [sys.executable, "-I", str(source / "acceptance.py"), str(task_dir), task],
            cwd=source,
            env=environment,
            log=log,
            timeout=30,
        )
        if status == "timeout":
            log.write("\nAcceptance check timed out\n")
    return status == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harness", choices=["claude", "codex"], required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="New directory; preserves your existing harness setup"
    )
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument(
        "--task", choices=TASKS, action="append", help="Select a task; repeat to select more (default: all)"
    )
    parser.add_argument("--timeout", type=int, default=600, help="Seconds allowed for each task")
    parser.add_argument("--repeat", type=int, default=1, help="Fresh trials of each task in each arm")
    parser.add_argument(
        "--max-output-tokens", type=int, default=16384, help="Provider completion limit, including model reasoning"
    )
    args = parser.parse_args()
    if not 1 <= args.max_output_tokens <= 16384:
        parser.error("--max-output-tokens must be between 1 and 16384")
    if args.repeat <= 0:
        parser.error("--repeat must be positive")
    names = ["NVIDIA_BASE_URL", "EFFICIENT_MODEL", "CAPABLE_MODEL"]
    if not args.prepare_only:
        names.append("SWITCHYARD_PLUGIN_CONFIG")
    missing = [name for name in names if not os.environ.get(name)]
    if missing:
        parser.error("Set " + ", ".join(missing))
    if not args.prepare_only and not os.environ.get("NVIDIA_API_KEY"):
        parser.error("Set NVIDIA_API_KEY in the launching environment")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if not args.prepare_only and any(not shutil.which(name) for name in ["nemo-relay", args.harness]):
        parser.error("Install the Relay CLI and the selected harness version before running")
    if not args.prepare_only:
        managed_paths = [Path("/etc/nemo-relay/config.toml"), Path("/etc/nemo-relay/plugins.toml")]
        if args.harness == "codex":
            managed_paths.append(Path("/etc/codex/managed_config.toml"))
        else:
            managed_paths.append(Path("/etc/claude-code/managed-settings.json"))
        if any(path.exists() for path in managed_paths):
            parser.error(
                "Managed system configuration is present. Run this example on a fresh host; do not remove policy."
            )
    endpoint = urlsplit(os.environ["NVIDIA_BASE_URL"])
    if (
        endpoint.scheme != "https"
        or not endpoint.hostname
        or endpoint.username
        or endpoint.password
        or endpoint.query
        or endpoint.fragment
    ):
        parser.error("NVIDIA_BASE_URL must be HTTPS without embedded credentials, query, or fragment")
    source = Path(__file__).resolve().parent
    manifest = source / "relay-plugin.toml"
    if plugin_config := os.environ.get("SWITCHYARD_PLUGIN_CONFIG"):
        try:
            install_config = Path(plugin_config).resolve()
            with install_config.open("rb") as stream:
                installed = tomllib.load(stream)["plugins"]
            (entry,) = installed["dynamic"]
            manifest = (install_config.parent / entry["manifest"]).resolve()
            if not manifest.is_file():
                raise ValueError(f"plugin manifest does not exist at {manifest}")
        except (OSError, ValueError, TypeError, KeyError) as error:
            parser.error(f"Could not load Switchyard from SWITCHYARD_PLUGIN_CONFIG: {error}")
    output = args.output.resolve()
    routes = (source / "routes.toml").read_text()
    for name in ["NVIDIA_BASE_URL", "EFFICIENT_MODEL", "CAPABLE_MODEL", "JUDGE_MODEL"]:
        value = os.environ.get(name) or os.environ["EFFICIENT_MODEL"]
        routes = routes.replace(json.dumps(f"__{name}__"), json.dumps(value))
    routes = routes.replace(json.dumps("__MAX_OUTPUT_TOKENS__"), str(args.max_output_tokens))
    tomllib.loads(routes)
    try:
        output.mkdir(parents=True, exist_ok=False, mode=0o700)
    except FileExistsError:
        parser.error("Output directory exists: choose a new --output; previous results are preserved")
    (output / "routes.toml").write_text(routes)
    # Match the Quick Start runner's isolated provider setup. Personal logins,
    # plugins, and provider overrides must not change one comparison arm.
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("CODEX_", "CLAUDE_", "ANTHROPIC_", "OPENAI_", "NEMO_RELAY_", "GH_", "GITHUB_"))
    }
    environment["XDG_CONFIG_HOME"] = str(output / "config")
    harness_dir = output / args.harness
    harness_dir.mkdir()
    if args.harness == "codex":
        environment["CODEX_HOME"] = str(harness_dir)
        environment["OPENAI_API_KEY"] = "relay-local-example"
        (harness_dir / "config.toml").write_text('approval_policy = "never"\nsandbox_mode = "workspace-write"\n')
    else:
        environment.update(
            CLAUDE_CONFIG_DIR=str(harness_dir),
            CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
            DISABLE_AUTOUPDATER="1",
            ANTHROPIC_AUTH_TOKEN="relay-local-example",
            CLAUDE_CODE_MAX_OUTPUT_TOKENS=str(args.max_output_tokens),
        )
        (harness_dir / ".claude.json").write_text(json.dumps({"hasCompletedOnboarding": True, "theme": "dark"}))
        (harness_dir / "settings.json").write_text(json.dumps({"permissions": {"defaultMode": "default"}}))
    # The placeholder authenticates only the harness's local gateway request.
    # Switchyard reads NVIDIA_API_KEY for its own upstream calls; no provider
    # subscription credential is copied into the generated configuration.
    tasks = list(dict.fromkeys(args.task or TASKS))
    (output / "comparison.json").write_text(
        json.dumps({"harness": args.harness, "tasks": tasks, "repeat": args.repeat}, indent=2) + "\n"
    )
    results = []
    for arm in ["baseline", "efficient", "routed"]:
        arm_dir = output / arm
        arm_dir.mkdir()
        # --config discovers plugins.toml beside this file; keep the pair together.
        (arm_dir / "config.toml").write_text(
            f'[agents.{args.harness}]\ncommand = "{args.harness}"\n\n[upstream]\nopenai_base_url = '
            + json.dumps(os.environ["NVIDIA_BASE_URL"])
            + "\nanthropic_base_url = "
            + json.dumps(os.environ["NVIDIA_BASE_URL"].rstrip("/").removesuffix("/v1"))
            + "\n"
        )
        plugins = f"""version = 1

[[components]]
kind = "observability"
enabled = true
[components.config]
version = 4
enable_full_payloads = false
[components.config.atof]
enabled = true
[[components.config.atof.sinks]]
type = "file"
output_directory = {json.dumps(str(arm_dir / "logs"))}
filename = "events.jsonl"
mode = "append"
[components.config.opentelemetry]
enabled = false

[[plugins.dynamic]]
manifest = {json.dumps(str(manifest), ensure_ascii=False)}
[plugins.dynamic.config]
priority = 0
switchyard_config_path = {json.dumps(str(output / "routes.toml"))}
"""
        tomllib.loads(plugins)
        (arm_dir / "plugins.toml").write_text(plugins)
        for trial in range(1, args.repeat + 1):
            for task in tasks:
                task_dir = arm_dir / f"{task}-{trial}"
                task_dir.mkdir()
                shutil.copyfile(source / "service.py", task_dir / "service.py")
    print(f"Prepared example: {output}")
    if args.prepare_only:
        return
    arms = ["baseline", "efficient", "routed"]
    for arm in arms:
        command = ["nemo-relay", "--config", str(output / arm / "config.toml")]
        # Dynamic manifests are added disabled. Explicit lifecycle enablement is required.
        with (output / arm / "setup.log").open("w") as log:
            for operation in ("enable", "validate"):
                status = run_task(
                    command + ["plugins", operation, "nvidia.switchyard"],
                    cwd=output / arm,
                    env=environment,
                    log=log,
                    timeout=30,
                )
                if status != 0:
                    reason = "timed out" if status == "timeout" else f"exited {status}"
                    raise ValueError(f"Plugin {operation} {reason} for {arm}; inspect {arm}/setup.log")
    # Manifest validation does not instantiate the native plugin's routes.
    # Start the same gateway once without an inference task to catch route/client
    # conflicts before repeating identical startup failures across every arm.
    with (output / "startup.log").open("w") as log:
        startup = run_task(
            ["nemo-relay", "--config", str(output / "baseline/config.toml"), args.harness, "--", "--version"],
            cwd=output,
            env=environment,
            log=log,
            timeout=30,
        )
    if startup == "timeout":
        raise ValueError("Routing startup timed out; inspect startup.log before rerunning")
    if startup != 0:
        raise ValueError("Routing startup failed; inspect startup.log before running task comparisons")
    for trial in range(1, args.repeat + 1):
        order = arms[(trial - 1) % 3 :] + arms[: (trial - 1) % 3]
        for task in tasks:
            prompt = TASKS[task]
            for arm in order:
                arm_dir = output / arm
                task_dir = arm_dir / f"{task}-{trial}"
                command = ["nemo-relay", "--config", str(arm_dir / "config.toml")]
                started = time.monotonic()
                with (task_dir / "agent.log").open("w") as log:
                    instructions = (
                        prompt + " Read service.py, implement the change with the available file tools, "
                        "and run your tests with python3. Use only local files and tools in this directory. "
                        "Finish with a concise status."
                    )
                    if args.harness == "codex":
                        arguments = [
                            "codex",
                            "--",
                            "exec",
                            "--model",
                            f"switchyard/{arm}",
                            "--sandbox",
                            "workspace-write",
                            "--skip-git-repo-check",
                            "--ephemeral",
                            "--json",
                            instructions,
                        ]
                    else:
                        arguments = [
                            "claude",
                            "--",
                            "--model",
                            f"switchyard/{arm}",
                            "--tools",
                            "Read,Edit,Write,Bash",
                            "--allowedTools",
                            "Read",
                            "Edit",
                            "Write",
                            "Bash(python3:*)",
                            "-p",
                            instructions,
                        ]
                    status = run_task(
                        command + arguments,
                        cwd=task_dir,
                        env=environment,
                        log=log,
                        timeout=args.timeout,
                    )
                seconds = round(time.monotonic() - started, 3)
                accepted = check_acceptance(task_dir, task)
                results.append(
                    {
                        "arm": arm,
                        "harness": args.harness,
                        "task": task,
                        "trial": trial,
                        "agent_status": status,
                        "accepted": status == 0 and accepted,
                        "seconds": seconds,
                    }
                )
                (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    summary = summarize(output)
    if any(not row["accepted"] for row in results):
        raise SystemExit("Some tasks failed; inspect results.json and each task's agent.log and acceptance.log")
    if any(not row["decisions"] for row in summary):
        raise SystemExit("Routing telemetry is missing; inspect plugin validation and each arm's logs/events.jsonl")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(f"Example failed: {error}. Inspect the run directory; use a new --output to retry.") from None
