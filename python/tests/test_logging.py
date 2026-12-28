# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import pytest

_LOG_ENVIRONMENT = (
    "NEMO_RELAY_LOG",
    "NEMO_RELAY_LOG_STDERR",
    "NEMO_RELAY_LOG_STDERR_FORMAT",
    "NEMO_RELAY_LOG_CONFIG_PATH",
)


def _run_nemo_relay(
    source: str = "import nemo_relay", *args: str, **logging_environment: str
) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    for name in _LOG_ENVIRONMENT:
        environment.pop(name, None)
    environment.update(logging_environment)
    if profile := environment.get("LLVM_PROFILE_FILE"):
        # Keep LLVM merge diagnostics out of stderr when Windows reuses a process ID.
        path = Path(profile)
        environment["LLVM_PROFILE_FILE"] = str(path.with_name(f"{uuid4().hex}-{path.name}"))
    return subprocess.run(
        [sys.executable, "-c", source, *args],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )


def test_binding_initializes_logging_from_environment() -> None:
    completed = _run_nemo_relay(
        'import nemo_relay; nemo_relay.info("default target")',
        NEMO_RELAY_LOG="info",
        NEMO_RELAY_LOG_STDERR_FORMAT="jsonl",
    )

    assert completed.returncode == 0, completed.stderr
    assert '"event":"logging_initialized"' in completed.stderr
    assert any(
        record.get("message") == "default target" and record["target"] == "nemo_relay.python"
        for record in map(json.loads, completed.stderr.splitlines())
    )


def test_binding_disables_stderr_logging_from_environment() -> None:
    completed = _run_nemo_relay(
        NEMO_RELAY_LOG="info",
        NEMO_RELAY_LOG_STDERR="false",
    )

    assert completed.returncode == 0, completed.stderr
    assert not completed.stderr


@pytest.mark.parametrize("signal", ["logs", "metrics", "traces"])
def test_otlp_export_failure_reports_to_stderr(signal: str) -> None:
    completed = _run_nemo_relay(
        """
import socket
import sys

import nemo_relay.scope as scope
from nemo_relay import (
    MetricKind,
    MetricMeasurement,
    MetricValueType,
    OpenTelemetryConfig,
    OpenTelemetryLogConfig,
    OpenTelemetryLogSubscriber,
    OpenTelemetryMetricConfig,
    OpenTelemetryMetricSubscriber,
    OpenTelemetrySubscriber,
)
from nemo_relay.scope import ScopeType

signal = sys.argv[1]
with socket.socket() as collector:
    # Reserve a port without listening so the exporter gets a connection failure.
    collector.bind(("127.0.0.1", 0))
    origin = f"http://127.0.0.1:{collector.getsockname()[1]}"
    endpoint = f"{origin}/v1/{signal}"
    if signal == "metrics":
        config = OpenTelemetryMetricConfig(endpoint)
        config.export_interval_millis = 600_000
        subscriber = OpenTelemetryMetricSubscriber(config)
    else:
        endpoint += "?token=private-otlp-endpoint"
        if signal == "logs":
            config = OpenTelemetryLogConfig(endpoint)
            config.scheduled_delay_millis = 600_000
            subscriber = OpenTelemetryLogSubscriber(config)
        else:
            subscriber = OpenTelemetrySubscriber(OpenTelemetryConfig("full", endpoint))

    subscriber.register("test-otlp-stderr")
    try:
        with scope.scope("agent", ScopeType.Agent) as handle:
            scope.event("mark", handle=handle, data={})
            scope.metric(
                "metrics",
                [MetricMeasurement("counter", MetricKind.Counter, MetricValueType.U64, 1)],
                handle=handle,
            )
        try:
            subscriber.force_flush()
        except RuntimeError as error:
            assert "provider error" in str(error)
        else:
            raise AssertionError(f"{signal} export unexpectedly succeeded")
        assert subscriber.runtime_diagnostics().get(f"otel.{signal}_export_failed") is not None
        print(origin)
    finally:
        subscriber.deregister("test-otlp-stderr")
        try:
            subscriber.shutdown()
        except RuntimeError as error:
            # The metric reader can attempt one more export during shutdown.
            assert signal == "metrics" and "metric provider error" in str(error)
""",
        signal,
        NEMO_RELAY_LOG_STDERR_FORMAT="jsonl",
    )

    assert completed.returncode == 0, completed.stderr
    records = [json.loads(line) for line in completed.stderr.splitlines()]
    failures = [record for record in records if record["event"] == f"otel_{signal}_export_failed"]
    assert failures, completed.stderr
    origin = completed.stdout.strip()
    expected_endpoint = f"{origin}/v1/metrics" if signal == "metrics" else origin
    for failure in failures:
        assert failure["level"] == "error"
        assert failure["target"] == "nemo_relay.observability"
        assert failure["fields"]["endpoint"] == expected_endpoint
    assert "private-otlp-endpoint" not in completed.stderr


def test_binding_rejects_invalid_logging_environment() -> None:
    completed = _run_nemo_relay(NEMO_RELAY_LOG="")

    assert completed.returncode != 0
    assert "NEMO_RELAY_LOG must not be empty" in completed.stderr


def test_binding_flushes_file_sink_during_shutdown(tmp_path) -> None:
    config_path = tmp_path / "logging.toml"
    log_path = tmp_path / "operational.jsonl"
    config_path.write_text(
        f"""[logging]
level = "info"
stderr_format = "human"
flush_interval_millis = 0

[[logging.sinks]]
path = {json.dumps(str(log_path))}
level = "info"
format = "jsonl"
queue_capacity = 16
"""
    )

    completed = _run_nemo_relay(NEMO_RELAY_LOG_CONFIG_PATH=str(config_path))

    assert completed.returncode == 0, completed.stderr
    assert '"event":"logging_shutdown_started"' in log_path.read_text()


def test_binding_emits_every_log_level_with_structured_fields(tmp_path) -> None:
    config_path = tmp_path / "logging.toml"
    log_path = tmp_path / "operational.jsonl"
    config_path.write_text(
        f"""[logging]
level = "trace"
stderr_format = "human"
flush_interval_millis = 0

[[logging.sinks]]
path = {json.dumps(str(log_path))}
level = "trace"
format = "jsonl"
queue_capacity = 16
"""
    )
    source = """
import nemo_relay

nemo_relay.trace("trace message", target="binding", fields={"ordinal": 0})
nemo_relay.debug("debug message", target="binding", fields={"ordinal": 1})
nemo_relay.info("info message", target="binding", fields={"ordinal": 2, "nested": {"ok": True}})
nemo_relay.warn("warn message", target="binding", fields={"ordinal": 3})
nemo_relay.error("error message", target="binding", fields={"ordinal": 4})
"""

    completed = _run_nemo_relay(source, NEMO_RELAY_LOG_CONFIG_PATH=str(config_path))

    assert completed.returncode == 0, completed.stderr
    records = [json.loads(line) for line in log_path.read_text().splitlines()]
    records_by_message = {record.get("message"): record for record in records}
    for ordinal, level in enumerate(("trace", "debug", "info", "warn", "error")):
        record = records_by_message[f"{level} message"]
        assert record["level"] == level
        assert record["target"] == "nemo_relay.python.binding"
        assert record["fields"]["ordinal"] == ordinal
    assert records_by_message["info message"]["fields"]["nested"] == {"ok": True}


@pytest.mark.parametrize("level", ["trace", "debug", "info", "warn", "error"])
def test_binding_rejects_non_object_log_fields(level: str) -> None:
    import nemo_relay

    with pytest.raises(TypeError, match="log fields must be an object"):
        getattr(nemo_relay, level)("invalid", fields=["not", "an", "object"])


@pytest.mark.parametrize("policy", [None, "required", "optional"])
def test_binding_file_sink_startup_failure_policy(tmp_path, policy) -> None:
    blocked = tmp_path / "private-path-sentinel"
    blocked.write_text("file")
    healthy = tmp_path / "healthy.jsonl"
    config = tmp_path / "logging.toml"
    policy_field = "" if policy is None else f'failure_policy = "{policy}"'
    config.write_text(
        f"""[logging]
level = "info"
stderr_enabled = false
[[logging.sinks]]
path = {json.dumps(str(blocked / "relay.jsonl"))}
{policy_field}
[[logging.sinks]]
path = {json.dumps(str(healthy))}
"""
    )
    completed = _run_nemo_relay(NEMO_RELAY_LOG_CONFIG_PATH=str(config))
    if policy == "optional":
        assert completed.returncode == 0, completed.stderr
        assert completed.stderr.count("optional logging sink logging.file.0 disabled") == 1
        assert "private-path-sentinel" not in completed.stderr
        assert '"event":"logging_shutdown_started"' in healthy.read_text()
    else:
        assert completed.returncode != 0
        assert "failed to open logging sink" in completed.stderr
