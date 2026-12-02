# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared Deep Agents observability helpers."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any, cast

import nemo_relay
from nemo_relay.integrations._json_values import relay_scalar

_logger = logging.getLogger(__name__)


def event_base_name(kind: str) -> str:
    """Return a stable event base name for a Deep Agents category."""
    return {
        "human_in_the_loop": "DeepAgents Human In The Loop",
        "skill": "DeepAgents Skills",
    }.get(kind, "DeepAgents")


def json_safe(value: Any) -> nemo_relay.Json:
    """Return a conservative JSON-compatible value."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return relay_scalar(int.__int__(value))
    if isinstance(value, float):
        return relay_scalar(float.__float__(value))
    if isinstance(value, str):
        return relay_scalar(str.__str__(value))
    if isinstance(value, Mapping):
        return {cast(str, relay_scalar(str(key))): json_safe(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return [json_safe(item) for item in value]
    if isinstance(value, bytes | bytearray):
        return f"<{type(value).__name__}: {len(value)} bytes>"
    return repr(value)


def emit_mark(
    base_name: str,
    kind: str,
    phase: str,
    data: Mapping[str, Any],
    *,
    metadata: Mapping[str, Any] | None = None,
    handle: nemo_relay.ScopeHandle | None = None,
) -> None:
    """Emit a Deep Agents mark event without changing framework behavior."""
    event_metadata: dict[str, Any] = {
        "integration": "deepagents",
        "deepagents_kind": kind,
        "phase": phase,
    }
    if metadata:
        event_metadata.update(metadata)

    try:
        nemo_relay.scope.event(
            f"{base_name} {phase.title()}",
            handle=handle,
            data=json_safe(data),
            metadata=json_safe(event_metadata),
        )
    except Exception:
        _logger.debug("NeMo Relay: Deep Agents mark emission failed", exc_info=True)
