# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Register OpenShell hook checks and start an embedded listener."""

from collections.abc import Awaitable, Callable
from typing import TypeAlias

from . import Json
from ._native import _openshell_deregister_check, _openshell_register_check, _openshell_start
from ._native import _OpenShellService as Service

HookInput: TypeAlias = dict[str, Json]
HookOutcome: TypeAlias = dict[str, Json]
HookCheck: TypeAlias = Callable[[HookInput], HookOutcome | Awaitable[HookOutcome]]

__all__ = ["HookCheck", "HookInput", "HookOutcome", "Service", "deregister_check", "register_check", "start"]


def register_check(name: str, callback: HookCheck) -> None:
    """Register a named check for future listeners; existing listeners keep their selected check.

    Args:
        name: Name used to select the check when starting a listener.
        callback: Check that returns a hook outcome directly or as an awaitable.

    Returns:
        None.
    """
    _openshell_register_check(name, callback)


def deregister_check(name: str) -> bool:
    """Remove a check from future listener selections.

    Args:
        name: Name of the registered application check to remove.

    Returns:
        True if a check was removed; False if the name was not registered.
    """
    return _openshell_deregister_check(name)


async def start(address: str, config: Json) -> Service:
    """Bind a loopback listener using the already registered checks selected by config.

    Args:
        address: Loopback IP address and port to bind; port zero selects a free port.
        config: Listener configuration selecting registered OpenShell checks.

    Returns:
        The bound service handle. Await its close method to stop the listener.
    """
    return await _openshell_start(address, config)
