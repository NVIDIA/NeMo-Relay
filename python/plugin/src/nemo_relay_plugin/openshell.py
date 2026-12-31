# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenShell hook callback contracts and component-owned registration."""

from collections.abc import Awaitable, Callable
from typing import TypeAlias

Json: TypeAlias = None | bool | int | float | str | list["Json"] | dict[str, "Json"]
HookInput: TypeAlias = dict[str, Json]
HookOutcome: TypeAlias = dict[str, Json]
HookCheck: TypeAlias = Callable[[HookInput], HookOutcome | Awaitable[HookOutcome]]


class Registration:
    """A registration view owned by the worker component's existing context."""

    def __init__(self, register: Callable[[str, HookCheck], None]) -> None:
        self._register = register

    def register_check(self, name: str, callback: HookCheck) -> None:
        """Register a named phase-aware OpenShell check, with synchronous or async results."""
        self._register(name, callback)
