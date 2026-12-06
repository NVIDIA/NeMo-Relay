# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from nemo_relay import Json, LLMRequest


def filter_provider_headers(request: LLMRequest) -> dict[str, Json]:
    """Remove Relay correlation headers without modifying the request."""
    blocked_headers = {
        "x-dynamo-session-id",
        "x-dynamo-parent-session-id",
        "traceparent",
        "tracestate",
    }
    return {name: value for name, value in request.headers.items() if name.lower() not in blocked_headers}
