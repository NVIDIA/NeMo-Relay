// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Package inferencehttp prepares inference correlation headers for the Relay
// HTTP gateway or for local recording. It needs only the Go standard library.
package inferencehttp

import (
	"fmt"
	"net/http"
	"strings"
)

// Correlation supplies trusted application identifiers for one inference request.
// Empty fields remove the corresponding explicit Relay header from the result.
type Correlation struct {
	SessionID, SubagentID, ConversationID, GenerationID, RequestID string
}

// Headers copies base and replaces the five explicit Relay correlation headers.
// Pass the outbound headers for a gateway request, or only headers selected for
// recording for a local session. The returned map is writable even for nil base.
func (c Correlation) Headers(base http.Header) (http.Header, error) {
	fields := [...]struct{ name, value string }{
		{"X-Nemo-Relay-Session-Id", c.SessionID},
		{"X-Nemo-Relay-Subagent-Id", c.SubagentID},
		{"X-Nemo-Relay-Conversation-Id", c.ConversationID},
		{"X-Nemo-Relay-Generation-Id", c.GenerationID},
		{"X-Nemo-Relay-Request-Id", c.RequestID},
	}
	h := base.Clone()
	if h == nil {
		h = make(http.Header)
	}
	for _, field := range fields {
		for key := range h {
			if strings.EqualFold(key, field.name) {
				delete(h, key)
			}
		}
		if field.value == "" {
			continue
		}
		// Require a printable identifier that survives HTTP serialization unchanged.
		if strings.TrimSpace(field.value) != field.value || strings.IndexFunc(field.value, func(r rune) bool { return r < ' ' || r > '~' }) >= 0 {
			return nil, fmt.Errorf("invalid correlation identifier for %s", field.name)
		}
		h.Set(field.name, field.value)
	}
	return h, nil
}
