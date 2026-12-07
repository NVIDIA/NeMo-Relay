// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nemo_relay

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"

	"github.com/NVIDIA/NeMo-Relay/go/nemo_relay/inferencehttp"
)

// StartHTTP records an already-buffered provider JSON request. Pass only
// headers selected for telemetry. Repeated values retain their order. The
// Session determines event parentage and ids supply HTTP correlation fields.
func (s *Session) StartHTTP(name string, ids inferencehttp.Correlation, selected http.Header, body json.RawMessage, opts ...LLMCallOption) (*SessionCall, error) {
	if !json.Valid(body) {
		return nil, errors.New("inference request body must be JSON")
	}
	h, err := ids.Headers(selected)
	if err != nil {
		return nil, err
	}
	fields := make(map[string]any, len(h))
	for k, values := range h {
		key := strings.ToLower(k)
		if len(values) == 0 {
			continue
		}
		if _, ok := fields[key]; ok {
			return nil, fmt.Errorf("ambiguous casing for inference header %q", key)
		}
		if key == "anthropic-beta" {
			fields[key] = strings.Join(values, ",")
		} else if len(values) == 1 {
			fields[key] = values[0]
		} else {
			fields[key] = values
		}
	}
	headers, err := json.Marshal(fields)
	if err != nil {
		return nil, err
	}
	return s.StartLLM(name, LLMRequest{Headers: headers, Content: body}, opts...)
}

// EndHTTP records an observed final HTTP status and a buffered JSON response.
// Empty and non-JSON bodies are recorded as null. Use status zero for transport
// errors before a response. Error text may contain URLs or secrets and is omitted.
// If Relay rejects the response payload, retry on the same call with the same
// HTTP outcome and an acceptable payload or nil.
func (c *SessionCall) EndHTTP(status int, body json.RawMessage, transportErr error) error {
	if !(status == 0 && transportErr != nil) && (status < 200 || status > 599) {
		return fmt.Errorf("invalid final inference HTTP status %d", status)
	}
	metadata := make(map[string]any)
	if status != 0 {
		metadata["http.response.status_code"] = status
	}
	switch {
	case errors.Is(transportErr, context.Canceled):
		metadata["otel.status_code"] = "UNSET"
	case transportErr != nil:
		metadata["otel.status_code"] = "ERROR"
		metadata["error.type"] = "transport_error"
	case status >= 400:
		metadata["otel.status_code"] = "ERROR"
		metadata["error.type"] = fmt.Sprint(status)
	}
	if !json.Valid(body) {
		body = json.RawMessage("null")
	}
	payload, err := json.Marshal(metadata)
	if err != nil {
		return err
	}
	return c.End(body, WithLLMMetadata(payload))
}
