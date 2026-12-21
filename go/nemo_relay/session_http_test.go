// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nemo_relay

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"reflect"
	"strings"
	"sync"
	"testing"

	"github.com/NVIDIA/NeMo-Relay/go/nemo_relay/inferencehttp"
)

func TestSessionHTTPEvents(t *testing.T) {
	type snapshot struct{ data, metadata json.RawMessage }
	events := map[string]snapshot{}
	var mu sync.Mutex
	requireNoError(t, RegisterSubscriber(t.Name(), func(e Event) {
		if e.Category() != "llm" {
			return
		}
		mu.Lock()
		defer mu.Unlock()
		events[e.Name()+"/"+e.ScopeCategory()] = snapshot{append(json.RawMessage(nil), e.Data()...), append(json.RawMessage(nil), e.Metadata()...)}
	}))
	defer DeregisterSubscriber(t.Name())
	s, err := NewSession(t.Name(), ScopeTypeAgent)
	requireNoError(t, err)
	ids := inferencehttp.Correlation{SessionID: "sandbox", RequestID: "request-2"}
	h := http.Header{
		"X-Request-Tag":     {"first", "first", "last,with-comma"},
		"X-Empty":           nil,
		"Anthropic-Beta":    {"one", "two"},
		"Anthropic-Version": {"v1", "v2"},
		"Authorization":     {"secret", "other"},
	}
	for _, tc := range []struct {
		name      string
		status    int
		body      string
		transport error
		want      string
	}{
		{"success", 200, `{"ok":true}`, nil, "OK"},
		{"rejected", 429, "not JSON", nil, "ERROR"},
		{"cancelled", 0, "", context.Canceled, "UNSET"},
		{"network", 0, "", errors.New("sensitive transport detail"), "ERROR"},
	} {
		call, err := s.StartHTTP(tc.name, ids, h, json.RawMessage(`{"model":"example"}`))
		requireNoError(t, err)
		if err := call.EndHTTP(0, nil, nil); err == nil {
			t.Fatal("accepted invalid status")
		}
		requireNoError(t, call.EndHTTP(tc.status, json.RawMessage(tc.body), tc.transport))
		requireNoError(t, FlushSubscribers())
		mu.Lock()
		start, end := events[tc.name+"/start"], events[tc.name+"/end"]
		mu.Unlock()
		var input struct{ Headers map[string]any }
		requireNoError(t, json.Unmarshal(start.data, &input))
		wantHeaders := map[string]any{
			"x-nemo-relay-request-id": "request-2",
			"x-nemo-relay-session-id": "sandbox",
			"x-request-tag":           []any{"first", "first", "last,with-comma"},
			"anthropic-beta":          "one,two",
			"anthropic-version":       []any{"v1", "v2"},
		}
		if !reflect.DeepEqual(input.Headers, wantHeaders) {
			t.Fatalf("captured headers: got %v, want %v", input.Headers, wantHeaders)
		}
		var meta map[string]any
		requireNoError(t, json.Unmarshal(end.metadata, &meta))
		if meta["otel.status_code"] != tc.want {
			t.Fatalf("%s metadata: %v", tc.name, meta)
		}
		if tc.status != 0 && meta["http.response.status_code"] != float64(tc.status) {
			t.Fatalf("missing HTTP status: %v", meta)
		}
		if tc.name == "success" {
			var response map[string]bool
			requireNoError(t, json.Unmarshal(end.data, &response))
			if !response["ok"] {
				t.Fatal("missing response")
			}
		}
	}
	if _, err := s.StartHTTP("invalid", ids, nil, json.RawMessage("bad")); err == nil {
		t.Fatal("accepted non-JSON request")
	}
	requireNoError(t, s.Close())
}

func TestSessionHTTPRejectsInvalidHeaders(t *testing.T) {
	s, err := NewSession(t.Name(), ScopeTypeAgent)
	requireNoError(t, err)
	t.Cleanup(func() { requireNoError(t, s.Close()) })
	body := json.RawMessage(`{"model":"example"}`)
	for _, tc := range []struct {
		name string
		ids  inferencehttp.Correlation
		h    http.Header
		want string
	}{
		{"invalid correlation", inferencehttp.Correlation{RequestID: " padded"}, nil, "invalid correlation identifier"},
		{"duplicate casing", inferencehttp.Correlation{}, http.Header{"X-Captured": {"a"}, "x-captured": {"b"}}, "ambiguous casing"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			call, err := s.StartHTTP(tc.name, tc.ids, tc.h, body)
			if call != nil || err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("StartHTTP returned call=%v, err=%v; want %q", call, err, tc.want)
			}
		})
	}
}

func TestSessionHTTPCanRetryRejectedResponse(t *testing.T) {
	s, err := NewSession(t.Name(), ScopeTypeAgent)
	requireNoError(t, err)
	call, err := s.StartHTTP(t.Name(), inferencehttp.Correlation{}, nil, json.RawMessage(`{"model":"example"}`))
	requireNoError(t, err)

	deep := json.RawMessage(strings.Repeat("[", 256) + "null" + strings.Repeat("]", 256))
	if !json.Valid(deep) {
		t.Fatal("test requires syntactically valid JSON")
	}
	if err := call.EndHTTP(http.StatusBadGateway, deep, nil); err == nil {
		t.Fatal("native parser accepted an excessively nested response")
	}
	if err := s.Close(); !errors.Is(err, ErrSessionBusy) {
		t.Fatalf("Close returned %v; want ErrSessionBusy", err)
	}
	requireNoError(t, call.EndHTTP(http.StatusBadGateway, nil, nil))
	requireNoError(t, s.Close())
}
