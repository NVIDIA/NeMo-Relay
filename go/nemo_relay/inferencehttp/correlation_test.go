// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package inferencehttp

import (
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestGatewayHeadersOnWire(t *testing.T) {
	received := make(chan http.Header, 1)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		received <- req.Header
		w.WriteHeader(http.StatusNoContent)
	}))
	defer server.Close()
	req, err := http.NewRequest(http.MethodPost, server.URL, nil)
	if err != nil {
		t.Fatal(err)
	}
	base := http.Header{"x-nemo-relay-session-id": {"stale"}, "X-Nemo-Relay-Request-Id": {"stale"}, "X-Provider": {"a", "b"}}
	ids := Correlation{SessionID: "sandbox-1", SubagentID: "agent", ConversationID: "chat", GenerationID: "gen"}
	req.Header, err = ids.Headers(base)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := server.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	got := <-received
	for key, want := range map[string]string{"session": "sandbox-1", "subagent": "agent", "conversation": "chat", "generation": "gen", "request": ""} {
		if v := got.Get("X-Nemo-Relay-" + key + "-Id"); v != want {
			t.Errorf("%s = %q, want %q", key, v, want)
		}
	}
	if len(got.Values("X-Provider")) != 2 || base["x-nemo-relay-session-id"][0] != "stale" {
		t.Fatal("base headers lost or mutated")
	}
	if h, err := (Correlation{RequestID: "a\r\nb"}).Headers(base); err == nil || h != nil {
		t.Fatal("invalid identifier accepted")
	}
}

func TestCorrelationHeadersWithoutBase(t *testing.T) {
	h, err := (Correlation{RequestID: "request-1"}).Headers(nil)
	if err != nil {
		t.Fatal(err)
	}
	if got := h.Get("X-Nemo-Relay-Request-Id"); got != "request-1" {
		t.Fatalf("request ID = %q, want request-1", got)
	}
}
