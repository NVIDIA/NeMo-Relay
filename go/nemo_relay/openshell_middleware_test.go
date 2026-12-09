// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nemo_relay

import (
	"encoding/json"
	"fmt"
	"net"
	"strings"
	"testing"
	"time"
)

func TestOpenShellMiddlewareRestartsWithRegisteredCallback(t *testing.T) {
	const name = "go-openshell-listener-test"
	config := json.RawMessage(fmt.Sprintf(`{"http_request":%q}`, name))
	if err := RegisterTrafficCheck(name, func(json.RawMessage) (json.RawMessage, error) {
		return json.RawMessage(`{"decision":{"action":"allow"}}`), nil
	}); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = DeregisterTrafficCheck(name) })

	address := "127.0.0.1:0"
	for range 3 {
		listener, err := StartOpenShellMiddleware(address, config)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = listener.Close() })
		address = listener.Address()
		host, port, err := net.SplitHostPort(address)
		if err != nil || host != "127.0.0.1" || port == "0" {
			t.Fatalf("unexpected bound address %q", address)
		}
		conn, err := net.DialTimeout("tcp", address, 5*time.Second)
		if err != nil {
			t.Fatal(err)
		}
		_ = conn.Close()
		if err := listener.Close(); err != nil {
			t.Fatal(err)
		}
		if err := listener.Close(); err != nil {
			t.Fatalf("repeated close: %v", err)
		}
	}

	if err := DeregisterTrafficCheck(name); err != nil {
		t.Fatal(err)
	}
	listener, err := StartOpenShellMiddleware(address, config)
	if listener != nil {
		_ = listener.Close()
	}
	if err == nil || !strings.Contains(err.Error(), name) {
		t.Fatalf("expected a missing named check, got %v", err)
	}
}
