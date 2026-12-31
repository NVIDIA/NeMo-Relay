// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nemo_relay

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestOpenShellMiddlewareRestartsWithRegisteredCallback(t *testing.T) {
	const name = "go-openshell-listener-test"
	config := json.RawMessage(fmt.Sprintf(`{"http_request":%q}`, name))
	if err := RegisterOpenShellCheck(name, func(json.RawMessage) (json.RawMessage, error) {
		return json.RawMessage(`{"decision":{"action":"allow"}}`), nil
	}); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = DeregisterOpenShellCheck(name) })

	address := "127.0.0.1:0"
	for range 3 {
		listener, err := StartOpenShell(address, config)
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

	if err := DeregisterOpenShellCheck(name); err != nil {
		t.Fatal(err)
	}
	listener, err := StartOpenShell(address, config)
	if listener != nil {
		_ = listener.Close()
	}
	if err == nil || !strings.Contains(err.Error(), name) {
		t.Fatalf("expected a missing named check, got %v", err)
	}
}

type openShellHookInput struct {
	Context struct {
		Hook      string     `json:"hook"`
		Path      string     `json:"path"`
		RequestID string     `json:"request_id"`
		SandboxID string     `json:"sandbox_id"`
		Headers   [][]string `json:"headers"`
	} `json:"context"`
	Event struct {
		Phase string `json:"phase"`
		Data  []byte `json:"data"`
	} `json:"event"`
	State []int `json:"state"`
}

type openShellHookObservation struct {
	mutex  sync.Mutex
	inputs []openShellHookInput
}

func (observation *openShellHookObservation) check(input json.RawMessage) (json.RawMessage, error) {
	var value openShellHookInput
	if err := json.Unmarshal(input, &value); err != nil {
		return nil, err
	}
	observation.mutex.Lock()
	observation.inputs = append(observation.inputs, value)
	observation.mutex.Unlock()
	if value.Context.Path == "/relay-fixture/error" {
		return nil, errors.New("Go OpenShell callback failed")
	}
	decision := map[string]any{"action": "allow"}
	switch value.Event.Phase {
	case "http_head":
		decision["action"] = "inspect_body"
		for _, header := range value.Context.Headers {
			if len(header) == 2 && header[0] == "x-relay-smoke-case" && header[1] == "http_request_deny" {
				decision["action"] = "deny"
			}
		}
		if value.Context.Path == "/relay-fixture/invalid" {
			decision = map[string]any{"action": "replace_text", "text": "invalid at preflight"}
		}
	case "http_body":
		var body map[string]any
		if err := json.Unmarshal(value.Event.Data, &body); err != nil {
			return nil, err
		}
		if body["model"] != "fixture-model" || body["input"] != "fixture input" {
			return nil, fmt.Errorf("unexpected OpenShell request body: %s", value.Event.Data)
		}
		for _, header := range value.Context.Headers {
			if len(header) != 2 || header[0] != "x-relay-smoke-case" || header[1] != "http_request_raw_rewrite" {
				continue
			}
			body["metadata"] = map[string]any{"relay_smoke_marker": "raw-request-rewritten"}
			replacement, err := json.Marshal(body)
			if err != nil {
				return nil, err
			}
			octets := make([]int, len(replacement))
			for index, value := range replacement {
				octets[index] = int(value)
			}
			decision = map[string]any{"action": "replace_bytes", "data": octets}
		}
	}
	return json.Marshal(map[string]any{"decision": decision, "state": []int{42}})
}

func runOpenShellHookClient(t *testing.T, address, scenario string) {
	t.Helper()
	executable := os.Getenv("NEMO_RELAY_TEST_OPENSHELL_HOOK_CLIENT")
	if executable == "" {
		_, source, _, _ := runtime.Caller(0)
		executable = filepath.Join(filepath.Dir(source), "..", "..", "target", "debug", "nemo-relay-openshell-hook-client")
		if runtime.GOOS == "windows" {
			executable += ".exe"
		}
	}
	commandContext, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	command := exec.CommandContext(commandContext, executable, "--endpoint", "http://"+address, "--scenario", scenario)
	output, err := command.CombinedOutput()
	if err != nil {
		t.Fatalf("OpenShell %s exchange failed: %v\n%s", scenario, err, output)
	}
	var result struct {
		Scenario    string  `json:"scenario"`
		Action      string  `json:"action"`
		Replacement *string `json:"replacement"`
		GRPCCode    *string `json:"grpc_code"`
	}
	if err := json.Unmarshal(output, &result); err != nil {
		t.Fatalf("invalid hook client result: %v\n%s", err, output)
	}
	expectedAction := map[string]string{
		"allow": "allow", "rewrite": "replace", "deny": "deny",
		"callback-error": "error", "invalid-decision": "error",
	}[scenario]
	if result.Scenario != scenario || result.Action != expectedAction {
		t.Fatalf("unexpected hook result: %s", output)
	}
	if expectedAction == "error" {
		if result.GRPCCode == nil || *result.GRPCCode != "FailedPrecondition" {
			t.Fatalf("unexpected callback failure: %s", output)
		}
	} else if result.GRPCCode != nil {
		t.Fatalf("successful hook exchange reported an error: %s", output)
	}
	if scenario == "rewrite" {
		if result.Replacement == nil {
			t.Fatalf("missing replacement body: %s", output)
		}
		var body struct {
			Metadata struct {
				Marker string `json:"relay_smoke_marker"`
			} `json:"metadata"`
		}
		if err := json.Unmarshal([]byte(*result.Replacement), &body); err != nil || body.Metadata.Marker != "raw-request-rewritten" {
			t.Fatalf("unexpected replacement body: %s", *result.Replacement)
		}
	}
}

func TestOpenShellCallbackExchangesAndFailureRecovery(t *testing.T) {
	const name = "go-openshell-callback-exchanges"
	observation := &openShellHookObservation{}
	if err := RegisterOpenShellCheck(name, observation.check); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = DeregisterOpenShellCheck(name) })
	listener, err := StartOpenShell("127.0.0.1:0", json.RawMessage(fmt.Sprintf(`{"http_request":%q}`, name)))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = listener.Close() })
	for _, scenario := range []string{"allow", "rewrite", "deny", "callback-error", "invalid-decision", "allow"} {
		t.Run(scenario, func(t *testing.T) { runOpenShellHookClient(t, listener.Address(), scenario) })
	}
	observation.mutex.Lock()
	defer observation.mutex.Unlock()
	var heads, bodies int
	for _, input := range observation.inputs {
		if input.Context.Hook != "http_request" || input.Context.RequestID == "" || input.Context.SandboxID == "" {
			t.Fatalf("missing callback context: %+v", input.Context)
		}
		switch input.Event.Phase {
		case "http_head":
			heads++
			if len(input.State) != 0 {
				t.Fatalf("state leaked between requests: %v", input.State)
			}
		case "http_body":
			bodies++
			if len(input.State) != 1 || input.State[0] != 42 {
				t.Fatalf("callback state was not retained: %v", input.State)
			}
		}
	}
	if heads != 6 || bodies != 3 {
		t.Fatalf("expected six preflights and three bodies, got %d and %d", heads, bodies)
	}
}

func TestOpenShellDeregistrationPreservesSelectedCallbackOwnership(t *testing.T) {
	const name = "go-openshell-owned-callback"
	config := json.RawMessage(fmt.Sprintf(`{"http_request":%q}`, name))
	initialClosures := registeredClosureCount()
	observation := &openShellHookObservation{}
	if err := RegisterOpenShellCheck(name, observation.check); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = DeregisterOpenShellCheck(name) })
	if err := RegisterOpenShellCheck(name, observation.check); err == nil {
		t.Fatal("duplicate check registration succeeded")
	}
	if count := registeredClosureCount(); count != initialClosures+1 {
		t.Fatalf("failed registration retained a callback: %d closures", count)
	}
	selected, err := StartOpenShell("127.0.0.1:0", config)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = selected.Close() })
	if err := DeregisterOpenShellCheck(name); err != nil {
		t.Fatal(err)
	}
	if count := registeredClosureCount(); count != initialClosures+1 {
		t.Fatalf("selected listener lost callback ownership: %d closures", count)
	}
	runOpenShellHookClient(t, selected.Address(), "allow")
	missing, err := StartOpenShell("127.0.0.1:0", config)
	if missing != nil {
		_ = missing.Close()
	}
	if err == nil || !strings.Contains(err.Error(), name) {
		t.Fatalf("future listener selected a deregistered callback: %v", err)
	}
	if err := RegisterOpenShellCheck(name, func(json.RawMessage) (json.RawMessage, error) {
		return json.RawMessage(`{"decision":{"action":"deny"}}`), nil
	}); err != nil {
		t.Fatal(err)
	}
	replacement, err := StartOpenShell("127.0.0.1:0", config)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = replacement.Close() })
	runOpenShellHookClient(t, replacement.Address(), "deny")
	runOpenShellHookClient(t, selected.Address(), "allow")
	if err := DeregisterOpenShellCheck(name); err != nil {
		t.Fatal(err)
	}
	if err := selected.Close(); err != nil {
		t.Fatal(err)
	}
	if err := replacement.Close(); err != nil {
		t.Fatal(err)
	}
	if count := registeredClosureCount(); count != initialClosures {
		t.Fatalf("closed listeners retained callbacks: got %d closures, want %d", count, initialClosures)
	}
}
