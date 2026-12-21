// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nemo_relay

import (
	"encoding/json"
	"errors"
	"os"
	"os/exec"
	"runtime"
	"testing"
)

func TestSessionOverlappingCallsPreserveATOFParentage(t *testing.T) {
	exporter, err := NewAtofExporter(AtofExporterConfig{Sink: AtofFileSinkConfig{
		OutputDirectory: t.TempDir(), Filename: eventsJSONLFilename, Mode: AtofExporterModeOverwrite,
	}})
	requireNoError(t, err)
	defer exporter.Close()
	requireNoError(t, exporter.Register(t.Name()))
	defer exporter.Deregister(t.Name())
	path, err := exporter.Path()
	requireNoError(t, err)

	first, err := NewSession("sandbox-A", ScopeTypeAgent)
	requireNoError(t, err)
	second, err := NewSession("sandbox-B", ScopeTypeAgent)
	requireNoError(t, err)
	request := requestForTest(makeRequest())
	a, err := first.StartLLM("a", request)
	requireNoError(t, err)
	b, err := second.StartLLM("b", request)
	requireNoError(t, err)
	c, err := first.StartLLM("c", request)
	requireNoError(t, err)

	if err := first.Close(); !errors.Is(err, ErrSessionBusy) {
		t.Fatalf("close with active calls: %v", err)
	}
	if _, err := first.StartLLM("late", request); !errors.Is(err, ErrSessionClosed) {
		t.Fatalf("start after close: %v", err)
	}
	for _, call := range []*SessionCall{c, b, a} {
		done := make(chan error, 1)
		go func() { done <- call.End(json.RawMessage(`{}`)) }()
		requireNoError(t, <-done)
	}
	if err := a.End(nil); !errors.Is(err, ErrCallEnded) {
		t.Fatalf("duplicate end: %v", err)
	}
	requireNoError(t, first.Close())
	requireNoError(t, second.Close())
	requireNoError(t, first.Close())
	requireNoError(t, FlushSubscribers())
	requireNoError(t, exporter.ForceFlush())

	records := readAtofRecords(t, *path)
	ids := map[string]string{}
	for _, row := range records {
		if row["scope_category"] == "start" {
			name := row["name"].(string)
			if ids[name] != "" {
				t.Fatalf("duplicate start for %s", name)
			}
			ids[name], _ = row["uuid"].(string)
		}
	}
	if ids["sandbox-A"] == "" || ids["sandbox-B"] == "" || ids["sandbox-A"] == ids["sandbox-B"] {
		t.Fatalf("missing or shared session IDs: %v", ids)
	}
	parents := map[string]string{"a": "sandbox-A", "b": "sandbox-B", "c": "sandbox-A"}
	ends := map[string]int{}
	for _, row := range records {
		name := row["name"].(string)
		if parent, ok := parents[name]; ok && row["parent_uuid"] != ids[parent] {
			t.Fatalf("%s %s has parent %v, want %s", name, row["scope_category"], row["parent_uuid"], ids[parent])
		}
		if row["scope_category"] == "end" {
			if row["uuid"] != ids[name] {
				t.Fatalf("end does not match start: %v", row)
			}
			ends[name]++
		}
	}
	for _, name := range []string{"sandbox-A", "sandbox-B", "a", "b", "c"} {
		if ids[name] == "" || ends[name] != 1 {
			t.Fatalf("missing lifecycle for %s: ids %v, ends %v", name, ids, ends)
		}
	}
}

func TestSessionCloseRacesEnd(t *testing.T) {
	s, err := NewSession(t.Name(), ScopeTypeAgent)
	requireNoError(t, err)
	req := requestForTest(makeRequest())
	if _, err := s.StartLLM("invalid", LLMRequest{Content: json.RawMessage(`{`)}); err == nil {
		t.Fatal("invalid start succeeded")
	}
	call, err := s.StartLLM("valid", req)
	requireNoError(t, err)
	if err := call.End(json.RawMessage(`{`)); err == nil {
		t.Fatal("invalid end succeeded")
	}
	begin := make(chan struct{})
	done := make(chan error, 1)
	go func() { <-begin; done <- call.End(json.RawMessage(`{}`)) }()
	close(begin)
	if err := s.Close(); err != nil && !errors.Is(err, ErrSessionBusy) {
		t.Fatal(err)
	}
	requireNoError(t, <-done)
	requireNoError(t, s.Close())
}

func TestSessionRestoresAmbientScope(t *testing.T) {
	runWithTestScopeStack(t, func() {
		outer, err := PushScope("outer", ScopeTypeAgent)
		requireNoError(t, err)
		defer func() { requireNoError(t, PopScope(outer)) }()
		assertOuter := func() {
			t.Helper()
			current, err := GetHandle()
			requireNoError(t, err)
			if current.UUID() != outer.UUID() {
				t.Fatalf("ambient scope changed: got %s, want %s", current.UUID(), outer.UUID())
			}
		}
		s, err := NewSession("inner", ScopeTypeAgent)
		requireNoError(t, err)
		assertOuter()
		if _, err := s.StartLLM("bad", LLMRequest{Content: json.RawMessage(`{`)}); err == nil {
			t.Fatal("invalid request succeeded")
		}
		assertOuter()
		requireNoError(t, s.Close())
		assertOuter()
	})
}

// Use a fresh process so idle threads left by other tests cannot mask a pin.
func TestSessionIdleThreadGrowth(t *testing.T) {
	const child = "NEMO_RELAY_TEST_IDLE_SESSION_THREADS"
	if os.Getenv(child) != "1" {
		cmd := exec.Command(os.Args[0], "-test.run=^TestSessionIdleThreadGrowth$")
		cmd.Env = append(os.Environ(), child+"=1", "GOMAXPROCS=4")
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("idle session probe: %v\n%s", err, out)
		}
		return
	}
	const sessions = 200
	ready := make(chan error)
	release := make(chan struct{})
	finished := make(chan error, sessions)
	opened := 0
	t.Cleanup(func() {
		close(release)
		for i := 0; i < opened; i++ {
			if err := <-finished; err != nil {
				t.Error(err)
			}
		}
	})
	before, _ := runtime.ThreadCreateProfile(nil)
	for i := 0; i < sessions; i++ {
		go func() {
			s, err := NewSession("idle", ScopeTypeAgent)
			ready <- err
			if err == nil {
				<-release
				finished <- s.Close()
			}
		}()
		requireNoError(t, <-ready)
		opened++
	}
	parked, _ := runtime.ThreadCreateProfile(nil)
	// Allow incidental Go runtime threads, but reject a thread per sandbox.
	if parked-before >= sessions/2 {
		t.Fatalf("%d additional Go thread profiles for %d idle sessions", parked-before, sessions)
	}
}
