// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nemo_relay

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

const eventsJSONLFilename = "events.jsonl"

func TestNewAtofExporterConfigDefaults(t *testing.T) {
	config := NewAtofExporterConfig()
	file, ok := config.Sink.(AtofFileSinkConfig)
	if !ok || file.Mode != AtofExporterModeAppend {
		t.Fatalf("expected default append file sink, got %#v", config.Sink)
	}
	config.Sink = AtofStreamSinkConfig{
		URL:             "http://localhost:8080/events",
		Transport:       AtofEndpointTransportHTTPPost,
		Headers:         map[string]string{"X-Test": "yes"},
		HeaderEnv:       map[string]string{"authorization": "NEMO_RELAY_ATOF_AUTH"},
		TimeoutMillis:   1000,
		FieldNamePolicy: AtofEndpointFieldNamePolicyReplaceDots,
	}
	stream := config.Sink.(AtofStreamSinkConfig)
	if stream.Transport != AtofEndpointTransportHTTPPost ||
		stream.FieldNamePolicy != AtofEndpointFieldNamePolicyReplaceDots {
		t.Fatalf("unexpected stream sink: %#v", stream)
	}
	serialized, err := json.Marshal(config)
	if err != nil {
		t.Fatalf("marshal config failed: %v", err)
	}
	if !strings.Contains(string(serialized), `"field_name_policy":"replace_dots"`) ||
		!strings.Contains(string(serialized), `"header_env":{"authorization":"NEMO_RELAY_ATOF_AUTH"}`) {
		t.Fatalf("expected stream sink settings in serialized config, got %s", serialized)
	}
}

func TestAtofSinkConfigConstructorsSerializeTheirDiscriminators(t *testing.T) {
	file := NewAtofFileSinkConfig()
	if file.Mode != AtofExporterModeAppend {
		t.Fatalf("file sink mode = %q, want append", file.Mode)
	}
	fileJSON, err := json.Marshal(file)
	if err != nil {
		t.Fatalf("marshal file sink: %v", err)
	}
	if !strings.Contains(string(fileJSON), `"type":"file"`) {
		t.Fatalf("file sink discriminator missing: %s", fileJSON)
	}

	stream := NewAtofStreamSinkConfig("http://localhost:8080/events")
	if stream.Transport != AtofEndpointTransportHTTPPost || stream.TimeoutMillis != 3000 ||
		stream.FieldNamePolicy != AtofEndpointFieldNamePolicyPreserve {
		t.Fatalf("unexpected stream sink defaults: %#v", stream)
	}
	streamJSON, err := json.Marshal(stream)
	if err != nil {
		t.Fatalf("marshal stream sink: %v", err)
	}
	if !strings.Contains(string(streamJSON), `"type":"stream"`) {
		t.Fatalf("stream sink discriminator missing: %s", streamJSON)
	}
}

func TestAtofExporterLifecycleWritesRawJSONL(t *testing.T) {
	dir := t.TempDir()
	exporter, err := NewAtofExporter(AtofExporterConfig{Sink: AtofFileSinkConfig{
		OutputDirectory: dir,
		Mode:            AtofExporterModeOverwrite,
		Filename:        eventsJSONLFilename,
	}})
	requireNoError(t, err, "NewAtofExporter failed")
	defer exporter.Close()

	path, err := exporter.Path()
	requireNoError(t, err, "Path failed")
	if path == nil {
		t.Fatal("expected file exporter path")
	}
	requireEqual(t, filepath.Base(*path), eventsJSONLFilename, "expected %s path", eventsJSONLFilename)

	name := "go_atof_" + time.Now().Format("150405.000000")
	requireNoError(t, exporter.Register(name), "Register failed")
	stack, err := NewScopeStack()
	requireNoError(t, err, "NewScopeStack failed")
	defer stack.Close()
	var runErr error
	stack.Run(func() {
		handle, err := PushScope("atof_scope", ScopeTypeAgent, WithInput(json.RawMessage(`{"scope":true}`)))
		if err != nil {
			runErr = err
			return
		}
		if err := EmitEvent("atof_mark", WithEventParent(handle), WithEventData(json.RawMessage(`{"step":1}`))); err != nil {
			runErr = err
			return
		}
		runErr = PopScope(handle, WithOutput(json.RawMessage(`{"done":true}`)))
	})
	requireNoError(t, runErr, "scope lifecycle failed")
	requireNoError(t, exporter.Deregister(name), "Deregister failed")
	requireNoError(t, exporter.Deregister(name), "repeated Deregister should be safe")
	requireNoError(t, exporter.ForceFlush(), "ForceFlush failed")
	requireNoError(t, exporter.Shutdown(), "Shutdown failed")

	records := readAtofRecords(t, *path)
	if len(records) != 3 {
		t.Fatalf("expected 3 records, got %d", len(records))
	}
	if records[0]["kind"] != "scope" || records[0]["name"] != "atof_scope" {
		t.Fatalf("unexpected first record: %#v", records[0])
	}
	if records[1]["kind"] != "mark" || records[1]["name"] != "atof_mark" {
		t.Fatalf("unexpected mark record: %#v", records[1])
	}
	if records[2]["scope_category"] != "end" {
		t.Fatalf("expected end scope record, got %#v", records[2])
	}
}

func TestAtofExporterRuntimeDiagnosticsStayEmptyForAFileSink(t *testing.T) {
	exporter, err := NewAtofExporter(AtofExporterConfig{Sink: AtofFileSinkConfig{
		OutputDirectory: t.TempDir(),
		Filename:        eventsJSONLFilename,
	}})
	requireNoError(t, err, "NewAtofExporter failed")
	defer exporter.Close()

	name := "go_atof_file_diag_" + time.Now().Format("150405.000000")
	requireNoError(t, exporter.Register(name), "Register failed")
	runWithTestScopeStack(t, func() {
		requireNoError(t, EmitEvent("atof_file_mark"), "EmitEvent failed")
	})
	requireNoError(t, exporter.Deregister(name), "Deregister failed")
	requireNoError(t, exporter.ForceFlush(), "ForceFlush failed")
	requireNoError(t, exporter.Shutdown(), "Shutdown failed")

	diagnostics, err := exporter.RuntimeDiagnostics()
	requireNoError(t, err, "RuntimeDiagnostics failed")
	if len(diagnostics) != 0 {
		t.Fatalf("expected no diagnostics for a file sink, got %#v", diagnostics)
	}
}

func TestAtofExporterRuntimeDiagnosticsRecordRejectedDeliveries(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	defer server.Close()

	exporter, err := NewAtofExporter(AtofExporterConfig{Sink: AtofStreamSinkConfig{
		URL:           server.URL + "/events",
		Transport:     AtofEndpointTransportHTTPPost,
		TimeoutMillis: 5000,
	}})
	requireNoError(t, err, "NewAtofExporter failed")
	defer exporter.Close()

	name := "go_atof_rejected_diag_" + time.Now().Format("150405.000000")
	requireNoError(t, exporter.Register(name), "Register failed")
	runWithTestScopeStack(t, func() {
		requireNoError(t, EmitEvent("atof_rejected_mark"), "EmitEvent failed")
	})
	requireNoError(t, exporter.Deregister(name), "Deregister failed")
	requireNoError(t, exporter.ForceFlush(), "ForceFlush failed")
	requireNoError(t, exporter.Shutdown(), "Shutdown failed")

	diagnostics, err := exporter.RuntimeDiagnostics()
	requireNoError(t, err, "RuntimeDiagnostics failed")
	if len(diagnostics) != 1 {
		t.Fatalf("expected one diagnostic, got %#v", diagnostics)
	}
	requireEqual(t, diagnostics[0].Code, "atof.stream_delivery_failed", "unexpected code")
	if diagnostics[0].Count != 1 {
		t.Fatalf("unexpected count: %d", diagnostics[0].Count)
	}
	requireEqual(
		t,
		diagnostics[0].Message,
		"ATOF http_post stream to "+server.URL+" returned status 503 Service Unavailable",
		"unexpected message",
	)
}

func TestAtofExporterAppendAndOverwriteModes(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, eventsJSONLFilename)
	if err := os.WriteFile(path, []byte("{\"existing\":true}\n"), 0o600); err != nil {
		t.Fatalf("write seed file: %v", err)
	}

	appendExporter, err := NewAtofExporter(AtofExporterConfig{Sink: AtofFileSinkConfig{
		OutputDirectory: dir,
		Filename:        eventsJSONLFilename,
	}})
	if err != nil {
		t.Fatalf("append NewAtofExporter failed: %v", err)
	}
	if err := appendExporter.Shutdown(); err != nil {
		t.Fatalf("append Shutdown failed: %v", err)
	}
	appendExporter.Close()
	if got := string(mustReadFile(t, path)); got != "{\"existing\":true}\n" {
		t.Fatalf("append mode changed file: %q", got)
	}

	overwriteExporter, err := NewAtofExporter(AtofExporterConfig{Sink: AtofFileSinkConfig{
		OutputDirectory: dir,
		Mode:            AtofExporterModeOverwrite,
		Filename:        eventsJSONLFilename,
	}})
	if err != nil {
		t.Fatalf("overwrite NewAtofExporter failed: %v", err)
	}
	if err := overwriteExporter.Shutdown(); err != nil {
		t.Fatalf("overwrite Shutdown failed: %v", err)
	}
	overwriteExporter.Close()
	if got := string(mustReadFile(t, path)); got != "" {
		t.Fatalf("overwrite mode did not truncate file: %q", got)
	}
}

func readAtofRecords(t *testing.T, path string) []map[string]interface{} {
	t.Helper()
	content := strings.TrimSpace(string(mustReadFile(t, path)))
	if content == "" {
		return nil
	}
	lines := strings.Split(content, "\n")
	records := make([]map[string]interface{}, 0, len(lines))
	for _, line := range lines {
		var record map[string]interface{}
		if err := json.Unmarshal([]byte(line), &record); err != nil {
			t.Fatalf("invalid JSONL record %q: %v", line, err)
		}
		records = append(records, record)
	}
	return records
}

func mustReadFile(t *testing.T, path string) []byte {
	t.Helper()
	content, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	return content
}

func requireNoError(t *testing.T, err error, message ...string) {
	t.Helper()
	if err == nil {
		return
	}
	if len(message) > 0 {
		t.Fatalf("%s: %v", message[0], err)
	}
	t.Fatal(err)
}

func requireEqual[T comparable](t *testing.T, got T, want T, message string, args ...any) {
	t.Helper()
	if got != want {
		t.Fatalf(message+", got %q", append(args, got)...)
	}
}
