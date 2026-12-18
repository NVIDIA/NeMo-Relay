// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nemo_relay

import (
	"strings"
	"testing"
)

func TestPiiRedactionConfigHelpers(t *testing.T) {
	config := NewPiiRedactionConfig()
	if config.Version != 1 || config.Mode != "builtin" || !config.Input || !config.Output || !config.Mark || !config.ToolInput || !config.ToolOutput || config.Priority != 100 {
		t.Fatalf("unexpected PII redaction defaults: %#v", config)
	}
	if config.Builtin == nil || config.Builtin.Action != "remove" || len(config.Builtin.TargetPaths) != 0 || len(config.Builtin.TargetPathGlobs) != 0 || config.Builtin.CustomMarkPayloadPolicy != "" || len(config.Builtin.MetricStringAttributeAllowlist) != 0 {
		t.Fatalf("unexpected default built-in redaction config: %#v", config.Builtin)
	}
	builtin := NewPiiRedactionBuiltinConfig()
	if builtin.Action != "remove" || len(builtin.TargetPaths) != 0 || len(builtin.TargetPathGlobs) != 0 || builtin.CustomMarkPayloadPolicy != "" || len(builtin.MetricStringAttributeAllowlist) != 0 {
		t.Fatalf("unexpected built-in redaction defaults: %#v", builtin)
	}
	local := NewPiiRedactionLocalModelConfig()
	if local != (PiiRedactionLocalModelConfig{}) {
		t.Fatalf("unexpected local model defaults: %#v", local)
	}

	config.Builtin = &builtin
	config.Builtin.Preset = "trajectory_context"
	config.Builtin.CustomMarkPayloadPolicy = "preserve"
	config.Builtin.MetricStringAttributeAllowlist = map[string][]string{"gen_ai.operation.name": {"chat"}}
	component := PiiRedactionComponent(config)
	if component.Kind != PiiRedactionPluginKind || !component.Enabled {
		t.Fatalf("unexpected PII redaction component: %#v", component)
	}
	if component.Config["mode"] != "builtin" || component.Config["priority"] != float64(100) {
		t.Fatalf("unexpected serialized config: %#v", component.Config)
	}
	if component.Config["mark"] != true {
		t.Fatalf("expected mark redaction to be enabled: %#v", component.Config)
	}
	serializedBuiltin, ok := component.Config["builtin"].(map[string]any)
	if !ok {
		t.Fatalf("expected serialized builtin object, got %#v", component.Config["builtin"])
	}
	if _, ok := serializedBuiltin["action"]; ok {
		t.Fatalf("trajectory-context config must omit the legacy action: %#v", serializedBuiltin)
	}
	if serializedBuiltin["preset"] != "trajectory_context" || serializedBuiltin["custom_mark_payload_policy"] != "preserve" {
		t.Fatalf("expected trajectory-context builtin settings: %#v", serializedBuiltin)
	}
	allowlist, ok := serializedBuiltin["metric_string_attribute_allowlist"].(map[string]any)
	if !ok || len(allowlist) != 1 {
		t.Fatalf("expected serialized metric allowlist: %#v", serializedBuiltin)
	}
	report, err := ValidatePiiRedactionConfig(config)
	if err != nil {
		t.Fatalf("ValidatePiiRedactionConfig failed: %v", err)
	}
	if len(report.Diagnostics) != 0 {
		t.Fatalf("expected trajectory-context config to validate: %#v", report.Diagnostics)
	}
}

func TestPiiRedactionProfilesOmitLegacyFields(t *testing.T) {
	disabled := false
	firstPriority := int32(0)
	config := PiiRedactionConfig{
		Version: 1,
		Profiles: []PiiRedactionProfile{
			{Priority: &firstPriority, Builtin: &PiiRedactionBuiltinConfig{Action: "mask", Detector: "email"}},
			{
				Mode:    "targeted",
				Targets: []PiiRedactionDocumentTarget{{Document: "llm.response.normalized", Globs: []string{"/reasoning_parts/*/text"}}},
				Builtin: &PiiRedactionBuiltinConfig{Action: "redact", Detector: "api_key"},
			},
			{Enabled: &disabled, Builtin: &PiiRedactionBuiltinConfig{Action: "redact", Detector: "phone"}},
		},
	}

	component := PiiRedactionComponent(config)
	for _, field := range []string{"mode", "input", "output", "mark", "tool_input", "tool_output", "priority"} {
		if _, ok := component.Config[field]; ok {
			t.Fatalf("profiles config must omit %q: %#v", field, component.Config)
		}
	}
	profiles, ok := component.Config["profiles"].([]any)
	if !ok || len(profiles) != 3 {
		t.Fatalf("expected three serialized profiles: %#v", component.Config["profiles"])
	}
	first, _ := profiles[0].(map[string]any)
	second, _ := profiles[1].(map[string]any)
	third, _ := profiles[2].(map[string]any)
	if first["priority"] != float64(0) || second["mode"] != "targeted" || third["enabled"] != false {
		t.Fatalf("unexpected serialized profiles: %#v", profiles)
	}
	if _, ok := second["enabled"]; ok {
		t.Fatalf("an unset Enabled must use the runtime default: %#v", second)
	}
	report, err := ValidatePiiRedactionConfig(config)
	if err != nil {
		t.Fatalf("ValidatePiiRedactionConfig failed: %v", err)
	}
	if len(report.Diagnostics) != 0 {
		t.Fatalf("expected profiles config to validate: %#v", report.Diagnostics)
	}

	config.Mode = "targeted"
	report, err = ValidatePiiRedactionConfig(config)
	if err != nil {
		t.Fatalf("ValidatePiiRedactionConfig failed: %v", err)
	}
	if len(report.Diagnostics) != 1 || report.Diagnostics[0].Field == nil || *report.Diagnostics[0].Field != "mode" {
		t.Fatalf("expected a mode diagnostic next to profiles, got %#v", report.Diagnostics)
	}
}

func TestPiiRedactionEmptyProfilesReachRelay(t *testing.T) {
	config := NewPiiRedactionConfig()
	config.Builtin = &PiiRedactionBuiltinConfig{Action: "redact", Detector: "email"}
	config.Profiles = []PiiRedactionProfile{}

	profiles, ok := PiiRedactionComponent(config).Config["profiles"].([]any)
	if !ok || len(profiles) != 0 {
		t.Fatalf("an empty Profiles slice must be sent as an empty list: %#v", PiiRedactionComponent(config).Config)
	}
	report, err := ValidatePiiRedactionConfig(config)
	if err != nil {
		t.Fatalf("ValidatePiiRedactionConfig failed: %v", err)
	}
	found := false
	for _, diagnostic := range report.Diagnostics {
		if diagnostic.Field != nil && *diagnostic.Field == "profiles" &&
			diagnostic.Message == "profiles must contain at least one enabled redaction profile" {
			found = true
		}
	}
	if !found {
		t.Fatalf("expected the empty profiles diagnostic, got %#v", report.Diagnostics)
	}

	config.Profiles = nil
	component := PiiRedactionComponent(config)
	if _, ok := component.Config["profiles"]; ok {
		t.Fatalf("a nil Profiles must be omitted: %#v", component.Config)
	}
	if component.Config["mode"] != "builtin" || component.Config["input"] != true {
		t.Fatalf("a nil Profiles must keep the single-policy fields: %#v", component.Config)
	}
	report, err = ValidatePiiRedactionConfig(config)
	if err != nil {
		t.Fatalf("ValidatePiiRedactionConfig failed: %v", err)
	}
	if len(report.Diagnostics) != 0 {
		t.Fatalf("expected the single-policy config to validate: %#v", report.Diagnostics)
	}
}

func TestPiiRedactionValidationRejectsBadValues(t *testing.T) {
	config := NewPiiRedactionConfig()
	config.Input = false
	config.Output = false
	builtin := NewPiiRedactionBuiltinConfig()
	builtin.Action = "mask"
	builtin.Detector = "not_a_detector"
	config.Builtin = &builtin

	report, err := ValidatePiiRedactionConfig(config)
	if err != nil {
		t.Fatalf("ValidatePiiRedactionConfig failed: %v", err)
	}
	for _, diagnostic := range report.Diagnostics {
		if diagnostic.Field != nil && *diagnostic.Field == "builtin.detector" {
			return
		}
	}
	t.Fatalf("expected builtin.detector diagnostic, got %#v", report.Diagnostics)
}

func TestPiiRedactionValidationRequiresTrajectoryPresetForTrajectoryOptions(t *testing.T) {
	tests := []struct {
		name    string
		builtin PiiRedactionBuiltinConfig
		field   string
		message string
	}{
		{
			name:    "custom mark payload policy",
			builtin: PiiRedactionBuiltinConfig{CustomMarkPayloadPolicy: "preserve"},
			field:   "builtin.custom_mark_payload_policy",
			message: "requires builtin.preset = 'trajectory_context'",
		},
		{
			name: "metric string attribute allowlist",
			builtin: PiiRedactionBuiltinConfig{
				MetricStringAttributeAllowlist: map[string][]string{"gen_ai.operation.name": {"chat"}},
			},
			field:   "builtin.metric_string_attribute_allowlist",
			message: "requires builtin.preset = 'trajectory_context'",
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			config := NewPiiRedactionConfig()
			config.Builtin = &test.builtin

			report, err := ValidatePiiRedactionConfig(config)
			if err != nil {
				t.Fatalf("ValidatePiiRedactionConfig failed: %v", err)
			}
			for _, diagnostic := range report.Diagnostics {
				if diagnostic.Field != nil && *diagnostic.Field == test.field && strings.Contains(diagnostic.Message, test.message) {
					return
				}
			}
			t.Fatalf("expected %s diagnostic, got %#v", test.field, report.Diagnostics)
		})
	}
}

func TestPiiRedactionListKindIsAutomatic(t *testing.T) {
	kinds, err := ListPluginKinds()
	if err != nil {
		t.Fatalf("ListPluginKinds failed: %v", err)
	}
	for _, kind := range kinds {
		if kind == PiiRedactionPluginKind {
			return
		}
	}
	t.Fatalf("expected %q in registered kinds: %#v", PiiRedactionPluginKind, kinds)
}

func TestPiiDocumentTargetValidation(t *testing.T) {
	config := NewPiiRedactionConfig()
	config.Mode = "targeted"
	config.Targets = []PiiRedactionDocumentTarget{{Document: "llm.response.normalized", Globs: []string{"/reasoning_parts/*/text"}}}
	report, err := ValidatePiiRedactionConfig(config)
	if err != nil || len(report.Diagnostics) != 0 {
		t.Fatalf("targeted config: %#v, %v", report, err)
	}
}
