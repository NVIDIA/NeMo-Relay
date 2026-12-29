// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package nemo_relay

import "encoding/json"

// PiiRedactionPluginKind is the top-level plugin kind used by the built-in PII redaction component.
const PiiRedactionPluginKind = "pii_redaction"

// PiiRedactionBuiltinConfig configures deterministic built-in redaction.
type PiiRedactionBuiltinConfig struct {
	Preset                         string              `json:"preset,omitempty"`
	Action                         string              `json:"action,omitempty"`
	TargetPaths                    []string            `json:"target_paths,omitempty"`
	TargetPathGlobs                []string            `json:"target_path_globs,omitempty"`
	Pattern                        string              `json:"pattern,omitempty"`
	Detector                       string              `json:"detector,omitempty"`
	Replacement                    string              `json:"replacement,omitempty"`
	MaskChar                       string              `json:"mask_char,omitempty"`
	UnmaskedPrefix                 *int32              `json:"unmasked_prefix,omitempty"`
	UnmaskedSuffix                 *int32              `json:"unmasked_suffix,omitempty"`
	CustomMarkPayloadPolicy        string              `json:"custom_mark_payload_policy,omitempty"`
	MetricStringAttributeAllowlist map[string][]string `json:"metric_string_attribute_allowlist,omitempty"`
}

// MarshalJSON omits the legacy default action for the trajectory-context preset.
func (config PiiRedactionBuiltinConfig) MarshalJSON() ([]byte, error) {
	type builtinConfig PiiRedactionBuiltinConfig
	if config.Preset == "trajectory_context" && config.Action == "remove" {
		config.Action = ""
	}
	return json.Marshal(builtinConfig(config))
}

// PiiRedactionLocalModelConfig configures the future local-model redaction backend.
type PiiRedactionLocalModelConfig struct {
	Backend         string `json:"backend,omitempty"`
	ModelID         string `json:"model_id,omitempty"`
	DetectorProfile string `json:"detector_profile,omitempty"`
	AllowNetwork    *bool  `json:"allow_network,omitempty"`
	MaxLatencyMS    *int32 `json:"max_latency_ms,omitempty"`
}

// PiiRedactionDocumentTarget selects values in one managed LLM telemetry document.
type PiiRedactionDocumentTarget struct {
	Document string   `json:"document"`
	Paths    []string `json:"paths,omitempty"`
	Globs    []string `json:"globs,omitempty"`
}

// PiiRedactionProfile is one ordered redaction policy in PiiRedactionConfig.Profiles.
type PiiRedactionProfile struct {
	// Enabled defaults to true when nil.
	Enabled *bool  `json:"enabled,omitempty"`
	Mode    string `json:"mode,omitempty"`
	// Priority defaults to 100 when nil. Lower values run earlier.
	Priority *int32                        `json:"priority,omitempty"`
	Targets  []PiiRedactionDocumentTarget  `json:"targets,omitempty"`
	Builtin  *PiiRedactionBuiltinConfig    `json:"builtin,omitempty"`
	Local    *PiiRedactionLocalModelConfig `json:"local,omitempty"`
}

// PiiRedactionConfig is the canonical Go shape for the PII redaction plugin config document.
type PiiRedactionConfig struct {
	Targets    []PiiRedactionDocumentTarget  `json:"targets,omitempty"`
	Version    uint32                        `json:"version,omitempty"`
	Mode       string                        `json:"mode,omitempty"`
	Input      bool                          `json:"input"`
	Output     bool                          `json:"output"`
	Mark       bool                          `json:"mark"`
	ToolInput  bool                          `json:"tool_input"`
	ToolOutput bool                          `json:"tool_output"`
	Priority   int32                         `json:"priority,omitempty"`
	Codec      string                        `json:"codec,omitempty"`
	Builtin    *PiiRedactionBuiltinConfig    `json:"builtin,omitempty"`
	Local      *PiiRedactionLocalModelConfig `json:"local,omitempty"`
	Policy     *ConfigPolicy                 `json:"policy,omitempty"`
	// Profiles holds ordered redaction policies. Leave Targets, Builtin, and Local unset
	// when using it; NewPiiRedactionConfig sets Builtin. A nil Profiles is omitted, while
	// a non-nil empty slice is sent as an empty list, which Relay reports.
	Profiles []PiiRedactionProfile `json:"profiles,omitempty"`
}

// MarshalJSON leaves out the single-policy fields that Relay rejects next to profiles.
//
// With non-nil Profiles, even an empty slice, the surface flags are never sent, and
// Mode and Priority are sent only when they differ from their defaults.
func (config PiiRedactionConfig) MarshalJSON() ([]byte, error) {
	type piiRedactionConfig PiiRedactionConfig
	if config.Profiles == nil {
		return json.Marshal(piiRedactionConfig(config))
	}
	if config.Mode == "builtin" {
		config.Mode = ""
	}
	if config.Priority == 100 {
		config.Priority = 0
	}
	// The outer fields hide the embedded surface flags, and nil pointers are omitted.
	// Profiles is sent even when empty.
	return json.Marshal(struct {
		piiRedactionConfig
		Profiles   []PiiRedactionProfile `json:"profiles"`
		Input      *bool                 `json:"input,omitempty"`
		Output     *bool                 `json:"output,omitempty"`
		Mark       *bool                 `json:"mark,omitempty"`
		ToolInput  *bool                 `json:"tool_input,omitempty"`
		ToolOutput *bool                 `json:"tool_output,omitempty"`
	}{piiRedactionConfig: piiRedactionConfig(config), Profiles: config.Profiles})
}

// PiiRedactionComponentSpec wraps one PII redaction config as a top-level plugin component.
type PiiRedactionComponentSpec struct {
	Enabled bool               `json:"enabled,omitempty"`
	Config  PiiRedactionConfig `json:"config"`
}

// NewPiiRedactionConfig returns a default PII redaction config with version 1.
func NewPiiRedactionConfig() PiiRedactionConfig {
	builtin := NewPiiRedactionBuiltinConfig()
	return PiiRedactionConfig{
		Version:    1,
		Mode:       "builtin",
		Input:      true,
		Output:     true,
		Mark:       true,
		ToolInput:  true,
		ToolOutput: true,
		Priority:   100,
		Builtin:    &builtin,
	}
}

// NewPiiRedactionBuiltinConfig returns default built-in redaction settings.
func NewPiiRedactionBuiltinConfig() PiiRedactionBuiltinConfig {
	return PiiRedactionBuiltinConfig{
		Action:          "remove",
		TargetPaths:     []string{},
		TargetPathGlobs: []string{},
	}
}

// NewPiiRedactionLocalModelConfig returns default local-model redaction settings.
func NewPiiRedactionLocalModelConfig() PiiRedactionLocalModelConfig {
	return PiiRedactionLocalModelConfig{}
}

// NewPiiRedactionComponentSpec wraps PII redaction config as an enabled component.
func NewPiiRedactionComponentSpec(config PiiRedactionConfig) PiiRedactionComponentSpec {
	return PiiRedactionComponentSpec{
		Enabled: true,
		Config:  config,
	}
}

// PluginComponent converts the PII redaction wrapper into the shared plugin shape.
func (spec PiiRedactionComponentSpec) PluginComponent() PluginComponentSpec {
	return PluginComponentSpec{
		Kind:    PiiRedactionPluginKind,
		Enabled: spec.Enabled,
		Config:  mustConfigMap(spec.Config),
	}
}

// PiiRedactionComponent converts PII redaction config directly into a shared plugin component.
func PiiRedactionComponent(config PiiRedactionConfig) PluginComponentSpec {
	return NewPiiRedactionComponentSpec(config).PluginComponent()
}

// ValidatePiiRedactionConfig validates a PII redaction config without activating it.
func ValidatePiiRedactionConfig(config PiiRedactionConfig) (ConfigReport, error) {
	report, err := ValidateExact(PluginConfig{
		Version:    1,
		Components: []PluginComponentSpec{PiiRedactionComponent(config)},
	})
	return report.Config, err
}
