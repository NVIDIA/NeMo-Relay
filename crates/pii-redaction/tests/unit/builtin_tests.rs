// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[test]
fn builtin_redact_matches_entire_compressed_ipv6_addresses() {
    let backend = CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "redact".into(),
            detector: Some("ipv6".into()),
            ..Default::default()
        },
        None,
    )
    .unwrap();

    for address in [
        "2001:db8::8a2e:370:7334",
        "fe80::1ff:fe23:4567:890a",
        "1:2:3:4:5:6::7",
        "::1:2:3:4:5:6:7",
        "1:2:3:4:5:6:7::",
        "::",
    ] {
        let input = Json::String(format!("peer [{address}]:8443"));
        assert_eq!(
            backend.sanitize_json_with_change(input),
            (Json::String("peer [[REDACTED]]:8443".into()), true),
            "address: {address}"
        );
    }
}

#[test]
fn builtin_ipv6_detector_covers_embedded_ipv4_addresses() {
    let backend = |action: &str| {
        CompiledBuiltinBackend::new(
            BuiltinBackendConfig {
                action: action.into(),
                detector: Some("ipv6".into()),
                ..Default::default()
            },
            None,
        )
        .unwrap()
    };
    let redact = backend("redact");
    let mask = backend("mask");

    for (address, masked) in [
        ("::ffff:192.0.2.10", "::****:***.***.***.10"),
        ("::192.0.2.10", "::***.***.***.10"),
        ("64:ff9b::192.0.2.10", "****:****::***.***.***.10"),
        (
            "64:ff9b:1::ab:192.0.2.10",
            "****:****:****::****:***.***.***.10",
        ),
        (
            "0:0:0:0:0:ffff:192.0.2.10",
            "****:****:****:****:****:****:***.***.***.10",
        ),
    ] {
        let input = Json::String(format!("peer [{address}]:8443"));
        assert_eq!(
            redact.sanitize_json_with_change(input.clone()),
            (Json::String("peer [[REDACTED]]:8443".into()), true),
            "address: {address}"
        );
        assert_eq!(
            mask.sanitize_json_with_change(input),
            (Json::String(format!("peer [{masked}]:8443")), true),
            "address: {address}"
        );
    }

    // A plain IPv4 address belongs to the `ip_address` detector.
    let ipv4 = Json::String("peer:192.0.2.10:8443".into());
    assert_eq!(
        redact.sanitize_json_with_change(ipv4.clone()),
        (ipv4, false)
    );
}

#[test]
fn builtin_ipv6_detector_ignores_double_colons_inside_identifiers() {
    let backend = CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "redact".into(),
            detector: Some("ipv6".into()),
            ..Default::default()
        },
        None,
    )
    .unwrap();

    for code in [
        "use std::collections::HashMap;",
        "std::cout << value << std::endl;",
        "Cache::forget($key);",
        "FAILED tests/test_api.py::test_login",
    ] {
        let input = Json::String(code.into());
        assert_eq!(
            backend.sanitize_json_with_change(input.clone()),
            (input, false),
            "code: {code}"
        );
    }

    for (input, redacted) in [
        ("addr=fe80::1%eth0", "addr=[REDACTED]%eth0"),
        ("route 2001:db8::/32", "route [REDACTED]/32"),
        ("地址fe80::1已连接", "地址[REDACTED]已连接"),
    ] {
        assert_eq!(
            backend.sanitize_json_with_change(Json::String(input.into())),
            (Json::String(redacted.into()), true),
            "input: {input}"
        );
    }
}

#[test]
fn builtin_url_detector_leaves_trailing_punctuation_in_the_text() {
    let backend = |action: &str, replacement: Option<&str>| {
        CompiledBuiltinBackend::new(
            BuiltinBackendConfig {
                action: action.into(),
                detector: Some("url".into()),
                replacement: replacement.map(Into::into),
                ..Default::default()
            },
            None,
        )
        .unwrap()
    };
    let redact = backend("redact", None);
    let mask = backend("mask", None);
    let wrap = backend("regex_replace", Some("<$0>"));

    for (input, redacted, masked, wrapped) in [
        (
            "Read [the guide](https://example.com/guide) first.",
            "Read [the guide]([REDACTED]) first.",
            "Read [the guide](https://example.com/*) first.",
            "Read [the guide](<https://example.com/guide>) first.",
        ),
        (
            "Get https://example.com/file.zip. Then unzip it.",
            "Get [REDACTED]. Then unzip it.",
            "Get https://example.com/*. Then unzip it.",
            "Get <https://example.com/file.zip>. Then unzip it.",
        ),
        (
            "Mirrors: https://a.example.com/x, https://b.example.com/y; done",
            "Mirrors: [REDACTED], [REDACTED]; done",
            "Mirrors: https://a.example.com/*, https://b.example.com/*; done",
            "Mirrors: <https://a.example.com/x>, <https://b.example.com/y>; done",
        ),
        (
            "Did you open 'https://example.com/a?' yet",
            "Did you open '[REDACTED]?' yet",
            "Did you open 'https://example.com/*?' yet",
            "Did you open '<https://example.com/a>?' yet",
        ),
        // A `)` that closes a `(` inside the URL belongs to the URL.
        (
            "See (https://en.wikipedia.org/wiki/Rust_(programming_language)).",
            "See ([REDACTED]).",
            "See (https://en.wikipedia.org/*).",
            "See (<https://en.wikipedia.org/wiki/Rust_(programming_language)>).",
        ),
        // Punctuation inside the URL stays in the match.
        (
            "https://example.com/a.b,c;d!e?f=g'h end",
            "[REDACTED] end",
            "https://example.com/* end",
            "<https://example.com/a.b,c;d!e?f=g'h> end",
        ),
        // A `)` that closes a later `(` stays, whatever came before it.
        (
            "https://x/a)b(c) end",
            "[REDACTED] end",
            "https://x/* end",
            "<https://x/a)b(c)> end",
        ),
        (
            "https://example.com/)(a) end",
            "[REDACTED] end",
            "https://example.com/* end",
            "<https://example.com/)(a)> end",
        ),
        // Punctuation before a trimmed `)` is trimmed too.
        (
            "(see https://example.com/a.) next",
            "(see [REDACTED].) next",
            "(see https://example.com/*.) next",
            "(see <https://example.com/a>.) next",
        ),
        // At least one character after `://` stays in the match.
        (
            "https://x. end",
            "[REDACTED]. end",
            "https://x. end",
            "<https://x>. end",
        ),
    ] {
        let input = Json::String(input.into());
        assert_eq!(
            redact.sanitize_json_with_change(input.clone()).0,
            Json::String(redacted.into()),
            "redact: {input}"
        );
        assert_eq!(
            mask.sanitize_json_with_change(input.clone()).0,
            Json::String(masked.into()),
            "mask: {input}"
        );
        assert_eq!(
            wrap.sanitize_json_with_change(input.clone()).0,
            Json::String(wrapped.into()),
            "regex_replace: {input}"
        );
    }
}

#[test]
fn builtin_url_detector_trims_a_long_run_of_closing_parentheses() {
    let backend = CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "redact".into(),
            detector: Some("url".into()),
            ..Default::default()
        },
        None,
    )
    .unwrap();
    let closing = ")".repeat(40_000);

    // Every `)` is unmatched, so all of them stay in the text.
    assert_eq!(
        backend
            .sanitize_json_with_change(Json::String(format!("https://x/{closing}")))
            .0,
        Json::String(format!("[REDACTED]{closing}"))
    );
}

#[test]
fn change_tracking_distinguishes_a_removed_key_from_an_already_null_slot() {
    for (path, input, expected, changed) in [
        (
            "/0",
            serde_json::json!([null]),
            serde_json::json!([null]),
            false,
        ),
        (
            "/0",
            serde_json::json!(["secret"]),
            serde_json::json!([null]),
            true,
        ),
        (
            "/key",
            serde_json::json!({"key":null}),
            serde_json::json!({}),
            true,
        ),
    ] {
        let backend = CompiledBuiltinBackend::new(
            BuiltinBackendConfig {
                action: "remove".into(),
                target_paths: vec![path.into()],
                ..Default::default()
            },
            None,
        )
        .unwrap();
        assert_eq!(
            backend.sanitize_json_with_change(input),
            (expected, changed)
        );
    }
}

#[test]
fn selector_diagnostics_report_effectiveness_without_values() {
    use nemo_relay_diagnostics::{
        ComponentRegistration, DiagnosticQuery, Diagnostics, DiagnosticsSettings,
        ExtensionRegistration,
    };
    use serde_json::json;

    let diagnostics = Diagnostics::from_settings(
        Diagnostics::default().source().clone(),
        DiagnosticsSettings {
            enabled: true,
            ..Default::default()
        },
    )
    .unwrap();
    let recorder = diagnostics
        .register_component(ComponentRegistration::new("pii_redaction.selector", &[]))
        .unwrap();
    let code = recorder
        .register_extension(ExtensionRegistration {
            namespace: "pii_redaction",
            name: "selector_evaluated",
            description: "Counts of selected nodes, selected string leaves, and changed values",
            allowed_classes: &[],
            outcome: DiagnosticOutcome::Success,
        })
        .unwrap()
        .unwrap();
    let payload = json!({"messages": [{"content": [{"text": "alice@example.com"}]}]});
    for (paths, globs, expected, detail) in [
        (
            vec!["/messages/*/content/*/text"],
            vec![],
            "alice@example.com",
            "matched_paths=0 eligible_string_leaves=0 affected_values=0",
        ),
        (
            vec!["/messages/0/content"],
            vec![],
            "alice@example.com",
            "matched_paths=1 eligible_string_leaves=0 affected_values=0",
        ),
        (
            vec![],
            vec!["/messages/*/content/*/text"],
            "[REDACTED]",
            "matched_paths=1 eligible_string_leaves=1 affected_values=1",
        ),
        (
            vec![],
            vec!["/messages/**/text", "/**/text", "/messages/**/**/text"],
            "[REDACTED]",
            "matched_paths=1 eligible_string_leaves=1 affected_values=1",
        ),
        (
            vec![],
            vec![],
            "[REDACTED]",
            "matched_paths=6 eligible_string_leaves=1 affected_values=1",
        ),
    ] {
        let backend = CompiledBuiltinBackend::new(
            BuiltinBackendConfig {
                action: "redact".into(),
                detector: Some("email".into()),
                target_paths: paths.into_iter().map(str::to_owned).collect(),
                target_path_globs: globs.into_iter().map(str::to_owned).collect(),
                ..BuiltinBackendConfig::default()
            },
            None,
        )
        .unwrap()
        .with_match_diagnostics(recorder.clone(), code);
        let result = backend.sanitize_json_preorder_dfs(payload.clone());
        assert_eq!(result["messages"][0]["content"][0]["text"], expected);
        let snapshot = diagnostics
            .snapshot(&DiagnosticQuery::default())
            .unwrap()
            .to_snapshot()
            .unwrap();
        assert_eq!(
            snapshot
                .events
                .last()
                .unwrap()
                .detail
                .as_ref()
                .unwrap()
                .message,
            detail
        );
        assert!(
            !serde_json::to_string(&snapshot)
                .unwrap()
                .contains("alice@example.com")
        );
    }

    let backend = CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "remove".into(),
            target_paths: vec!["/messages/0/content/0/text".into()],
            ..BuiltinBackendConfig::default()
        },
        None,
    )
    .unwrap()
    .with_match_diagnostics(recorder.clone(), code);
    let result = backend.sanitize_json_preorder_dfs(payload.clone());
    assert!(result["messages"][0]["content"][0].get("text").is_none());
    let snapshot = diagnostics
        .snapshot(&DiagnosticQuery::default())
        .unwrap()
        .to_snapshot()
        .unwrap();
    assert_eq!(
        snapshot
            .events
            .last()
            .unwrap()
            .detail
            .as_ref()
            .unwrap()
            .message,
        "matched_paths=1 eligible_string_leaves=1 affected_values=1"
    );

    let result = backend.sanitize_json_preorder_dfs(
        json!({"messages": [{"content": [{"text": {"nested": "alice@example.com"}}]}]}),
    );
    assert!(result["messages"][0]["content"][0].get("text").is_none());
    let snapshot = diagnostics
        .snapshot(&DiagnosticQuery::default())
        .unwrap()
        .to_snapshot()
        .unwrap();
    assert_eq!(
        snapshot
            .events
            .last()
            .unwrap()
            .detail
            .as_ref()
            .unwrap()
            .message,
        "matched_paths=1 eligible_string_leaves=0 affected_values=1"
    );

    let backend = CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "remove".into(),
            target_paths: vec![
                "/messages/0/content".into(),
                "/messages/0/content/0/text".into(),
            ],
            ..BuiltinBackendConfig::default()
        },
        None,
    )
    .unwrap()
    .with_match_diagnostics(recorder.clone(), code);
    let result = backend.sanitize_json_preorder_dfs(payload);
    assert!(result["messages"][0].get("content").is_none());
    let snapshot = diagnostics
        .snapshot(&DiagnosticQuery::default())
        .unwrap()
        .to_snapshot()
        .unwrap();
    assert_eq!(
        snapshot
            .events
            .last()
            .unwrap()
            .detail
            .as_ref()
            .unwrap()
            .message,
        "matched_paths=2 eligible_string_leaves=1 affected_values=1"
    );

    // A single recursive selector can hide its own descendant matches when a
    // selected container is removed. Counts describe the original document.
    let backend = CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "remove".into(),
            target_path_globs: vec!["/messages/**".into()],
            ..Default::default()
        },
        None,
    )
    .unwrap()
    .with_match_diagnostics(recorder, code);
    for (payload, expected_counts) in [
        (
            json!({"messages": [{"content": [{"text": "alice@example.com"}]}]}),
            "matched_paths=5 eligible_string_leaves=1 affected_values=1",
        ),
        (
            json!({"messages": {}}),
            "matched_paths=1 eligible_string_leaves=0 affected_values=1",
        ),
    ] {
        assert_eq!(backend.sanitize_json_preorder_dfs(payload), json!({}));
        let snapshot = diagnostics
            .snapshot(&DiagnosticQuery::default())
            .unwrap()
            .to_snapshot()
            .unwrap();
        assert_eq!(
            snapshot
                .events
                .last()
                .unwrap()
                .detail
                .as_ref()
                .unwrap()
                .message,
            expected_counts
        );
        assert!(
            !serde_json::to_string(&snapshot)
                .unwrap()
                .contains("alice@example.com")
        );
    }
}

#[test]
fn builtin_compilation_rejects_invalid_selectors_and_incompatible_preset_options() {
    use serde_json::json;

    for (config, expected) in [
        (
            json!({"target_paths": ["not-a-pointer"]}),
            "target_paths[0]",
        ),
        (
            json!({"target_path_globs": ["/invalid~escape"]}),
            "target_path_globs[0]",
        ),
        (json!({"preset": "unknown"}), "unsupported builtin preset"),
        (
            json!({"preset": "trajectory_context", "pattern": "secret"}),
            "cannot be combined",
        ),
        (
            json!({"preset": "trajectory_context", "custom_mark_payload_policy": "unknown"}),
            "unsupported custom-mark payload policy",
        ),
        (
            json!({"metric_string_attribute_allowlist": {"region": ["safe"]}}),
            "requires builtin.preset",
        ),
        (
            json!({"custom_mark_payload_policy": "drop"}),
            "requires builtin.preset",
        ),
        (
            json!({"detector": "unknown"}),
            "unsupported builtin.detector",
        ),
        (json!({"action": "unknown"}), "unsupported builtin.action"),
        (
            json!({"action": "redact"}),
            "builtin.pattern or builtin.detector is required",
        ),
        (
            json!({"action": "regex_replace", "pattern": "["}),
            "invalid builtin matcher regex",
        ),
        (
            json!({"pattern": "secret", "detector": "email"}),
            "cannot both be set",
        ),
    ] {
        let config: BuiltinBackendConfig = serde_json::from_value(config).unwrap();
        let error = CompiledBuiltinBackend::new(config, None)
            .err()
            .expect("invalid configuration must not compile");
        assert!(matches!(error, PluginError::InvalidConfig(_)));
        assert!(
            error.to_string().contains(expected),
            "expected {expected:?} in {error}"
        );
    }
    let error = CompiledBuiltinBackend::new(
        BuiltinBackendConfig::default(),
        Some("unknown-codec".into()),
    )
    .err()
    .unwrap();
    assert!(error.to_string().contains("unsupported codec"));
}

#[test]
fn target_path_matcher_deduplicates_equivalent_selectors() {
    let matcher = TargetPathMatcher::new(
        &["/prompt".to_string(), "/prompt".to_string()],
        &[
            "/prompt".to_string(),
            "/messages/*/content".to_string(),
            "/messages/*/content".to_string(),
        ],
    )
    .unwrap();

    assert_eq!(matcher.selectors.len(), 2);
    assert!(!matcher.may_hide_descendant);
    assert!(matcher.matches(&["prompt".to_string()]));
    assert!(matcher.matches(&[
        "messages".to_string(),
        "0".to_string(),
        "content".to_string(),
    ]));
}

#[test]
fn overlapping_selectors_require_full_document_counts() {
    let overlapping = TargetPathMatcher::new(
        &["/messages/0/content".into()],
        &["/messages/*/content/*/text".into()],
    )
    .unwrap();
    assert!(overlapping.may_hide_descendant);

    let unrelated = TargetPathMatcher::new(
        &["/metadata/owner".into()],
        &["/messages/*/content/*/text".into()],
    )
    .unwrap();
    assert!(!unrelated.may_hide_descendant);
}

#[test]
fn detectors_ignore_embedded_api_key_prefixes_and_redact_hex_aws_secrets() {
    let api_key_backend = CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "redact".to_string(),
            detector: Some("api_key".to_string()),
            target_paths: vec!["/value".to_string()],
            ..BuiltinBackendConfig::default()
        },
        None,
    )
    .unwrap();
    let api_key_result = api_key_backend.sanitize_json_preorder_dfs(serde_json::json!({
        "value": "task-management risk-assessment network-topology sk-abcdef123456 key=nvapi-test_AB-42"
    }));
    assert_eq!(
        api_key_result["value"],
        "task-management risk-assessment network-topology [REDACTED] key=[REDACTED]"
    );

    let aws_backend = CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "redact".to_string(),
            detector: Some("aws_secret_access_key".to_string()),
            target_paths: vec!["/value".to_string()],
            ..BuiltinBackendConfig::default()
        },
        None,
    )
    .unwrap();
    let aws_result = aws_backend.sanitize_json_preorder_dfs(serde_json::json!({
            "value": "sha 0123456789abcdef0123456789abcdef01234567 key wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
        }));
    assert_eq!(aws_result["value"], "sha [REDACTED] key [REDACTED]");
}

#[test]
fn base64_credential_detectors_redact_keys_with_symbol_edges() {
    let redact = |detector: &str, value: String| {
        CompiledBuiltinBackend::new(
            BuiltinBackendConfig {
                action: "redact".to_string(),
                detector: Some(detector.to_string()),
                target_paths: vec!["/value".to_string()],
                ..BuiltinBackendConfig::default()
            },
            None,
        )
        .unwrap()
        .sanitize_json_preorder_dfs(serde_json::json!({ "value": value }))["value"]
            .clone()
    };

    let aws = "JalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKE";
    for (input, expected) in [
        (format!("key +{aws}Y end"), "key [REDACTED] end"),
        (format!("key w{aws}/ end"), "key [REDACTED] end"),
        (format!("secret=/{aws}+"), "secret=[REDACTED]"),
    ] {
        assert_eq!(redact("aws_secret_access_key", input), expected);
    }

    let azure = "B".repeat(85);
    for edge in ["a", "+", "/"] {
        assert_eq!(
            redact(
                "azure_storage_account_key",
                format!("AccountKey={edge}{azure}==;")
            ),
            "AccountKey=[REDACTED];"
        );
    }
}

#[test]
fn credential_detectors_redact_complete_tokens_with_symbol_suffixes() {
    for (detector, credentials) in [
        (
            "gcp_api_key",
            ['-', '_', 'A']
                .map(|suffix| format!("AIza{}{suffix}", "A".repeat(34)))
                .to_vec(),
        ),
        (
            "bearer_token",
            ["/", "+", "-", ".", "~", "_", "=", "=="]
                .map(|suffix| format!("Bearer abcdefghijkl{suffix}"))
                .into_iter()
                .chain(["Bearer abcdefghijk/".to_string()])
                .collect(),
        ),
        (
            "jwt",
            ['-', '_', 'A']
                .map(|suffix| format!("eyJhbGciOiJIUzM4NCJ9.eyJzdWIiOiIxIn0.abcdefghijk{suffix}"))
                .to_vec(),
        ),
    ] {
        let backend = CompiledBuiltinBackend::new(
            BuiltinBackendConfig {
                action: "redact".into(),
                detector: Some(detector.into()),
                target_paths: vec!["/value".into()],
                ..BuiltinBackendConfig::default()
            },
            None,
        )
        .unwrap();

        for credential in credentials {
            for (prefix, suffix) in [("", ""), ("key=", ";"), ("\"", "\""), (" ", " ")] {
                let result = backend.sanitize_json_preorder_dfs(serde_json::json!({
                    "value": format!("{prefix}{credential}{suffix}")
                }));
                assert_eq!(
                    result["value"],
                    format!("{prefix}[REDACTED]{suffix}"),
                    "detector: {detector}, credential: {credential}"
                );
            }
        }
    }
}

#[test]
fn phone_detector_preserves_timestamps_and_redacts_adjacent_numbers() {
    let backend = CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "redact".into(),
            detector: Some("phone".into()),
            ..Default::default()
        },
        None,
    )
    .unwrap();

    for (input, expected) in [
        ("2026-12-10", "[REDACTED]"),
        (" 2024-02-29 ", " [REDACTED] "),
        ("Phone: 2024-02-29", "Phone: [REDACTED]"),
        ("2026-12-10T11:17z", "2026-12-10T11:17z"),
        ("2026-12-10T11:17:60,250Z", "2026-12-10T11:17:60,250Z"),
        ("2026-12-10T11:17:00Z", "2026-12-10T11:17:00Z"),
        ("2026-12-10 11:17:00", "2026-12-10 11:17:00"),
        (
            "2026-12-10T11:17:00.250-04:00",
            "2026-12-10T11:17:00.250-04:00",
        ),
        ("2026-12-10T11:17:00.25-0400", "2026-12-10T11:17:00.25-0400"),
        (
            "2026-12-10T11:17:00.250-0400",
            "2026-12-10T11:17:00.[REDACTED]",
        ),
        (
            "2026-12-10T11:17:00.250;4155550134",
            "2026-12-10T11:17:00.250;[REDACTED]",
        ),
        (
            "2026-12-10T11:17:00,250Z;4155550134",
            "2026-12-10T11:17:00,250Z;[REDACTED]",
        ),
        (
            "2026-12-10T11:17:00.123456789Z",
            "2026-12-10T11:17:00.[REDACTED]Z",
        ),
        ("2026-12-10, 415-555-0134", "[REDACTED], [REDACTED]"),
        ("2026-12-10T11:17:00 5550134", "[REDACTED]T11:17:[REDACTED]"),
        ("2026-12-10 12 2026-12-11", "[REDACTED]"),
        (
            "é +1 (415) 555-0134 2026-12-10T11:17:00+05:30 +44 20 7946 0958",
            "é [REDACTED] 2026-12-10T11:17:00+05:30 [REDACTED]",
        ),
        (
            "2026-12-10T11:17:00 2026-12-11T11:17:00 4155550134",
            "2026-12-10T11:17:00 2026-12-11T11:17:00 [REDACTED]",
        ),
        ("+2026-12-10", "[REDACTED]"),
        ("2026-12-10-1234", "[REDACTED]"),
        ("2026-13-10", "[REDACTED]"),
        ("2026-02-29", "[REDACTED]"),
        ("2026-12-10T25:17:00Z", "[REDACTED]T25:17:00Z"),
        ("2026-12-10T11:17:00+25:00", "[REDACTED]T11:17:00+25:00"),
    ] {
        assert_eq!(
            backend.sanitize_json_preorder_dfs(Json::from(input)),
            Json::from(expected),
            "{input}",
        );
    }
}

#[test]
fn phone_detector_applies_timestamp_exclusions_to_each_match_action() {
    let date = "2026-12-10T11:17:00Z";
    let phone = "415-555-0134";
    let input = format!("{date} {phone}");
    for (action, expected) in [
        ("mask", "***-***-0134".into()),
        ("hash", hex_sha256(phone)),
        ("regex_replace", format!("[PHONE:{phone}]")),
    ] {
        let backend = CompiledBuiltinBackend::new(
            BuiltinBackendConfig {
                action: action.into(),
                detector: Some("phone".into()),
                replacement: (action == "regex_replace").then(|| "[PHONE:$0]".into()),
                ..Default::default()
            },
            None,
        )
        .unwrap();
        assert_eq!(
            backend.sanitize_json_preorder_dfs(Json::from(input.clone())),
            Json::from(format!("{date} {expected}")),
            "{action}",
        );
    }
}

#[test]
fn phone_detector_sanitizes_ambiguous_phone_runs_with_each_match_action() {
    let mut cases = Vec::new();
    for date in ["2024-02-29", "2026-12-10"] {
        for run in [
            format!("+44 {date} 12"),
            format!("+44 ({date}) 12"),
            format!("+44\t{date}\t12"),
            format!("+44\u{00a0}{date}\u{00a0}12"),
            format!("+44({date})12"),
        ] {
            cases.push(("", run));
        }
    }
    cases.extend([
        ("2026-12-10T11:17:00", "+1212 5550134".into()),
        ("2026-12-10T11:17:00", "+1212 555-0134".into()),
        ("2026-12-10T11:17:00-", "0415 5550134".into()),
        ("2026-12-10T11:17:00.", "4155550134".into()),
        ("2026-12-10T11:17:00,", "4155550134".into()),
        ("2026-12-10T11:17:00.", "415-555-0134".into()),
        ("2026-12-10T11:17:00,", "415 555 0134".into()),
        ("", "2026-12-10 12".into()),
        ("", "12 2026-12-10".into()),
    ]);

    for (action, unmasked, replacement) in [
        ("redact", None, None),
        ("mask", None, None),
        ("mask", Some(0), None),
        ("hash", None, None),
        ("regex_replace", None, Some("[PHONE]")),
    ] {
        let backend = CompiledBuiltinBackend::new(
            BuiltinBackendConfig {
                action: action.into(),
                detector: Some("phone".into()),
                replacement: replacement.map(str::to_owned),
                unmasked_prefix: unmasked,
                unmasked_suffix: unmasked,
                ..Default::default()
            },
            None,
        )
        .unwrap();

        for (prefix, phone) in &cases {
            let replacement = match (action, unmasked) {
                ("redact", _) => "[REDACTED]".to_owned(),
                ("mask", Some(0)) => "*".repeat(phone.chars().count()),
                ("mask", _) => BuiltinDetector::Phone.default_mask(phone, "*"),
                ("hash", _) => hex_sha256(phone),
                ("regex_replace", _) => "[PHONE]".to_owned(),
                _ => unreachable!(),
            };
            let input = format!("{prefix}{phone}");
            assert_eq!(
                backend.sanitize_json_preorder_dfs(Json::from(input.clone())),
                Json::from(format!("{prefix}{replacement}")),
                "{action}: {input}",
            );
        }
    }
}

#[test]
fn credit_card_default_mask_preserves_only_the_last_four_unicode_digits() {
    let backend = CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "mask".into(),
            detector: Some("credit_card".into()),
            ..Default::default()
        },
        None,
    )
    .unwrap();

    for (input, expected) in [
        ("٤١١١١١١١١١١١١١١١", "************١١١١"),
        ("4111-１１１１ ١١١١-1１١1", "****-**** ****-1１١1"),
    ] {
        assert_eq!(
            backend.sanitize_json_with_change(Json::from(input)),
            (Json::from(expected), true)
        );
    }
}

#[test]
fn api_key_detector_supports_full_masking_and_replacement() {
    for (action, unmasked, expected) in [
        ("mask", None, "sk-***********5678"),
        ("mask", Some(0), "******************"),
        ("redact", None, "[REDACTED]"),
    ] {
        let backend = CompiledBuiltinBackend::new(
            BuiltinBackendConfig {
                action: action.into(),
                detector: Some("api_key".into()),
                unmasked_prefix: unmasked,
                unmasked_suffix: unmasked,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        assert_eq!(
            backend.sanitize_json_preorder_dfs(Json::from("Key: sk-example12345678")),
            Json::from(format!("Key: {expected}")),
        );
    }
}

#[test]
fn regex_replace_expands_numbered_and_named_captures() {
    let numbered_backend = CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "regex_replace".to_string(),
            pattern: Some("(token)-(\\d+)".to_string()),
            replacement: Some("$1-[REDACTED]".to_string()),
            target_paths: vec!["/value".to_string()],
            ..BuiltinBackendConfig::default()
        },
        None,
    )
    .unwrap();
    assert_eq!(
        numbered_backend.sanitize_json_preorder_dfs(serde_json::json!({
            "value": "token-123"
        }))["value"],
        "token-[REDACTED]"
    );

    let named_backend = CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "regex_replace".to_string(),
            pattern: Some("(?<kind>token)-(?<value>\\d+)".to_string()),
            replacement: Some("${kind}-[REDACTED]".to_string()),
            target_paths: vec!["/value".to_string()],
            ..BuiltinBackendConfig::default()
        },
        None,
    )
    .unwrap();
    assert_eq!(
        named_backend.sanitize_json_preorder_dfs(serde_json::json!({
            "value": "token-123"
        }))["value"],
        "token-[REDACTED]"
    );
}

#[test]
fn recursive_globs_select_zero_or_more_whole_segments() {
    use serde_json::json;

    let payload = json!({
        "text": "root",
        "messages": {
            "text": "direct",
            "A": {"content": [{"text": "nested"}, {"deep": {"text": "deeper"}}]},
            "B": {"text": "sibling"}
        },
        "other": {"text": "outside"}
    });
    let matcher = TargetPathMatcher::new(&[], &["/messages/**/text".into()]).unwrap();
    let backend = CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "regex_replace".into(),
            pattern: Some(".+".into()),
            replacement: Some("[REDACTED]".into()),
            target_path_globs: vec!["/messages/**/text".into()],
            ..Default::default()
        },
        None,
    )
    .unwrap();
    let sanitized = backend.sanitize_json_preorder_dfs(payload.clone());
    assert_eq!(sanitized["text"], "root");
    assert_eq!(sanitized["other"]["text"], "outside");
    for pointer in [
        "/messages/text",
        "/messages/A/content/0/text",
        "/messages/A/content/1/deep/text",
        "/messages/B/text",
    ] {
        assert_eq!(
            sanitized.pointer(pointer).unwrap(),
            "[REDACTED]",
            "{pointer}"
        );
    }
    assert!(matcher.may_match_descendant(&[]));
    assert!(matcher.may_match_descendant(&["messages".into(), "text".into()]));
    assert!(!matcher.may_match_descendant(&["other".into()]));

    for (glob, path, expected) in [
        ("/**", "", true),
        ("/**", "/a/b", true),
        ("/messages/**", "/messages", true),
        ("/messages/*/**", "/messages", false),
        ("/messages/*/**", "/messages/A", true),
        ("/**/text", "/text", true),
        ("/**/text", "/context", false),
        ("/a/**/b/**/text", "/a/b/text", true),
        ("/a/**/b/**/text", "/a/x/b/y/z/text", true),
        ("/a/**/**/text", "/a/text", true),
        ("/a/**/text", "/ab/text", false),
        ("/messages/*/text", "/messages/A/deep/text", false),
        ("/**/a~1b/~0key", "/nested/a~1b/~0key", true),
        ("/a/**/", "/a/", true),
        ("/a/**/", "/a", false),
        ("/content**", "/content**", true),
        ("/content**", "/content", false),
        ("/***", "/***", true),
    ] {
        let matcher = TargetPathMatcher::new(&[], &[glob.into()]).unwrap();
        assert_eq!(
            matcher.matches(&json_pointer_segments(path).unwrap()),
            expected,
            "{glob} vs {path}"
        );
    }
    // Exact selectors retain literal `*` and `**` object keys.
    let literal = TargetPathMatcher::new(&["/*/**".into()], &[]).unwrap();
    assert!(literal.matches(&["*".into(), "**".into()]));
    assert!(!literal.matches(&["a".into(), "b".into()]));

    let backend = CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "redact".into(),
            pattern: Some("direct|nested|deeper|sibling".into()),
            target_path_globs: vec!["/messages/**/text".into()],
            ..Default::default()
        },
        None,
    )
    .unwrap();
    assert_eq!(
        backend.sanitize_json_preorder_dfs(payload),
        json!({
            "text": "root",
            "messages": {
                "text": "[REDACTED]",
                "A": {"content": [{"text": "[REDACTED]"}, {"deep": {"text": "[REDACTED]"}}]},
                "B": {"text": "[REDACTED]"}
            },
            "other": {"text": "outside"}
        })
    );
}

#[test]
fn recursive_globs_agree_with_exhaustive_reference_matching() {
    // An independent reference explores every possible `**` length. Restrict
    // its inputs to small patterns; the production matcher must not do this.
    fn reference(pattern: &[&str], path: &[String], descendant: bool) -> bool {
        if path.is_empty() {
            return if descendant {
                !pattern.is_empty()
            } else {
                pattern.iter().all(|segment| *segment == "**")
            };
        }
        match pattern.split_first() {
            None => false,
            Some((&"**", rest)) => {
                reference(rest, path, descendant) || reference(pattern, &path[1..], descendant)
            }
            Some((segment, rest)) => {
                (*segment == "*" || *segment == path[0]) && reference(rest, &path[1..], descendant)
            }
        }
    }
    fn sequences(alphabet: &[&str], max: usize) -> Vec<Vec<String>> {
        let mut sequences = vec![vec![]];
        let mut level = vec![vec![]];
        for _ in 0..max {
            level = level
                .iter()
                .flat_map(|prefix| {
                    alphabet.iter().map(|value| {
                        let mut next = prefix.clone();
                        next.push((*value).into());
                        next
                    })
                })
                .collect();
            sequences.extend(level.clone());
        }
        sequences
    }
    let paths = sequences(&["a", "b", ""], 4);
    for pattern in sequences(&["a", "b", "*", "**"], 4) {
        let refs: Vec<_> = pattern.iter().map(String::as_str).collect();
        let pointer = if pattern.is_empty() {
            String::new()
        } else {
            format!("/{}", pattern.join("/"))
        };
        let matcher = TargetPathMatcher::new(&[], &[pointer]).unwrap();
        for path in &paths {
            assert_eq!(
                matcher.matches(path),
                reference(&refs, path, false),
                "pattern={pattern:?} path={path:?}"
            );
            assert_eq!(
                matcher.may_match_descendant(path),
                reference(&refs, path, true),
                "prefix pattern={pattern:?} path={path:?}"
            );
        }
    }
    // Many recursive segments followed by a failing suffix must finish without
    // exploring the combinatorial number of possible segment assignments.
    let pointer = format!("/{}/missing", ["**/a"; 64].join("/"));
    let matcher = TargetPathMatcher::new(&[], &[pointer]).unwrap();
    assert!(!matcher.matches(&vec!["a".into(); 256]));

    // A nearly matching literal suffix after `**` exercises repeated retries,
    // rather than only the many-globstar case above.
    let pointer = format!("/**/{}/missing", ["a"; 64].join("/"));
    let matcher = TargetPathMatcher::new(&[], &[pointer]).unwrap();
    assert!(!matcher.matches(&vec!["a".into(); 512]));
}

#[test]
fn recursive_globs_preserve_containers_only_when_excluded_from_selection() {
    use serde_json::json;
    for (glob, expected) in [
        ("/messages/**", json!({"keep": 1})),
        ("/messages/*/**", json!({"messages": {}, "keep": 1})),
        ("/**", Json::Null),
    ] {
        let backend = CompiledBuiltinBackend::new(
            BuiltinBackendConfig {
                action: "remove".into(),
                target_path_globs: vec![glob.into()],
                ..Default::default()
            },
            None,
        )
        .unwrap();
        assert_eq!(
            backend.sanitize_json_preorder_dfs(
                json!({"messages": {"A": {"text": "secret"}}, "keep": 1})
            ),
            expected
        );
    }
}

#[test]
fn anthropic_wrapped_content_uses_logical_and_stored_selectors_once() {
    let rule = CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "hash".into(),
            target_paths: vec![
                "/messages/0/content".into(),
                "/messages/1/value/content/0/text".into(),
            ],
            target_path_globs: vec!["/messages/*/content/*/text".into()],
            ..Default::default()
        },
        None,
    )
    .unwrap();
    let codec = build_request_codec(ProviderSurface::AnthropicMessages);
    let request = LlmRequest {
        headers: Default::default(),
        content: serde_json::json!({
            "model": "test", "max_tokens": 20,
            "messages": [
                {"role":"user","name":"secret","content":"secret"},
                {"role":"assistant","meta":{"text":"secret"},"content":[{"type":"text","text":"secret"}]},
                {"role":"user","content":[{"type":"text","text":"secret"}]}
            ]
        }),
    };
    let mut expected = request.content.clone();
    let edited = rule
        .sanitize_request_with_codec(codec.as_ref(), request, RequestSelection::Builtin)
        .unwrap();
    for path in [
        "/messages/0/content",
        "/messages/1/content/0/text",
        "/messages/2/content/0/text",
    ] {
        *expected.pointer_mut(path).unwrap() = Json::String(hex_sha256("secret"));
    }
    assert_eq!(edited.content, expected);
}

#[test]
fn luhn_card_spans_finds_card_numbers_and_rejects_other_digits() {
    for (input, expected) in [
        ("4111111111111111", 0..16),
        ("4111 1111 1111 1111", 0..19),
        ("3782-822463-10005", 0..17),
        ("6011000990139424", 0..16),
        ("4111 1111 1111 1111 12", 0..19),
        ("12 4111 1111 1111 1111", 3..22),
    ] {
        let spans = luhn_card_spans(input);
        assert_eq!(spans.len(), 1, "input: {input}");
        assert_eq!(spans[0], expected, "input: {input}");
    }
    for other in ["4111111111111112", "1765843200000", "1450129387612340225"] {
        assert!(luhn_card_spans(other).is_empty(), "value: {other}");
    }
}

#[test]
fn builtin_mask_with_credit_card_detector_keeps_the_text_around_the_match() {
    let backend = CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "mask".into(),
            detector: Some("credit_card".into()),
            ..Default::default()
        },
        None,
    )
    .unwrap();

    let card = ["4111", "1111", "1111", "1111"].join("-");
    let input = Json::String(format!("paid with {card}- refund at 1765843200000"));
    assert_eq!(
        backend.sanitize_json_with_change(input),
        (
            Json::String("paid with ****-****-****-1111- refund at 1765843200000".into()),
            true
        )
    );

    let card = ["4111", "1111", "1111", "1111"].join(" ");
    let input = Json::String(format!("card {card} 12/28"));
    assert_eq!(
        backend.sanitize_json_with_change(input),
        (Json::String("card **** **** **** 1111 12/28".into()), true)
    );
}

#[test]
fn builtin_credit_card_explicit_mask_counts_only_the_card_span() {
    let backend = CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "mask".into(),
            detector: Some("credit_card".into()),
            unmasked_prefix: Some(9),
            unmasked_suffix: Some(4),
            ..Default::default()
        },
        None,
    )
    .unwrap();

    for text in ["4222222222222", "4222222222222 12/28"] {
        let input = Json::String(text.into());
        assert_eq!(
            backend.sanitize_json_with_change(input.clone()),
            (input, false)
        );
    }
}

#[test]
fn builtin_redact_with_credit_card_detector_finds_a_card_after_a_rejected_candidate() {
    let backend = CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "redact".into(),
            detector: Some("credit_card".into()),
            ..Default::default()
        },
        None,
    )
    .unwrap();

    // The first candidate, `1234 4111 1111 1111`, fails the checksum. The card starts at
    // its second digit group and ends past it.
    let card = ["4111", "1111", "1111", "1111"].join(" ");
    let input = Json::String(format!("ref 1234 {card} done"));
    assert_eq!(
        backend.sanitize_json_with_change(input),
        (Json::String("ref 1234 [REDACTED] done".into()), true)
    );
}

#[test]
fn builtin_credit_card_detector_finds_a_card_right_after_a_narrowed_one() {
    // `4222222222222` is a valid 13-digit number. The first candidate takes it plus the next
    // group, so the search must resume where the narrowed card ends.
    let input = "4222222222222 4111 1111 1111 1111";
    for (action, replacement, expected) in [
        ("redact", None, "[REDACTED] [REDACTED]".to_string()),
        (
            "regex_replace",
            Some("<card:${0}>"),
            "<card:4222222222222> <card:4111 1111 1111 1111>".to_string(),
        ),
    ] {
        let backend = CompiledBuiltinBackend::new(
            BuiltinBackendConfig {
                action: action.into(),
                detector: Some("credit_card".into()),
                replacement: replacement.map(Into::into),
                ..Default::default()
            },
            None,
        )
        .unwrap();
        assert_eq!(
            backend.sanitize_json_with_change(Json::String(input.into())),
            (Json::String(expected), true),
            "{action}"
        );
    }
}

#[test]
fn builtin_credit_card_merges_overlapping_valid_numbers() {
    // The first two groups and the last four both pass Luhn. Masking the first
    // match alone would leave its last four digits and the entire second card visible.
    let input = "ref 0000000000008 4111 1111 1111 1111.";
    for (action, replacement, expected) in [
        ("redact", None, "ref [REDACTED]."),
        ("mask", None, "ref ************* **** **** **** 1111."),
        (
            "regex_replace",
            Some("<$0>"),
            "ref <0000000000008 4111 1111 1111 1111>.",
        ),
    ] {
        let backend = CompiledBuiltinBackend::new(
            BuiltinBackendConfig {
                action: action.into(),
                detector: Some("credit_card".into()),
                replacement: replacement.map(Into::into),
                ..Default::default()
            },
            None,
        )
        .unwrap();
        assert_eq!(
            backend.sanitize_json_with_change(Json::String(input.into())),
            (Json::String(expected.into()), true),
            "{action}"
        );
    }
}

#[test]
fn builtin_credit_card_never_skips_a_card_after_a_four_digit_group() {
    let backend = CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "redact".into(),
            detector: Some("credit_card".into()),
            ..Default::default()
        },
        None,
    )
    .unwrap();

    for prefix in 0..10_000 {
        let input = format!("€ {prefix:04}-4111 1111-1111 1111!");
        let (output, changed) = backend.sanitize_json_with_change(Json::String(input.clone()));
        // The prefix may be part of another valid number, but the card must always disappear.
        assert!(changed);
        assert!(
            output == Json::String("€ [REDACTED]!".into())
                || output == Json::String(format!("€ {prefix:04}-[REDACTED]!")),
            "{input} became {output}"
        );
    }
}

#[test]
fn builtin_regex_replace_with_zero_width_custom_patterns_matches_the_regex_crate() {
    for (pattern, input) in [("^", "abc"), ("$", "abc"), ("a*", "baab"), ("\\b", "ab cd")] {
        let backend = CompiledBuiltinBackend::new(
            BuiltinBackendConfig {
                action: "regex_replace".into(),
                pattern: Some(pattern.into()),
                replacement: Some("X".into()),
                ..Default::default()
            },
            None,
        )
        .unwrap();
        let expected = Regex::new(pattern)
            .unwrap()
            .replace_all(input, "X")
            .into_owned();
        assert_eq!(
            backend
                .sanitize_json_with_change(Json::String(input.into()))
                .0,
            Json::String(expected),
            "{pattern}"
        );
    }
}

#[test]
fn builtin_redact_with_credit_card_detector_replaces_non_ascii_digits() {
    let backend = CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "redact".into(),
            detector: Some("credit_card".into()),
            ..Default::default()
        },
        None,
    )
    .unwrap();

    // `4111111111111111` in Arabic-Indic digits. The checksum reads ASCII digits only, so
    // these matches keep the pattern-only behavior.
    let card: String = "4111111111111111"
        .chars()
        .map(|ch| char::from_u32(0x0660 + ch.to_digit(10).unwrap()).unwrap())
        .collect();
    let input = Json::String(format!("card {card} done"));
    assert_eq!(
        backend.sanitize_json_with_change(input),
        (Json::String("card [REDACTED] done".into()), true)
    );
}

#[test]
fn builtin_regex_replace_with_credit_card_detector_expands_only_the_card_number() {
    let backend = CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "regex_replace".into(),
            detector: Some("credit_card".into()),
            replacement: Some("<card:${0}>".into()),
            ..Default::default()
        },
        None,
    )
    .unwrap();

    let card = ["4111", "1111", "1111", "1111"].join(" ");
    let input = Json::String(format!("12 {card} at 1765843200000"));
    assert_eq!(
        backend.sanitize_json_with_change(input),
        (
            Json::String(format!("12 <card:{card}> at 1765843200000")),
            true
        )
    );

    let input = Json::String(format!("ref 1234 {card} done"));
    assert_eq!(
        backend.sanitize_json_with_change(input),
        (Json::String(format!("ref 1234 <card:{card}> done")), true)
    );
}
