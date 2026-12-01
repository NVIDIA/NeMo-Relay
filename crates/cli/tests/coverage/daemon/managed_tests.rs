// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::ffi::OsStr;

use base64::Engine;
use tempfile::tempdir;

use super::*;
use crate::test_support::EnvScope;

fn credential() -> String {
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x42_u8; 32])
}

fn spec(agents: impl IntoIterator<Item = ManagedAgent>) -> ManagedBundleSpec {
    ManagedBundleSpec::new(
        "https://relay.example.com:443",
        "/opt/nvidia/bin/nemo-relay-dispatch",
        ManagedPlatform::Linux,
        agents,
    )
    .unwrap()
}

fn managed_environment(token: &str) -> EnvScope {
    let header = format!("x-enterprise-context: fixed\n{ROUTE_TOKEN_HEADER}: {token}");
    EnvScope::set(&[
        (ROUTE_TOKEN_ENV, Some(OsStr::new(token))),
        (CLAUDE_CUSTOM_HEADERS_ENV, Some(OsStr::new(&header))),
    ])
}

fn make_test_artifact_writable(path: &std::path::Path) {
    let mut permissions = std::fs::metadata(path).unwrap().permissions();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        permissions.set_mode(0o600);
    }
    #[cfg(not(unix))]
    permissions.set_readonly(false);
    std::fs::set_permissions(path, permissions).unwrap();
}

#[test]
fn v1_render_is_deterministic_and_contains_only_deployment_constants() {
    let spec = spec([
        ManagedAgent::Codex,
        ManagedAgent::ClaudeCode,
        ManagedAgent::Pi,
    ]);
    let first = render_bundle(&spec).unwrap();
    let second = render_bundle(&spec).unwrap();
    assert_eq!(first.manifest, second.manifest);
    assert_eq!(first.artifacts.len(), 14);
    for (left, right) in first.artifacts.iter().zip(&second.artifacts) {
        assert_eq!(left.path, right.path);
        assert_eq!(left.bytes, right.bytes);
        let text = String::from_utf8(left.bytes.clone()).unwrap();
        if left.path != "pi/extension-v1/package.json" && env!("CARGO_PKG_VERSION") != "1.0.0" {
            assert!(!text.contains(env!("CARGO_PKG_VERSION")));
        }
        for forbidden in [
            "machine-identity",
            "generation_token",
            "/Users/",
            "C:\\Users\\",
        ] {
            assert!(
                !text.contains(forbidden),
                "{} contained {forbidden}",
                left.path
            );
        }
    }

    let codex_settings = first
        .artifacts
        .iter()
        .find(|artifact| artifact.path == "codex/settings-v1/config.toml")
        .unwrap();
    let codex_settings = String::from_utf8_lossy(&codex_settings.bytes);
    assert!(codex_settings.contains("https://relay.example.com:443/v1"));
    assert!(codex_settings.contains(ROUTE_TOKEN_HEADER));
    assert!(codex_settings.contains(ROUTE_TOKEN_ENV));
    assert!(!codex_settings.contains(&credential()));

    assert_codex_end_hooks(&first);

    for artifact in first
        .artifacts
        .iter()
        .filter(|artifact| artifact.path.ends_with("hooks/hooks.json"))
    {
        let hooks = String::from_utf8_lossy(&artifact.bytes);
        assert!(hooks.contains("/opt/nvidia/bin/nemo-relay-dispatch daemon hook"));
        assert!(hooks.contains("--daemon-address https://relay.example.com:443"));
        assert!(!hooks.contains("hook-forward"));
    }

    assert_pi_bundle_artifacts(&first);
}

#[test]
fn managed_claude_bundle_enables_hints_and_preserves_turn_end_hooks() {
    let bundle = render_bundle(&spec([ManagedAgent::ClaudeCode])).unwrap();
    let artifact = bundle
        .artifacts
        .iter()
        .find(|artifact| artifact.path == "claude-code/plugin-v1/hooks/hooks.json")
        .unwrap();
    let hooks: Value = serde_json::from_slice(&artifact.bytes).unwrap();
    assert!(hooks["hooks"]["StopFailure"].is_array());
    assert_eq!(hooks["hooks"]["StopFailure"], hooks["hooks"]["Stop"]);

    let claude_settings = bundle
        .artifacts
        .iter()
        .find(|artifact| artifact.path == "claude-code/settings-v1/managed-settings.json")
        .unwrap();
    let claude_settings: Value = serde_json::from_slice(&claude_settings.bytes).unwrap();
    assert_eq!(
        claude_settings["env"]["ANTHROPIC_BASE_URL"],
        "https://relay.example.com:443"
    );
    assert_eq!(
        claude_settings["env"]["CLAUDE_CODE_GATEWAY_HINT_HEADERS"],
        "1"
    );
}

// Managed Codex installs must close interrupted turns and ended sessions like CLI installs.
fn assert_codex_end_hooks(bundle: &RenderedBundle) {
    let codex_hooks = bundle
        .artifacts
        .iter()
        .find(|artifact| artifact.path == "codex/plugin-v1/hooks/hooks.json")
        .unwrap();
    let codex_hooks: serde_json::Value = serde_json::from_slice(&codex_hooks.bytes).unwrap();
    for event in ["SessionEnd", "Interrupt"] {
        // Codex caps these two at 3 seconds and warns about anything longer.
        assert_eq!(
            codex_hooks["hooks"][event][0]["hooks"][0]["timeout"].as_u64(),
            Some(3),
            "missing or uncapped {event}"
        );
    }
}

fn assert_pi_bundle_artifacts(bundle: &RenderedBundle) {
    let pi_config = bundle
        .artifacts
        .iter()
        .find(|artifact| artifact.path == "pi/extension-v1/managed-config.json")
        .unwrap();
    let pi_config: serde_json::Value = serde_json::from_slice(&pi_config.bytes).unwrap();
    assert_eq!(pi_config["daemonAddress"], "https://relay.example.com:443");
    assert_eq!(
        pi_config["dispatcherCommand"],
        "/opt/nvidia/bin/nemo-relay-dispatch"
    );

    for (path, expected) in [
        (
            "pi/extension-v1/README.md",
            canonical_embedded_text(include_str!(
                "../../../src/daemon/managed/pi_extension/README.md"
            ))
            .into_bytes(),
        ),
        (
            "pi/extension-v1/index.ts",
            canonical_embedded_text(include_str!(
                "../../../src/daemon/managed/pi_extension/index.ts"
            ))
            .into_bytes(),
        ),
        (
            "pi/extension-v1/package.json",
            canonical_embedded_text(include_str!(
                "../../../src/daemon/managed/pi_extension/package.json"
            ))
            .into_bytes(),
        ),
        (
            "pi/extension-v1/tsconfig.json",
            canonical_embedded_text(include_str!(
                "../../../src/daemon/managed/pi_extension/tsconfig.json"
            ))
            .into_bytes(),
        ),
    ] {
        let rendered = bundle
            .artifacts
            .iter()
            .find(|artifact| artifact.path == path)
            .unwrap();
        assert_eq!(rendered.bytes, expected, "{path}");
    }
}

#[test]
fn managed_pi_launch_disables_discovered_extensions() {
    const ISOLATED_LAUNCH: &str = "pi --no-extensions -e ";
    const NON_ISOLATED_LAUNCH: &str = "pi -e ";

    let rendered = render_bundle(&spec([ManagedAgent::Pi])).unwrap();
    let readme = rendered
        .artifacts
        .iter()
        .find(|artifact| artifact.path == "pi/extension-v1/README.md")
        .unwrap();
    let readme = std::str::from_utf8(&readme.bytes).unwrap();
    assert!(
        readme.contains(ISOLATED_LAUNCH),
        "rendered managed Pi README must suppress all discovered Pi extensions"
    );
    assert!(
        !readme.contains(NON_ISOLATED_LAUNCH),
        "rendered managed Pi README must not document a non-isolated managed Pi launch"
    );
}

#[test]
fn managed_pi_extension_forwards_custom_provider_endpoints_without_route_urls() {
    let source = include_str!("../../../src/daemon/managed/pi_extension/index.ts");

    for contract in [
        "['daemon', 'mcp', '--daemon-address'",
        "/hooks/pi",
        "pi.registerProvider(model.provider",
        "'openai-completions'",
        "'openai-responses'",
        "'anthropic-messages'",
        "pi.on('session_start'",
        "pi.on('session_before_compact'",
        "pi.on('session_compact'",
        "pi.on('tool_call'",
        "pi.on('user_bash'",
        "typeof toolCall.tool_call_id !== 'string'",
        "shapeViolation(current, toolCall.input)",
        "'tool_arguments_transformed'",
        "code: 'model-registry-unavailable'",
        "function toolResultText(content: unknown)",
        "function sliceAtCodePointBoundary(value: string",
        "const MCP_READY_TIMEOUT_MS = 180_000",
        "[CLIENT_TOKEN_HEADER]: active.credential",
        "const UPSTREAM_BASE_URL_HEADER = 'x-nemo-relay-upstream-base-url'",
        "[UPSTREAM_BASE_URL_HEADER]: decision.upstream",
    ] {
        assert!(source.contains(contract), "missing Pi contract: {contract}");
    }

    assert_eq!(
        source.matches("const CLIENT_TOKEN_HEADER =").count(),
        1,
        "the managed Pi extension must define one Relay-specific public header"
    );
    for forbidden in [
        "x-nemo-relay-session-id",
        "x-nemo-relay-fingerprint",
        "x-nemo-relay-generation",
    ] {
        assert!(
            !source.contains(forbidden),
            "managed Pi source contains forbidden routing metadata: {forbidden}"
        );
    }
}

#[test]
fn managed_pi_config_json_encodes_cross_platform_deployment_values() {
    let spec = ManagedBundleSpec::new(
        "https://relay.example.com:443",
        "C:\\ProgramData\\NVIDIA\\nemo-relay-dispatch.exe",
        ManagedPlatform::Windows,
        [ManagedAgent::Pi],
    )
    .unwrap();
    let rendered = render_bundle(&spec).unwrap();
    let config = rendered
        .artifacts
        .iter()
        .find(|artifact| artifact.path == "pi/extension-v1/managed-config.json")
        .unwrap();
    let text = String::from_utf8(config.bytes.clone()).unwrap();
    assert!(!text.contains("__NEMO_RELAY_"));
    let value: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(
        value["dispatcherCommand"],
        "C:\\ProgramData\\NVIDIA\\nemo-relay-dispatch.exe"
    );
}

#[test]
fn v1_artifact_bytes_do_not_depend_on_binary_or_platform_versioning() {
    let source = include_str!("../../../src/daemon/managed/mod.rs");
    assert!(!source.contains("env!(\"CARGO_PKG_VERSION\")"));

    let linux = render_bundle(&spec([ManagedAgent::Codex])).unwrap();
    let macos_spec = ManagedBundleSpec::new(
        "https://relay.example.com:443",
        "/opt/nvidia/bin/nemo-relay-dispatch",
        ManagedPlatform::Macos,
        [ManagedAgent::Codex],
    )
    .unwrap();
    let macos = render_bundle(&macos_spec).unwrap();
    let linux_artifacts = linux
        .artifacts
        .into_iter()
        .map(|artifact| (artifact.path, artifact.bytes))
        .collect::<Vec<_>>();
    let macos_artifacts = macos
        .artifacts
        .into_iter()
        .map(|artifact| (artifact.path, artifact.bytes))
        .collect::<Vec<_>>();
    assert_eq!(linux_artifacts, macos_artifacts);
}

#[test]
fn codex_cwd_uses_the_target_dispatcher_directory() {
    for (platform, dispatcher, directory) in [
        (
            ManagedPlatform::Macos,
            "/opt/nvidia/bin/nemo-relay",
            "/opt/nvidia/bin",
        ),
        (
            ManagedPlatform::Linux,
            "/opt/nvidia/bin/nemo-relay",
            "/opt/nvidia/bin",
        ),
        (ManagedPlatform::Linux, "/nemo-relay", "/"),
        (
            ManagedPlatform::Linux,
            "/opt/nvidia:/nemo-relay",
            "/opt/nvidia:",
        ),
        (
            ManagedPlatform::Windows,
            "C:/ProgramData/NVIDIA/NeMoRelay/nemo-relay.exe",
            "C:/ProgramData/NVIDIA/NeMoRelay",
        ),
        (
            ManagedPlatform::Windows,
            r"C:\ProgramData\NVIDIA\NeMoRelay\nemo-relay.exe",
            r"C:\ProgramData\NVIDIA\NeMoRelay",
        ),
        (ManagedPlatform::Windows, "C:/nemo-relay.exe", "C:/"),
        (ManagedPlatform::Windows, r"C:\nemo-relay.exe", r"C:\"),
        (
            ManagedPlatform::Windows,
            "//server/share/nemo-relay.exe",
            "//server/share",
        ),
        (
            ManagedPlatform::Windows,
            r"\\server\share\nemo-relay.exe",
            r"\\server\share",
        ),
    ] {
        let spec = ManagedBundleSpec::new(
            "https://relay.example.com:443",
            dispatcher,
            platform,
            [ManagedAgent::Codex],
        )
        .unwrap();
        let rendered = render_bundle(&spec).unwrap();
        let mcp = rendered
            .artifacts
            .iter()
            .find(|artifact| artifact.path == "codex/plugin-v1/.mcp.json")
            .unwrap();
        let value: serde_json::Value = serde_json::from_slice(&mcp.bytes).unwrap();
        assert_eq!(value["nemo-relay"]["cwd"], directory, "{dispatcher}");
        assert_eq!(value["nemo-relay"]["command"], dispatcher);
    }
}

#[test]
fn canonical_v1_bundle_matches_the_golden_digest() {
    // This digest pins the v1 manifest and every artifact byte for a canonical deployment,
    // including the supported hook set. Update it only for intentional bundle changes.
    const GOLDEN_SHA256: &str = "ffec5d0380d24f97bb2f3a6047cfb34ef8e5568c12354e59eff5b351f43ef83c";
    let rendered = render_bundle(&spec([
        ManagedAgent::Codex,
        ManagedAgent::ClaudeCode,
        ManagedAgent::Pi,
    ]))
    .unwrap();
    assert_eq!(rendered_bundle_digest(&rendered).to_string(), GOLDEN_SHA256);
}

#[test]
fn embedded_managed_text_has_platform_independent_line_endings() {
    assert_eq!(
        canonical_embedded_text("first\r\nsecond\r\n"),
        "first\nsecond\n"
    );
    assert_eq!(
        canonical_embedded_text("first\nsecond\n"),
        "first\nsecond\n"
    );
}

#[test]
fn write_is_create_only_and_existing_exact_bundle_is_not_rewritten() {
    let directory = tempdir().unwrap();
    let root = directory.path().join("bundle");
    let spec = spec([ManagedAgent::Codex]);
    let first_digest = write_new_bundle(&root, &spec).unwrap();
    let manifest = root.join(MANIFEST_FILE);
    let before = std::fs::metadata(&manifest).unwrap().modified().unwrap();
    let second_digest = write_new_bundle(&root, &spec).unwrap();
    assert_eq!(first_digest, second_digest);
    let after = std::fs::metadata(&manifest).unwrap().modified().unwrap();
    assert_eq!(before, after);

    let other_deployment = ManagedBundleSpec::new(
        "https://other-relay.example.com:443",
        "/opt/nvidia/bin/nemo-relay-dispatch",
        ManagedPlatform::Linux,
        [ManagedAgent::Codex],
    )
    .unwrap();
    let error = write_new_bundle(&root, &other_deployment)
        .unwrap_err()
        .to_string();
    assert!(error.contains("different deployment bytes"), "{error}");
    assert_eq!(
        before,
        std::fs::metadata(&manifest).unwrap().modified().unwrap()
    );

    let config = root.join("codex/settings-v1/config.toml");
    make_test_artifact_writable(&config);
    std::fs::write(&config, "changed\n").unwrap();
    let error = write_new_bundle(&root, &spec).unwrap_err().to_string();
    assert!(error.contains("exact canonical bytes"), "{error}");
    assert_eq!(
        std::fs::read_to_string(root.join("codex/settings-v1/config.toml")).unwrap(),
        "changed\n"
    );
}

#[test]
fn older_bundle_reports_replacement_steps_without_rewriting_it() {
    let directory = tempdir().unwrap();
    let root = directory.path().join("old-bundle");
    let spec = spec([
        ManagedAgent::Codex,
        ManagedAgent::ClaudeCode,
        ManagedAgent::Pi,
    ]);
    let mut old = render_bundle(&spec).unwrap();
    // Model an internally consistent v1 bundle from before Claude gateway hints.
    let settings = old
        .artifacts
        .iter_mut()
        .find(|artifact| artifact.path == "claude-code/settings-v1/managed-settings.json")
        .unwrap();
    let mut value: Value = serde_json::from_slice(&settings.bytes).unwrap();
    assert!(
        value["env"]
            .as_object_mut()
            .unwrap()
            .remove("CLAUDE_CODE_GATEWAY_HINT_HEADERS")
            .is_some()
    );
    settings.bytes = json_bytes(&value).unwrap();
    let mut manifest: ManagedManifest = serde_json::from_slice(&old.manifest).unwrap();
    let entry = manifest
        .artifacts
        .iter_mut()
        .find(|artifact| artifact.path == settings.path)
        .unwrap();
    entry.byte_length = settings.bytes.len() as u64;
    entry.sha256 = sha256_hex(&settings.bytes);
    old.manifest = json_bytes(&manifest).unwrap();
    let old_digest = rendered_bundle_digest(&old);
    let before = old
        .artifacts
        .iter()
        .map(|artifact| (artifact.path, artifact.bytes.clone()))
        .chain(std::iter::once((MANIFEST_FILE, old.manifest.clone())))
        .collect::<Vec<_>>();
    std::fs::create_dir(&root).unwrap();
    write_rendered_bundle(&root, old).unwrap();

    let refresh_error = refresh_bundle(&root, &old_digest).unwrap_err().to_string();
    let reuse_error = write_new_bundle(&root, &spec).unwrap_err().to_string();
    assert_eq!(refresh_error, reuse_error);
    for guidance in [
        "different Relay release or modified",
        "nemo-relay daemon managed-bundle --output <new-directory>",
        "same daemon address, dispatcher command, platform, and agents",
        "update agent launch paths",
        "provision its new SHA-256 separately",
        "cannot be regenerated in place",
    ] {
        assert!(refresh_error.contains(guidance), "{refresh_error}");
    }
    let report = crate::doctor::collect_managed_bundle_report(&root, &old_digest);
    assert_eq!(report.managed_bundle.status, crate::doctor::Status::Fail);
    assert_eq!(report.managed_bundle.details, refresh_error);
    for json in [false, true] {
        assert_eq!(
            crate::doctor::run_managed_bundle_doctor(&root, &old_digest, json).unwrap(),
            std::process::ExitCode::FAILURE
        );
    }
    for (path, bytes) in before {
        assert_eq!(std::fs::read(root.join(path)).unwrap(), bytes, "{path}");
    }

    let replacement = directory.path().join("replacement-bundle");
    let new_digest = write_new_bundle(&replacement, &spec).unwrap();
    assert_ne!(old_digest, new_digest);
    let token = credential();
    let _environment = managed_environment(&token);
    refresh_bundle(&replacement, &new_digest).unwrap();
    assert!(refresh_bundle(&replacement, &old_digest).is_err());
}

#[test]
fn managed_refresh_is_validation_only() {
    let directory = tempdir().unwrap();
    let root = directory.path().join("bundle");
    let digest = write_new_bundle(&root, &spec([ManagedAgent::Codex])).unwrap();
    let before = std::fs::read(root.join(MANIFEST_FILE)).unwrap();
    let token = credential();
    let _environment = EnvScope::set(&[(ROUTE_TOKEN_ENV, Some(OsStr::new(&token)))]);

    refresh_bundle(&root, &digest).unwrap();

    assert_eq!(std::fs::read(root.join(MANIFEST_FILE)).unwrap(), before);
}

#[test]
fn doctor_validation_checks_exact_bytes_and_managed_environment() {
    let directory = tempdir().unwrap();
    let root = directory.path().join("bundle");
    let digest = write_new_bundle(
        &root,
        &spec([ManagedAgent::Codex, ManagedAgent::ClaudeCode]),
    )
    .unwrap();
    let token = credential();
    let _environment = managed_environment(&token);

    let validation = refresh_bundle(&root, &digest).unwrap();
    assert_eq!(validation.artifact_count, 8);
    assert_eq!(validation.daemon_address, "https://relay.example.com:443");
    assert_eq!(validation.sha256, digest);

    let hooks = root.join("claude-code/plugin-v1/hooks/hooks.json");
    make_test_artifact_writable(&hooks);
    let mut changed = std::fs::read(&hooks).unwrap();
    changed.push(b' ');
    std::fs::write(&hooks, changed).unwrap();
    let error = refresh_bundle(&root, &digest).unwrap_err().to_string();
    assert!(
        error.contains("expected size limit") || error.contains("exact canonical bytes"),
        "{error}"
    );
}

#[test]
fn doctor_requires_the_separately_provisioned_bundle_digest() {
    let directory = tempdir().unwrap();
    let root = directory.path().join("bundle");
    let digest = write_new_bundle(&root, &spec([ManagedAgent::Codex])).unwrap();
    let wrong: ManagedBundleDigest =
        "0000000000000000000000000000000000000000000000000000000000000000"
            .parse()
            .unwrap();
    let _environment = EnvScope::set(&[
        (ROUTE_TOKEN_ENV, None),
        ("XDG_CONFIG_HOME", Some(directory.path().as_os_str())),
    ]);

    let error = refresh_bundle(&root, &wrong).unwrap_err().to_string();
    assert!(error.contains("SHA-256 mismatch"), "{error}");
    assert!(error.contains(&digest.to_string()), "{error}");
    assert!(!error.contains(ROUTE_TOKEN_ENV), "{error}");

    assert!(digest.to_string().parse::<ManagedBundleDigest>().is_ok());
    for malformed in [
        "0",
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        "gggggggggggggggggggggggggggggggggggggggggggggggggggggggggggggggg",
    ] {
        assert!(malformed.parse::<ManagedBundleDigest>().is_err());
    }
}

#[test]
fn claude_environment_must_bind_the_custom_header_to_the_route_token() {
    let directory = tempdir().unwrap();
    let root = directory.path().join("bundle");
    let digest = write_new_bundle(&root, &spec([ManagedAgent::ClaudeCode])).unwrap();
    let token = credential();
    let wrong = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x24_u8; 32]);
    let header = format!("{ROUTE_TOKEN_HEADER}: {wrong}");
    let _environment = EnvScope::set(&[
        (ROUTE_TOKEN_ENV, Some(OsStr::new(&token))),
        (CLAUDE_CUSTOM_HEADERS_ENV, Some(OsStr::new(&header))),
    ]);

    let error = refresh_bundle(&root, &digest).unwrap_err().to_string();
    assert!(error.contains("must contain exactly one"), "{error}");
    assert!(!error.contains(&token));
    assert!(!error.contains(&wrong));
}

#[test]
fn managed_environment_requires_the_enterprise_provisioned_credential() {
    let directory = tempdir().unwrap();
    let root = directory.path().join("bundle");
    let digest = write_new_bundle(&root, &spec([ManagedAgent::Codex])).unwrap();
    let _environment = EnvScope::set(&[
        (ROUTE_TOKEN_ENV, None),
        ("XDG_CONFIG_HOME", Some(directory.path().as_os_str())),
    ]);

    let error = refresh_bundle(&root, &digest).unwrap_err().to_string();
    assert!(error.contains(ROUTE_TOKEN_ENV), "{error}");
    assert!(error.contains(".client-token"), "{error}");
    assert!(error.contains("daemon token ensure"), "{error}");
    assert!(
        error.contains("enterprise") || error.contains("managed"),
        "{error}"
    );
}

#[test]
fn managed_environment_accepts_a_file_sourced_credential_and_reports_its_source() {
    let directory = tempdir().unwrap();
    let root = directory.path().join("bundle");
    let digest = write_new_bundle(
        &root,
        &spec([ManagedAgent::Codex, ManagedAgent::ClaudeCode]),
    )
    .unwrap();
    let config = directory.path().join("xdg");
    let environment = EnvScope::set(&[
        (ROUTE_TOKEN_ENV, None),
        (CLAUDE_CUSTOM_HEADERS_ENV, None),
        ("XDG_CONFIG_HOME", Some(config.as_os_str())),
    ]);
    let token_path = crate::daemon::common::client_token::client_token_path().unwrap();
    assert!(token_path.starts_with(&config));
    crate::filesystem::atomic_write_private(&token_path, format!("{}\n", credential()).as_bytes())
        .unwrap();

    let validation = refresh_bundle(&root, &digest).unwrap();
    assert_eq!(validation.credential_source, Some(CredentialSource::File));

    // An environment credential still takes precedence and keeps the strict Claude header check.
    drop(environment);
    let token = credential();
    let _environment = EnvScope::set(&[
        (ROUTE_TOKEN_ENV, Some(OsStr::new(&token))),
        (CLAUDE_CUSTOM_HEADERS_ENV, None),
        ("XDG_CONFIG_HOME", Some(config.as_os_str())),
    ]);
    let error = refresh_bundle(&root, &digest).unwrap_err().to_string();
    assert!(error.contains(CLAUDE_CUSTOM_HEADERS_ENV), "{error}");
}

#[cfg(unix)]
#[test]
fn file_credential_rejects_a_present_non_unicode_claude_header() {
    use std::os::unix::ffi::OsStrExt;

    let directory = tempdir().unwrap();
    let root = directory.path().join("bundle");
    let digest = write_new_bundle(&root, &spec([ManagedAgent::ClaudeCode])).unwrap();
    let config = directory.path().join("xdg");
    let _environment = EnvScope::set(&[
        (ROUTE_TOKEN_ENV, None),
        (
            CLAUDE_CUSTOM_HEADERS_ENV,
            Some(OsStr::from_bytes(b"x-nemo-relay-client-token: \xff")),
        ),
        ("XDG_CONFIG_HOME", Some(config.as_os_str())),
    ]);
    let token_path = crate::daemon::common::client_token::client_token_path().unwrap();
    crate::filesystem::atomic_write_private(&token_path, format!("{}\n", credential()).as_bytes())
        .unwrap();

    // Only an absent header is accepted for a file credential; a present one is still checked.
    let error = refresh_bundle(&root, &digest).unwrap_err().to_string();
    assert!(error.contains("not valid Unicode"), "{error}");
}

#[test]
fn managed_pi_requires_an_environment_credential_even_with_a_token_file() {
    let directory = tempdir().unwrap();
    let root = directory.path().join("bundle");
    let digest = write_new_bundle(&root, &spec([ManagedAgent::Pi])).unwrap();
    let config = directory.path().join("xdg");
    let token = credential();
    let environment = EnvScope::set(&[
        (ROUTE_TOKEN_ENV, None),
        ("XDG_CONFIG_HOME", Some(config.as_os_str())),
    ]);
    let token_path = crate::daemon::common::client_token::client_token_path().unwrap();
    crate::filesystem::atomic_write_private(&token_path, format!("{token}\n").as_bytes()).unwrap();

    // The v1 Pi extension reads only its environment, so a file-only credential cannot start it.
    let error = refresh_bundle(&root, &digest).unwrap_err().to_string();
    assert!(error.contains("managed Pi"), "{error}");
    assert!(error.contains(ROUTE_TOKEN_ENV), "{error}");
    assert!(!error.contains(&token));

    drop(environment);
    let _environment = EnvScope::set(&[
        (ROUTE_TOKEN_ENV, Some(OsStr::new(&token))),
        ("XDG_CONFIG_HOME", Some(config.as_os_str())),
    ]);
    let validation = refresh_bundle(&root, &digest).unwrap();
    assert_eq!(
        validation.credential_source,
        Some(CredentialSource::Environment)
    );
}

#[test]
fn doctor_rejects_extra_files_and_noncanonical_manifest_bytes() {
    let directory = tempdir().unwrap();
    let root = directory.path().join("bundle");
    let digest = write_new_bundle(&root, &spec([ManagedAgent::Pi])).unwrap();
    let token = credential();
    let _environment = EnvScope::set(&[(ROUTE_TOKEN_ENV, Some(OsStr::new(&token)))]);

    std::fs::write(root.join("unmanaged.json"), "{}\n").unwrap();
    let error = refresh_bundle(&root, &digest).unwrap_err().to_string();
    assert!(error.contains("unexpected artifact"), "{error}");
    std::fs::remove_file(root.join("unmanaged.json")).unwrap();

    let manifest = root.join(MANIFEST_FILE);
    make_test_artifact_writable(&manifest);
    let value: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&manifest).unwrap()).unwrap();
    std::fs::write(&manifest, serde_json::to_vec(&value).unwrap()).unwrap();
    let error = refresh_bundle(&root, &digest).unwrap_err().to_string();
    assert!(error.contains("canonical"), "{error}");
}

#[test]
fn doctor_rejects_missing_oversized_and_non_file_artifacts() {
    let directory = tempdir().unwrap();
    let token = credential();
    let _environment = EnvScope::set(&[(ROUTE_TOKEN_ENV, Some(OsStr::new(&token)))]);

    let missing_root = directory.path().join("missing-root");
    let digest: ManagedBundleDigest =
        "0000000000000000000000000000000000000000000000000000000000000000"
            .parse()
            .unwrap();
    assert!(refresh_bundle(&missing_root, &digest).is_err());

    let regular_root = directory.path().join("regular-root");
    std::fs::write(&regular_root, b"not a directory").unwrap();
    assert!(refresh_bundle(&regular_root, &digest).is_err());

    let root = directory.path().join("bundle");
    let digest = write_new_bundle(&root, &spec([ManagedAgent::Codex])).unwrap();
    let artifact = root.join("codex/settings-v1/config.toml");
    std::fs::remove_file(&artifact).unwrap();
    assert!(refresh_bundle(&root, &digest).is_err());

    write_new_bundle(&root, &spec([ManagedAgent::Codex])).unwrap_err();
    std::fs::create_dir(&artifact).unwrap();
    assert!(refresh_bundle(&root, &digest).is_err());
}

#[cfg(unix)]
#[test]
/// Accepts linked bundle files while rejecting changes to their target bytes.
fn doctor_accepts_symlinked_manifest_and_nested_artifact_and_checks_target_bytes() {
    let directory = tempdir().unwrap();
    let token = credential();
    let _environment = EnvScope::set(&[(ROUTE_TOKEN_ENV, Some(OsStr::new(&token)))]);

    for relative in [MANIFEST_FILE, "codex/settings-v1/config.toml"] {
        let root = directory.path().join(relative.replace('/', "-"));
        let digest = write_new_bundle(&root, &spec([ManagedAgent::Codex])).unwrap();
        let target = root.join(relative);
        let original = directory
            .path()
            .join(format!("{}.original", relative.replace('/', "-")));
        std::fs::rename(&target, &original).unwrap();
        std::os::unix::fs::symlink(&original, &target).unwrap();
        refresh_bundle(&root, &digest).unwrap();
        std::fs::remove_file(&original).unwrap();
        std::fs::write(&original, b"tampered").unwrap();
        assert!(refresh_bundle(&root, &digest).is_err(), "{relative}");
    }
}

#[test]
fn pi_placeholder_replacement_requires_exactly_one_json_string() {
    assert!(replace_json_string_value("{}", "missing", "value").is_err());
    assert!(replace_json_string_value(r#"["same","same"]"#, "same", "value").is_err());
    assert_eq!(
        replace_json_string_value(
            r#"{"key":"placeholder"}"#,
            "placeholder",
            "quoted \"value\""
        )
        .unwrap(),
        r#"{"key":"quoted \"value\""}"#
    );
}

#[cfg(unix)]
#[test]
/// Validates a managed bundle through linked root and nested directories.
fn doctor_accepts_a_symlinked_bundle_root_and_nested_directory() {
    let directory = tempdir().unwrap();
    let root = directory.path().join("bundle");
    let alias = directory.path().join("bundle-alias");
    let digest = write_new_bundle(&root, &spec([ManagedAgent::Pi])).unwrap();
    let token = credential();
    let _environment = EnvScope::set(&[(ROUTE_TOKEN_ENV, Some(OsStr::new(&token)))]);
    let original = directory.path().join("pi-original");
    std::fs::rename(root.join("pi"), &original).unwrap();
    std::os::unix::fs::symlink(&original, root.join("pi")).unwrap();
    std::os::unix::fs::symlink(&root, &alias).unwrap();

    refresh_bundle(&alias, &digest).unwrap();
}

#[test]
fn spec_rejects_mutable_or_unsafe_inputs() {
    for address in [
        "https://relay.example.com",
        "http://relay.example.com:80",
        "https://relay.example.com:443/tenant/alice",
    ] {
        assert!(
            ManagedBundleSpec::new(
                address,
                "C:\\ProgramData\\NVIDIA\\nemo-relay-dispatch.exe",
                ManagedPlatform::Windows,
                [ManagedAgent::Codex]
            )
            .is_err(),
            "accepted {address}"
        );
    }
    for dispatcher in [
        "",
        "nemo relay",
        "nemo-relay-dispatch",
        "nemo-relay;malicious",
        "/Users/alice/bin/nemo-relay",
        "/home/alice/bin/nemo-relay",
        "/root/bin/nemo-relay",
        "/tmp/nemo-relay",
        "/opt/nvidia/../alice/nemo-relay",
        "C:\\ProgramData\\NVIDIA\\nemo-relay.exe",
    ] {
        assert!(
            ManagedBundleSpec::new(
                "https://relay.example.com:443",
                dispatcher,
                ManagedPlatform::Macos,
                [ManagedAgent::Codex]
            )
            .is_err(),
            "accepted {dispatcher}"
        );
    }

    for (platform, dispatcher) in [
        (ManagedPlatform::Windows, "nemo-relay-dispatch"),
        (ManagedPlatform::Windows, "C:\\Users\\alice\\nemo-relay.exe"),
        (
            ManagedPlatform::Windows,
            "C:\\Windows\\Temp\\nemo-relay.exe",
        ),
        (ManagedPlatform::Windows, "/opt/nvidia/nemo-relay"),
        (ManagedPlatform::Windows, r"\\server\share"),
        (ManagedPlatform::Windows, "//server/share"),
        (ManagedPlatform::Windows, r"\\server"),
    ] {
        assert!(
            ManagedBundleSpec::new(
                "https://relay.example.com:443",
                dispatcher,
                platform,
                [ManagedAgent::Codex]
            )
            .is_err(),
            "accepted {dispatcher}"
        );
    }

    for (platform, dispatcher) in [
        (
            ManagedPlatform::Linux,
            "/opt/nvidia/bin/nemo-relay-dispatch",
        ),
        (
            ManagedPlatform::Macos,
            "/Library/NVIDIA/bin/nemo-relay-dispatch",
        ),
        (
            ManagedPlatform::Windows,
            "C:\\ProgramData\\NVIDIA\\nemo-relay-dispatch.exe",
        ),
        (
            ManagedPlatform::Windows,
            "\\\\relay.example.com\\nvidia\\nemo-relay-dispatch.exe",
        ),
    ] {
        ManagedBundleSpec::new(
            "https://relay.example.com:443",
            dispatcher,
            platform,
            [ManagedAgent::Codex],
        )
        .unwrap();
    }
}

#[test]
fn managed_bundle_value_types_and_empty_agent_sets_are_strict() {
    assert_eq!(ManagedPlatform::Linux.as_str(), "linux");
    assert_eq!(ManagedPlatform::Macos.as_str(), "macos");
    assert_eq!(ManagedPlatform::Windows.as_str(), "windows");
    assert_eq!(ManagedAgent::Codex.hook_argument(), "codex");
    assert_eq!(ManagedAgent::ClaudeCode.hook_argument(), "claude");
    assert_eq!(ManagedAgent::Pi.hook_argument(), "pi");
    assert!(
        ManagedBundleSpec::new(
            "https://relay.example.com:443",
            "/opt/nvidia/bin/nemo-relay",
            ManagedPlatform::Linux,
            [],
        )
        .is_err()
    );
    for invalid in [
        "",
        "ABCDEF0000000000000000000000000000000000000000000000000000000000",
        "g000000000000000000000000000000000000000000000000000000000000000",
    ] {
        assert!(invalid.parse::<ManagedBundleDigest>().is_err());
    }
}

#[test]
fn managed_bundle_rejects_invalid_manifest_family_and_artifact_capacity() {
    let directory = tempdir().unwrap();
    let root = directory.path().join("bundle");
    let _digest = write_new_bundle(&root, &spec([ManagedAgent::Codex])).unwrap();
    let manifest_path = root.join(MANIFEST_FILE);
    make_test_artifact_writable(&manifest_path);
    let original = std::fs::read(&manifest_path).unwrap();
    let mut manifest: serde_json::Value = serde_json::from_slice(&original).unwrap();
    manifest["schema_version"] = json!(SCHEMA_VERSION + 1);
    std::fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    assert!(validate_bundle_files(&root, false, None).is_err());

    manifest = serde_json::from_slice(&original).unwrap();
    manifest["artifacts"] = Value::Array(
        (0..=MAX_ARTIFACTS)
            .map(|index| {
                json!({
                    "agent": "codex",
                    "path": format!("artifact-{index}"),
                    "byte_length": 0,
                    "sha256": "0".repeat(64),
                })
            })
            .collect(),
    );
    std::fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    assert!(validate_bundle_files(&root, false, None).is_err());
}

#[test]
/// Preserves create-only writes, bounded reads, and the bundle entry budget.
fn managed_file_helpers_reject_overwrite_oversize_and_excessive_entries() {
    let directory = tempdir().unwrap();
    let file = directory.path().join("artifact");
    write_new_file(&file, b"first").unwrap();
    assert!(write_new_file(&file, b"second").is_err());
    assert_eq!(read_bounded(&file, 5).unwrap(), b"first");
    assert!(read_bounded(&file, 4).is_err());
    assert!(read_bounded(&directory.path().join("missing"), 4).is_err());
    assert!(read_bounded(directory.path(), 4).is_err());

    let root = directory.path().join("bundle");
    std::fs::create_dir(&root).unwrap();
    for index in 0..=(MAX_ARTIFACTS * 4) {
        std::fs::create_dir(root.join(format!("empty-{index}"))).unwrap();
    }
    let error = bundle_files(&root).unwrap_err().to_string();
    assert!(error.contains("too many filesystem entries"), "{error}");
}

#[cfg(unix)]
#[test]
/// Distinguishes ancestor cycles from harmless aliases to sibling directories.
fn managed_bundle_reports_directory_symlink_cycles_but_accepts_sibling_aliases() {
    use std::os::unix::fs::symlink;

    let directory = tempdir().unwrap();
    let root = directory.path().join("bundle");
    let nested = root.join("nested");
    std::fs::create_dir_all(&nested).unwrap();
    let link = nested.join("back-to-root");
    symlink(&root, &link).unwrap();
    let error = bundle_files(&root).unwrap_err().to_string();
    assert!(error.contains("directory symlink cycle"), "{error}");
    assert!(error.contains(&link.display().to_string()), "{error}");

    std::fs::remove_file(link).unwrap();
    symlink(&nested, root.join("sibling-alias")).unwrap();
    assert!(bundle_files(&root).unwrap().is_empty());
}

#[cfg(unix)]
#[test]
/// Rejects a FIFO before attempting a blocking managed-artifact read.
fn managed_file_reader_rejects_a_fifo_without_waiting_for_a_writer() {
    use std::os::unix::ffi::OsStrExt;

    let directory = tempdir().unwrap();
    let fifo = directory.path().join("artifact");
    let name = std::ffi::CString::new(fifo.as_os_str().as_bytes()).unwrap();
    // SAFETY: name is a valid NUL-terminated path; mode contains only permission bits.
    assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
    let error = read_bounded(&fifo, 1024).unwrap_err().to_string();
    assert!(error.contains("must be a regular file"), "{error}");
}
