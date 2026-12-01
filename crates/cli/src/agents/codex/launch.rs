// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::path::PathBuf;

use serde_json::Value;

use crate::agents::CodingAgent;
use crate::configuration::{RELAY_PLUGIN_ID, RELAY_SOURCE_PLUGIN_ID};
use crate::error::CliError;
use crate::hooks::{generated_policy_hooks, transparent_hook_forward_commands_with_config};
use crate::process::PreparedAgentLaunch;

pub(crate) fn prepare(launch: &mut PreparedAgentLaunch, gateway_url: &str) -> Result<(), CliError> {
    let has_openai_key = std::env::var("OPENAI_API_KEY")
        .ok()
        .is_some_and(|value| !value.is_empty());
    let has_codex_auth = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(|home| PathBuf::from(home).join(".codex/auth.json").exists())
        .unwrap_or(false);
    if !has_openai_key && !has_codex_auth {
        eprintln!(
            "warning: No OpenAI credentials found. Either set OPENAI_API_KEY \
             (e.g. {}), log in to codex (`codex --login`), \
             or pass `--openai-base-url` to an upstream that needs no key.",
            crate::shell_advice::openai_api_key_example(cfg!(windows))
        );
    }
    let hook_root = temp_dir("nemo-relay-codex-hooks")?;
    let hook_config = hook_root.join(".nemo-relay-hook-config.json");
    crate::hooks::HookCommandConfig::transparent(CodingAgent::Codex, gateway_url)
        .write(&hook_config)
        .map_err(CliError::Launch)?;
    launch.temp_dirs.push(hook_root);
    let hook_commands = transparent_hook_forward_commands_with_config(
        &transparent_hook_executable(),
        CodingAgent::Codex,
        &hook_config,
    )
    .map_err(CliError::Launch)?;
    let hook_groups = generated_policy_hooks(CodingAgent::Codex, &hook_commands);
    let mut args = vec![
        "--config".to_string(),
        "features.hooks=true".to_string(),
        "--config".to_string(),
        "features.multi_agent_v2.enabled=false".to_string(),
        "--config".to_string(),
        "model_provider=\"nemo-relay-openai\"".to_string(),
        "--config".to_string(),
        gateway_provider_config(gateway_url),
    ];
    if let Some(call_config) =
        realtime_call_config(gateway_url, &launch.argv[launch.host_index + 1..])?
    {
        args.push("--config".to_string());
        args.push(call_config);
    }
    for (event, groups) in hook_groups["hooks"].as_object().into_iter().flatten() {
        args.push("--config".to_string());
        args.push(format!("hooks.{event}={}", hook_groups_toml(groups)));
    }
    args.push("--config".to_string());
    args.push(session_hook_state_override(&hook_groups)?);
    insert_config_in_command_scope(&mut launch.argv, launch.host_index, args);
    Ok(())
}

fn realtime_call_config(gateway_url: &str, argv: &[String]) -> Result<Option<String>, CliError> {
    let mut overrides = toml_edit::DocumentMut::new();
    let mut profile = None;
    let mut args = argv.iter();
    while let Some(argument) = args.next() {
        if argument == "--" {
            break;
        }
        let config = if matches!(argument.as_str(), "--config" | "-c") {
            args.next().map(String::as_str)
        } else {
            argument
                .strip_prefix("--config=")
                .or_else(|| argument.strip_prefix("-c="))
        };
        if let Some(config) = config {
            if let Ok(doc) = config.parse::<toml_edit::DocumentMut>() {
                for (key, item) in doc.iter() {
                    overrides[key] = item.clone();
                }
            }
        } else if matches!(argument.as_str(), "--profile" | "-p") {
            profile = args.next().map(String::as_str);
        } else if let Some(value) = argument
            .strip_prefix("--profile=")
            .or_else(|| argument.strip_prefix("-p="))
        {
            profile = Some(value);
        } else if option_takes_separate_value(argument) {
            args.next();
        }
    }
    let profile = profile.or_else(|| overrides.get("profile").and_then(toml_edit::Item::as_str));
    super::host::transparent_realtime_call_url(gateway_url, profile, &overrides)
        .map(|url| {
            url.map(|url| {
                format!(
                    "experimental_realtime_webrtc_call_base_url={}",
                    toml_string(&url)
                )
            })
        })
        .map_err(CliError::Launch)
}

fn insert_config_in_command_scope(
    argv: &mut Vec<String>,
    host_index: usize,
    values: impl IntoIterator<Item = String>,
) {
    debug_assert!(host_index < argv.len());
    // Codex accepts configuration at each clap command level, but a nested command's
    // overrides replace the parent scope. Keep Relay's provider and hook overrides in the
    // deepest model-running `exec` scope. Parse positions rather than searching values so a
    // command such as `codex mcp remove exec` keeps the root placement.
    let Some(exec_index) = command_position(argv, host_index + 1)
        .filter(|&index| matches!(argv[index].as_str(), "exec" | "e"))
    else {
        argv.splice(host_index + 1..host_index + 1, values);
        return;
    };
    let insert_at = command_position(argv, exec_index + 1)
        .filter(|&index| matches!(argv[index].as_str(), "fork" | "resume" | "review"))
        .map_or(exec_index + 1, |index| index + 1);
    argv.splice(insert_at..insert_at, values);
}

fn command_position(argv: &[String], mut index: usize) -> Option<usize> {
    while let Some(argument) = argv.get(index).map(String::as_str) {
        if argument == "--" {
            return None;
        }
        if option_takes_separate_value(argument) {
            index += 2;
        } else if option_is_self_contained(argument) {
            index += 1;
        } else {
            return Some(index);
        }
    }
    None
}

fn option_is_self_contained(argument: &str) -> bool {
    (argument.starts_with("--") && argument.contains('='))
        || (argument.starts_with('-') && !argument.starts_with("--") && argument.len() > 2)
        || matches!(
            argument,
            "--strict-config"
                | "--full-auto"
                | "--oss"
                | "--dangerously-bypass-approvals-and-sandbox"
                | "--dangerously-bypass-hook-trust"
                | "--search"
                | "--no-alt-screen"
                | "--skip-git-repo-check"
                | "--ephemeral"
                | "--ignore-user-config"
                | "--ignore-rules"
                | "--json"
                | "-h"
                | "--help"
                | "-V"
                | "--version"
        )
}

fn option_takes_separate_value(argument: &str) -> bool {
    matches!(
        argument,
        "-c" | "--config"
            | "--enable"
            | "--disable"
            | "--remote"
            | "--remote-auth-token-env"
            | "-i"
            | "--image"
            | "-m"
            | "--model"
            | "--local-provider"
            | "-p"
            | "--profile"
            | "-s"
            | "--sandbox"
            | "-C"
            | "--cd"
            | "--add-dir"
            | "-a"
            | "--ask-for-approval"
            | "--output-schema"
            | "--color"
            | "-o"
            | "--output-last-message"
    )
}

pub(crate) fn session_hook_state_override(generated: &Value) -> Result<String, CliError> {
    session_hook_state_override_for_platform(generated, cfg!(windows))
}

pub(crate) fn session_hook_state_override_for_platform(
    generated: &Value,
    windows: bool,
) -> Result<String, CliError> {
    // Codex discovers session flags under a synthetic absolute path, rooted at C:\ on
    // Windows and / elsewhere. Trust keys must match that path exactly or exec skips the hooks.
    let source_path = if windows {
        r"C:\<session-flags>\config.toml"
    } else {
        "/<session-flags>/config.toml"
    };
    let events = generated
        .get("hooks")
        .and_then(Value::as_object)
        .ok_or_else(|| CliError::Launch("generated Codex hooks were malformed".into()))?;
    let mut states = Vec::new();
    for (event, groups) in events {
        let groups = groups.as_array().ok_or_else(|| {
            CliError::Launch(format!(
                "generated Codex {event} hook groups were malformed"
            ))
        })?;
        let event_key = hook_event_key(event);
        for (group_index, group) in groups.iter().enumerate() {
            let group = group.as_object().ok_or_else(|| {
                CliError::Launch(format!("generated Codex {event} hook group was malformed"))
            })?;
            let handlers = group
                .get("hooks")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    CliError::Launch(format!(
                        "generated Codex {event} hook handlers were malformed"
                    ))
                })?;
            for (handler_index, handler) in handlers.iter().enumerate() {
                let hash = command_hook_hash(&event_key, group, handler)?;
                let key = format!("{source_path}:{event_key}:{group_index}:{handler_index}");
                states.push(format!(
                    "{}={{trusted_hash={},enabled=true}}",
                    toml_string(&key),
                    toml_string(&hash)
                ));
                for plugin_id in [RELAY_PLUGIN_ID, RELAY_SOURCE_PLUGIN_ID] {
                    let key = format!(
                        "{plugin_id}:hooks/hooks.json:{event_key}:{group_index}:{handler_index}"
                    );
                    states.push(format!("{}={{enabled=false}}", toml_string(&key)));
                }
            }
        }
    }
    Ok(format!("hooks.state={{{}}}", states.join(",")))
}

fn hook_event_key(event: &str) -> String {
    let mut normalized = String::with_capacity(event.len() + 2);
    for (index, character) in event.chars().enumerate() {
        if character.is_ascii_uppercase() {
            if index > 0 {
                normalized.push('_');
            }
            normalized.push(character.to_ascii_lowercase());
        } else {
            normalized.push(character);
        }
    }
    normalized
}

pub(crate) fn command_hook_hash(
    event_key: &str,
    group: &serde_json::Map<String, Value>,
    handler: &Value,
) -> Result<String, CliError> {
    use sha2::{Digest, Sha256};

    let handler = handler.as_object().ok_or_else(|| {
        CliError::Launch(format!(
            "generated Codex {event_key} command hook was malformed"
        ))
    })?;
    if handler.get("type").and_then(Value::as_str) != Some("command") {
        return Err(CliError::Launch(format!(
            "generated Codex {event_key} hook was not a command"
        )));
    }
    let command = handler
        .get(if cfg!(windows) {
            "commandWindows"
        } else {
            "command"
        })
        .or_else(|| handler.get("command"))
        .and_then(Value::as_str)
        .ok_or_else(|| {
            CliError::Launch(format!(
                "generated Codex {event_key} hook command was missing"
            ))
        })?;
    // Codex normalizes teardown hooks to a 1-second default and a 3-second cap before hashing.
    let teardown = matches!(event_key, "session_end" | "interrupt");
    let configured = handler.get("timeout").and_then(Value::as_u64);
    let timeout = if teardown {
        configured.unwrap_or(1).clamp(1, 3)
    } else {
        configured.unwrap_or(600).max(1)
    };
    let mut normalized_handler = serde_json::Map::new();
    normalized_handler.insert("type".into(), Value::String("command".into()));
    normalized_handler.insert("command".into(), Value::String(command.into()));
    normalized_handler.insert("timeout".into(), Value::Number(timeout.into()));
    normalized_handler.insert("async".into(), Value::Bool(false));
    if let Some(status) = handler.get("statusMessage").and_then(Value::as_str) {
        normalized_handler.insert("statusMessage".into(), Value::String(status.into()));
    }
    let mut identity = serde_json::Map::new();
    identity.insert("event_name".into(), Value::String(event_key.into()));
    if let Some(matcher) = group.get("matcher").and_then(Value::as_str) {
        identity.insert("matcher".into(), Value::String(matcher.into()));
    }
    identity.insert(
        "hooks".into(),
        Value::Array(vec![Value::Object(normalized_handler)]),
    );
    let bytes = serde_json::to_vec(&canonical_json(Value::Object(identity)))
        .map_err(|error| CliError::Launch(format!("failed to hash Codex hook: {error}")))?;
    let digest = Sha256::digest(bytes);
    Ok(format!(
        "sha256:{}",
        digest
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    ))
}

fn canonical_json(value: Value) -> Value {
    match value {
        Value::Object(object) => {
            let mut entries = object.into_iter().collect::<Vec<_>>();
            entries.sort_by(|left, right| left.0.cmp(&right.0));
            Value::Object(
                entries
                    .into_iter()
                    .map(|(key, value)| (key, canonical_json(value)))
                    .collect(),
            )
        }
        Value::Array(values) => Value::Array(values.into_iter().map(canonical_json).collect()),
        other => other,
    }
}

fn gateway_provider_config(gateway_url: &str) -> String {
    format!(
        "model_providers.nemo-relay-openai={{name=\"NeMo Relay OpenAI\",base_url={},wire_api=\"responses\",requires_openai_auth=true,supports_websockets=false,env_http_headers={{{}={}}}}}",
        toml_string(&super::versioned_gateway_url(gateway_url)),
        toml_string(crate::provider_auth::TRANSPARENT_PROXY_CREDENTIAL_HEADER),
        toml_string(crate::provider_auth::TRANSPARENT_PROXY_CREDENTIAL_ENV),
    )
}

pub(crate) fn hook_groups_toml(value: &Value) -> String {
    let mut groups = Vec::new();
    for group in value.as_array().into_iter().flatten() {
        let matcher = group
            .get("matcher")
            .and_then(Value::as_str)
            .map(|matcher| format!("matcher={},", toml_string(matcher)))
            .unwrap_or_default();
        let command = group["hooks"][0]["command"].as_str().unwrap_or_default();
        let timeout = group["hooks"][0]["timeout"]
            .as_u64()
            .unwrap_or(crate::hooks::HOOK_FORWARD_TIMEOUT.as_secs());
        groups.push(format!(
            "{{{matcher}hooks=[{{type=\"command\",command={},timeout={timeout}}}]}}",
            toml_string(command),
        ));
    }
    format!("[{}]", groups.join(","))
}

pub(crate) fn toml_string(value: &str) -> String {
    let escaped = value.replace('\\', "\\\\").replace('"', "\\\"");
    format!("\"{escaped}\"")
}

fn transparent_hook_executable() -> PathBuf {
    std::env::current_exe()
        .map(|path| path.canonicalize().unwrap_or(path))
        .map(crate::agents::portable_executable_path)
        .unwrap_or_else(|_| PathBuf::from("nemo-relay"))
}

fn temp_dir(prefix: &str) -> Result<PathBuf, CliError> {
    let path = std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4()));
    crate::filesystem::create_private_dir(&path)?;
    Ok(path)
}
