// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::test_support::CwdTestScope as CwdScope;
use std::ffi::OsString;

// Tests that exercise the global-config write path clear `$XDG_CONFIG_HOME`
// because CI runners commonly set it to a real `/home/runner/.config` path.
struct XdgScope {
    _guard: std::sync::MutexGuard<'static, ()>,
    prev: Option<std::ffi::OsString>,
}

impl XdgScope {
    fn cleared() -> Self {
        let guard = crate::test_support::ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let prev = std::env::var_os("XDG_CONFIG_HOME");
        unsafe {
            std::env::remove_var("XDG_CONFIG_HOME");
        }
        Self {
            _guard: guard,
            prev,
        }
    }
}

impl Drop for XdgScope {
    fn drop(&mut self) {
        unsafe {
            match self.prev.take() {
                Some(value) => std::env::set_var("XDG_CONFIG_HOME", value),
                None => std::env::remove_var("XDG_CONFIG_HOME"),
            }
        }
    }
}

struct EnvScope {
    _guard: std::sync::MutexGuard<'static, ()>,
    values: Vec<(&'static str, Option<OsString>)>,
}

impl EnvScope {
    fn set(values: &[(&'static str, Option<&std::ffi::OsStr>)]) -> Self {
        let guard = crate::test_support::ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let previous = values
            .iter()
            .map(|(key, _)| (*key, std::env::var_os(key)))
            .collect::<Vec<_>>();
        for (key, value) in values {
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
        Self {
            _guard: guard,
            values: previous,
        }
    }
}

impl Drop for EnvScope {
    fn drop(&mut self) {
        for (key, value) in self.values.drain(..) {
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

// This stub-binary test specifically verifies Unix executable-bit handling. Platform-neutral
// PATH/PATHEXT resolution and Windows command-shim execution have separate focused coverage.
#[cfg(unix)]
#[test]
fn detect_installed_agents_finds_binaries_on_path() {
    use std::os::unix::fs::PermissionsExt;
    let temp = tempfile::tempdir().unwrap();
    // Drop stub binaries for both supported agents.
    for exec in ["claude", "codex"] {
        let path = temp.path().join(exec);
        std::fs::write(&path, "#!/bin/sh\nexit 0\n").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    // Use the pure-function variant that takes PATH as an arg instead of mutating the global
    // env var. Tests run in parallel by default; touching `std::env::set_var("PATH", ...)` would
    // race with every other test that reads the environment.
    let detected = detect_installed_agents_in(Some(temp.path().as_os_str()));
    assert!(detected.contains(&CodingAgent::ClaudeCode));
    assert!(detected.contains(&CodingAgent::Codex));
}

#[test]
fn detect_installed_agents_handles_missing_path() {
    assert!(detect_installed_agents_in(None).is_empty());
}

#[test]
fn save_config_creates_user_file_with_selected_agents() {
    let _xdg = XdgScope::cleared();
    let home = tempfile::tempdir().unwrap();
    let path = user_config_path(home.path());
    let mut doc = parse_config(None).unwrap();
    apply_answers(
        &mut doc,
        &SetupAnswers {
            agents: vec![CodingAgent::ClaudeCode, CodingAgent::Codex],
        },
        None,
    );

    save_config(&path, None, &doc).unwrap();

    assert_eq!(path, home.path().join(".config/nemo-relay/config.toml"));
    let saved = std::fs::read_to_string(path).unwrap();
    assert_eq!(saved, "[agents.claude]\n\n[agents.codex]\n");
}

#[test]
fn save_config_creates_an_empty_user_file_with_no_selection() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("config.toml");
    let mut doc = parse_config(None).unwrap();
    apply_answers(&mut doc, &SetupAnswers { agents: vec![] }, None);

    save_config(&path, None, &doc).unwrap();

    assert_eq!(std::fs::read_to_string(path).unwrap(), "");
}

#[test]
fn user_config_path_prefers_xdg_when_set() {
    let xdg = tempfile::tempdir().unwrap();
    let home = tempfile::tempdir().unwrap();
    let _env = EnvScope::set(&[("XDG_CONFIG_HOME", Some(xdg.path().as_os_str()))]);

    assert_eq!(user_config_dir(home.path()), xdg.path().join("nemo-relay"));
    assert_eq!(
        user_config_path(home.path()),
        xdg.path().join("nemo-relay/config.toml")
    );
}

#[test]
fn user_config_dir_ignores_empty_or_relative_xdg_config_home() {
    // XDG Base Directory spec: an empty value means unset, and relative paths are ignored.
    // HOME is left as is so tests that read it without the env lock are unaffected.
    let home = tempfile::tempdir().unwrap();
    for value in ["", "relative/config"] {
        let _env = EnvScope::set(&[("XDG_CONFIG_HOME", Some(std::ffi::OsStr::new(value)))]);
        let process_home = std::env::var_os("HOME")
            .or_else(|| std::env::var_os("USERPROFILE"))
            .map(|home| PathBuf::from(home).join(".config/nemo-relay"));

        assert_eq!(
            user_config_dir(home.path()),
            home.path().join(".config").join("nemo-relay"),
            "{value:?}"
        );
        assert_eq!(
            nemo_relay_plugin_host::user_config_dir(),
            process_home,
            "{value:?}"
        );
    }
}

#[test]
fn read_agents_from_doc_ignores_unknown_agents() {
    let doc: DocumentMut = r#"
[agents.claude]
command = "claude"

[agents.codex]
command = "codex"

[agents.unknown]
command = "custom"
"#
    .parse()
    .unwrap();
    let agents = read_agents_from_doc(&doc);
    assert_eq!(agents, vec![CodingAgent::ClaudeCode, CodingAgent::Codex]);
}

#[test]
fn read_agents_from_doc_recognizes_every_supported_agent() {
    let doc: DocumentMut = r#"
[agents.claude]
command = "claude"

[agents.codex]
command = "codex"

[agents.pi]
command = "pi"
"#
    .parse()
    .unwrap();
    assert_eq!(
        read_agents_from_doc(&doc),
        vec![CodingAgent::ClaudeCode, CodingAgent::Codex, CodingAgent::Pi]
    );
}

#[test]
fn saving_preselected_agents_keeps_preset_metadata_and_commands() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("config.toml");
    let raw = r#"preset = "team"

[presets.team]

[agents]
preset = "team"

[agents.presets.team.codex]
# Keep the deployment's launcher command.
command = "agents-team-codex"

[agents.codex]
preset = "team"

[agents.claude]
command = "my-claude --custom"

[agents.pi]
command = "my-pi"

[agents.future]
command = "future"

[upstream]
openai_base_url = "https://example.test"
"#;
    std::fs::write(&path, raw).unwrap();

    for agent_hint in [None, Some(CodingAgent::Codex)] {
        let original = read_config(&path).unwrap();
        let mut doc = parse_config(original.as_deref()).unwrap();
        let agents = match agent_hint {
            Some(agent) => vec![agent],
            None => read_agents_from_doc(&doc),
        };
        apply_answers(&mut doc, &SetupAnswers { agents }, agent_hint);
        save_config(&path, original.as_deref(), &doc).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), raw);
    }
}

#[test]
fn unscoped_setup_removes_only_deselected_supported_agents() {
    let raw = r#"
[agents]
preset = "team"

[agents.presets.team.codex]
command = "team-codex"

[agents.claude]
command = "my-claude"

[agents.future]
command = "future"
"#;
    for agents in [vec![CodingAgent::Codex], vec![]] {
        let mut doc = parse_config(Some(raw)).unwrap();
        apply_answers(
            &mut doc,
            &SetupAnswers {
                agents: agents.clone(),
            },
            None,
        );

        let saved = parse_config(Some(&doc.to_string())).unwrap();
        assert_eq!(read_agents_from_doc(&saved), agents);
        assert_eq!(saved["agents"]["preset"].as_str(), Some("team"));
        assert_eq!(
            saved["agents"]["presets"]["team"]["codex"]["command"].as_str(),
            Some("team-codex")
        );
        assert_eq!(
            saved["agents"]["future"]["command"].as_str(),
            Some("future")
        );
        if let Some(codex) = saved["agents"].get("codex") {
            assert!(codex.as_table_like().unwrap().is_empty());
        }
    }
}

#[test]
fn scoped_setup_preserves_inline_and_dotted_agent_tables() {
    for raw in [
        "agents = { codex = { preset = 'team' }, preset = 'team' }",
        "agents.codex.preset = 'team'\nagents.preset = 'team'\n",
    ] {
        let mut doc = parse_config(Some(raw)).unwrap();
        assert_eq!(read_agents_from_doc(&doc), vec![CodingAgent::Codex]);

        apply_answers(
            &mut doc,
            &SetupAnswers {
                agents: vec![CodingAgent::ClaudeCode],
            },
            Some(CodingAgent::ClaudeCode),
        );
        // Reparse the saved representation to check inline and dotted keys round-trip.
        let saved: toml::Value = toml::from_str(&doc.to_string()).unwrap();
        assert_eq!(saved["agents"]["preset"].as_str(), Some("team"));
        assert_eq!(saved["agents"]["codex"]["preset"].as_str(), Some("team"));
        assert!(saved["agents"]["claude"].as_table().unwrap().is_empty());
    }
}

#[test]
fn setup_repairs_non_table_agents_and_removes_legacy_plugins() {
    let raw = "agents = 'not-a-table'\n\n[plugins]\nconfig = { version = 1, components = [] }";
    let mut doc = parse_config(Some(raw)).unwrap();
    apply_answers(
        &mut doc,
        &SetupAnswers {
            agents: vec![CodingAgent::Codex],
        },
        Some(CodingAgent::Codex),
    );

    assert_eq!(read_agents_from_doc(&doc), vec![CodingAgent::Codex]);
    assert!(!doc.contains_key("plugins"));
}

#[test]
fn save_config_refuses_to_overwrite_edits_made_during_setup() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("config.toml");
    let raw = "[agents.codex]\n";
    std::fs::write(&path, raw).unwrap();
    let doc = parse_config(Some(raw)).unwrap();

    let edited = "[agents.codex]\ncommand = 'my-codex'\n";
    std::fs::write(&path, edited).unwrap();
    let error = save_config(&path, Some(raw), &doc).unwrap_err();
    assert!(error.to_string().contains("changed during setup"));
    assert_eq!(std::fs::read_to_string(path).unwrap(), edited);
}

#[test]
fn parse_config_rejects_invalid_toml() {
    let error = parse_config(Some("[agents.codex\n")).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("could not parse existing config")
    );
}

#[test]
fn reset_removes_whole_user_config_or_one_agent() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::set(&[
        ("HOME", Some(temp.path().as_os_str())),
        ("USERPROFILE", None),
        ("XDG_CONFIG_HOME", None),
    ]);
    let config_dir = temp.path().join(".config/nemo-relay");
    std::fs::create_dir_all(&config_dir).unwrap();
    let path = config_dir.join("config.toml");
    std::fs::write(
        &path,
        r#"
[agents.claude]
command = "claude"

[agents.codex]
command = "codex"
"#,
    )
    .unwrap();

    reset(Some(CodingAgent::ClaudeCode)).unwrap();

    let scoped = std::fs::read_to_string(&path).unwrap();
    assert!(!scoped.contains("[agents.claude]"));
    assert!(scoped.contains("[agents.codex]"));

    reset(None).unwrap();

    assert!(!path.exists());
}

#[test]
fn reset_removes_empty_agents_table_when_last_agent_is_removed() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::set(&[
        ("HOME", Some(temp.path().as_os_str())),
        ("USERPROFILE", None),
        ("XDG_CONFIG_HOME", None),
    ]);
    let config_dir = temp.path().join(".config/nemo-relay");
    std::fs::create_dir_all(&config_dir).unwrap();
    let path = config_dir.join("config.toml");
    std::fs::write(&path, "[agents.codex]\ncommand = \"codex\"\n").unwrap();

    reset(Some(CodingAgent::Codex)).unwrap();

    let contents = std::fs::read_to_string(&path).unwrap();
    assert!(!contents.contains("[agents]"));
    assert!(!contents.contains("[agents.codex]"));
}

#[test]
fn reset_noops_when_user_config_is_missing() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::set(&[
        ("HOME", Some(temp.path().as_os_str())),
        ("USERPROFILE", None),
        ("XDG_CONFIG_HOME", None),
    ]);

    reset(None).unwrap();
    reset(Some(CodingAgent::Codex)).unwrap();
}

#[test]
fn reset_reports_missing_or_malformed_agent_blocks_without_rewriting() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::set(&[
        ("HOME", Some(temp.path().as_os_str())),
        ("USERPROFILE", None),
        ("XDG_CONFIG_HOME", None),
    ]);
    let config_dir = temp.path().join(".config/nemo-relay");
    std::fs::create_dir_all(&config_dir).unwrap();
    let path = config_dir.join("config.toml");
    std::fs::write(&path, "agents = \"not-a-table\"\n").unwrap();

    reset(Some(CodingAgent::Codex)).unwrap();

    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        "agents = \"not-a-table\"\n"
    );

    std::fs::write(&path, "not valid toml = [\n").unwrap();
    let error = reset(Some(CodingAgent::Codex)).unwrap_err().to_string();
    assert!(
        error.contains("could not parse existing config"),
        "error was: {error}"
    );
}

#[test]
fn reset_removes_user_config_and_leaves_project_file_untouched() {
    let temp = tempfile::tempdir().unwrap();
    let project = temp.path().join("project");
    let home = temp.path().join("home");
    let xdg = temp.path().join("xdg");
    std::fs::create_dir_all(&project).unwrap();
    std::fs::create_dir_all(&home).unwrap();
    let _cwd = CwdScope::enter(&project);
    let _env = EnvScope::set(&[
        ("HOME", Some(home.as_os_str())),
        ("USERPROFILE", Some(home.as_os_str())),
        ("XDG_CONFIG_HOME", Some(xdg.as_os_str())),
    ]);

    let project_path = project.join(".nemo-relay/config.toml");
    let user_path = user_config_dir(&home).join("config.toml");
    std::fs::create_dir_all(project_path.parent().unwrap()).unwrap();
    std::fs::create_dir_all(user_path.parent().unwrap()).unwrap();
    std::fs::write(&project_path, "[agents.codex]\ncommand = \"codex\"\n").unwrap();
    std::fs::write(&user_path, "[agents.codex]\ncommand = \"codex\"\n").unwrap();

    reset(None).unwrap();
    assert!(project_path.exists());
    assert!(!user_path.exists());
}

#[test]
fn plugins_edit_command_targets_user_scope() {
    use crate::plugins::config_io::{TargetScope, target_scope};

    let command = plugins_edit_command(None);
    assert_eq!(target_scope(&command.scope).unwrap(), TargetScope::User);
}

#[test]
fn plugins_edit_command_preserves_explicit_plugin_path() {
    let path = PathBuf::from("/managed/plugins.toml");

    let command = plugins_edit_command(Some(path.clone()));
    assert_eq!(command.explicit_path, Some(path));
    assert_eq!(command.scope, crate::plugins::ConfigurationScope::User);
}

#[test]
fn plugins_resume_command_targets_user_config() {
    assert_eq!(plugins_resume_command(None), "nemo-relay plugins edit");
}

#[test]
fn plugins_resume_command_preserves_explicit_plugin_path() {
    let path = PathBuf::from("/managed/plugin configs/plugins.toml");
    #[cfg(windows)]
    let expected = concat!(
        "nemo-relay --plugin-config-path ",
        "\"/managed/plugin configs/plugins.toml\" plugins edit"
    );
    #[cfg(not(windows))]
    let expected = concat!(
        "nemo-relay --plugin-config-path ",
        "'/managed/plugin configs/plugins.toml' plugins edit"
    );

    assert_eq!(plugins_resume_command(Some(&path)), expected);
}

#[test]
fn plugin_prompt_interruption_recognizes_cancel_inputs() {
    for kind in [
        std::io::ErrorKind::Interrupted,
        std::io::ErrorKind::UnexpectedEof,
    ] {
        let error = dialoguer::Error::IO(std::io::Error::from(kind));
        assert!(plugin_prompt_was_interrupted(&error));
    }

    let error = dialoguer::Error::IO(std::io::Error::other("boom"));
    assert!(!plugin_prompt_was_interrupted(&error));
}

#[test]
fn user_config_paths_use_native_separators() {
    let home = tempfile::tempdir().unwrap();
    let _env = EnvScope::set(&[
        ("XDG_CONFIG_HOME", None),
        ("HOME", Some(home.path().as_os_str())),
        ("USERPROFILE", None),
    ]);
    let expected = home.path().join(".config").join("nemo-relay");
    let actual = nemo_relay_plugin_host::user_config_dir().unwrap();
    // Path equality normalizes separators on Windows; compare the actual stored spelling.
    assert_eq!(actual.as_os_str(), expected.as_os_str());
    for name in ["config.toml", "plugins.toml"] {
        assert_eq!(
            actual.join(name).as_os_str(),
            expected.join(name).as_os_str()
        );
    }
}

#[test]
fn non_tty_setup_reports_resolved_config_path() {
    let xdg = tempfile::tempdir().unwrap();
    let _env = EnvScope::set(&[("XDG_CONFIG_HOME", Some(xdg.path().as_os_str()))]);
    let error = super::prompt::ensure_tty_with(false)
        .unwrap_err()
        .to_string();
    let expected = xdg.path().join("nemo-relay").join("config.toml");
    assert!(error.contains(&expected.display().to_string()), "{error}");
    assert!(!error.contains("$XDG_CONFIG_HOME"), "{error}");
    assert!(super::prompt::ensure_tty_with(true).is_ok());
}
