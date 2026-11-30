// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

fn source(issuer: &str) -> OidcSource {
    OidcSource::new(issuer, "relay", Some("openid offline_access inference"))
}

fn config(openai: Option<OidcSource>, anthropic: Option<OidcSource>) -> GatewayConfig {
    GatewayConfig {
        openai_oidc: openai,
        anthropic_oidc: anthropic,
        ..Default::default()
    }
}

fn args(provider: Option<ProviderArg>) -> ProviderArgs {
    ProviderArgs {
        provider,
        ..Default::default()
    }
}

#[test]
fn login_uses_the_configured_sign_in_section() {
    let configured = source("https://openai-issuer.example");

    let selected =
        select_source(args(None), || Ok(config(Some(configured.clone()), None))).unwrap();

    assert_eq!(selected, configured);
}

#[test]
fn login_works_with_only_an_anthropic_sign_in() {
    let configured = source("https://anthropic-issuer.example");

    let selected =
        select_source(args(None), || Ok(config(None, Some(configured.clone())))).unwrap();

    assert_eq!(selected, configured);
}

#[test]
fn two_different_sign_ins_need_an_explicit_provider() {
    let load = || {
        Ok(config(
            Some(source("https://openai-issuer.example")),
            Some(source("https://anthropic-issuer.example")),
        ))
    };

    let error = select_source(args(None), load).unwrap_err().to_string();
    assert!(error.contains("--provider"), "{error}");

    let selected = select_source(args(Some(ProviderArg::Anthropic)), load).unwrap();
    assert_eq!(selected.issuer, "https://anthropic-issuer.example");
}

#[test]
fn a_missing_section_names_what_to_configure() {
    let error = select_source(args(Some(ProviderArg::Openai)), || Ok(config(None, None)))
        .unwrap_err()
        .to_string();

    assert!(error.contains("[upstream.openai_oidc]"), "{error}");
}

#[test]
fn explicit_flags_skip_the_configuration() {
    let selected = select_source(
        ProviderArgs {
            issuer: Some("https://issuer.example/".into()),
            client_id: Some("relay".into()),
            ..Default::default()
        },
        || panic!("the configuration must not be read"),
    )
    .unwrap();

    assert_eq!(selected.issuer, "https://issuer.example");
    assert_eq!(selected.scope, "openid offline_access");
}

#[test]
fn login_reads_the_file_named_by_the_global_config_flag() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("team.toml");
    std::fs::write(
        &path,
        "[upstream.anthropic_oidc]\nissuer = \"https://team-issuer.example\"\nclient_id = \"team\"\n",
    )
    .unwrap();
    let server = ServerArgs {
        config: Some(path),
        ..Default::default()
    };

    let selected = select_source(args(None), || configured(&server)).unwrap();

    assert_eq!(selected.issuer, "https://team-issuer.example");
    assert_eq!(selected.client_id, "team");
}

#[test]
fn login_reads_a_nested_preset_from_the_global_config_file() {
    let _scope = crate::test_support::CwdTestScope::locked();
    let dir = tempfile::tempdir().unwrap();
    let previous_system =
        crate::configuration::set_test_system_config_dir(Some(dir.path().join("system")));
    let path = dir.path().join("team.toml");
    std::fs::write(
        &path,
        "[upstream]\npreset = 'team'\n[presets.team.upstream.anthropic_oidc]\nissuer = 'https://team-issuer.example'\nclient_id = 'team'\n",
    )
    .unwrap();
    let server = ServerArgs {
        config: Some(path),
        ..Default::default()
    };
    let selected = select_source(args(None), || configured(&server)).unwrap();
    assert_eq!(selected.issuer, "https://team-issuer.example");
    assert_eq!(selected.client_id, "team");
    crate::configuration::set_test_system_config_dir(previous_system);
}

#[test]
fn a_sign_in_section_needs_an_issuer_and_a_client_id() {
    let parse = |text: &str| toml::from_str::<OidcSource>(text).map_err(|e| e.to_string());

    let error = parse("client_id = \"relay\"").unwrap_err();
    assert!(error.contains("issuer"), "{error}");
    let error = parse("issuer = \"https://issuer.example\"").unwrap_err();
    assert!(error.contains("client_id"), "{error}");
    let section = parse("issuer = \"https://issuer.example\"\nclient_id = \"relay\"").unwrap();
    assert_eq!(section.scope, "openid offline_access");
}

#[test]
fn logout_names_the_token_that_stays_valid_when_the_issuer_revokes_only_one() {
    use crate::oidc::{Logout, Revocation};
    let selected = source("https://issuer.example");
    let access_only = logout_message(
        &selected,
        &Logout::Removed(Revocation::AccessTokenOnly("invalid_request".into())),
    );
    assert_eq!(
        access_only,
        "Removed the sign-in for https://issuer.example with client \"relay\" and scope \"openid offline_access inference\". https://issuer.example revoked the access token but not the refresh token (invalid_request), so the refresh token stays valid until it expires."
    );
    let refresh_only = logout_message(
        &selected,
        &Logout::Removed(Revocation::RefreshTokenOnly(
            "unsupported_token_type".into(),
        )),
    );
    assert!(
        refresh_only.contains("so the access token stays valid until it expires"),
        "{refresh_only}"
    );
}

#[test]
fn scope_overrides_warn_only_when_the_configured_scope_changes() {
    let configured = OidcSource::new("https://issuer.example", "relay", None);
    for scope_override in [None, Some("openid offline_access"), Some("openid")] {
        let mut warnings = Vec::new();
        let selected = select_source_with_warning(
            ProviderArgs {
                scope: scope_override.map(str::to_owned),
                ..Default::default()
            },
            || Ok(config(Some(configured.clone()), None)),
            |warning| warnings.push(warning.to_owned()),
        )
        .unwrap();

        assert_eq!(selected.issuer, configured.issuer);
        assert_eq!(selected.client_id, configured.client_id);
        assert_eq!(selected.scope, scope_override.unwrap_or(&configured.scope));
        if scope_override == Some("openid") {
            assert_eq!(
                warnings,
                [
                    "--scope \"openid\" differs from configured scope \"openid offline_access\". The gateway, doctor, and auth commands without --scope use the configured scope. Use --scope \"openid\" with auth token and auth logout to select this sign-in."
                ]
            );
        } else {
            assert!(warnings.is_empty(), "{warnings:?}");
        }
    }
}

#[test]
fn explicit_source_flags_do_not_compare_scopes_with_configuration() {
    let selected = select_source_with_warning(
        ProviderArgs {
            issuer: Some("https://issuer.example".into()),
            client_id: Some("relay".into()),
            scope: Some("openid".into()),
            ..Default::default()
        },
        || panic!("explicit source flags must not read the configuration"),
        |_| panic!("explicit source flags have no configured scope to compare"),
    )
    .unwrap();

    assert_eq!(selected.scope, "openid");
}

#[test]
fn logout_messages_identify_the_selected_client_and_scope() {
    use crate::oidc::{Logout, Revocation};
    let selected = OidcSource::new("https://issuer.example", "relay", Some("openid"));
    for outcome in [
        Logout::NotSignedIn,
        Logout::Removed(Revocation::Revoked),
        Logout::Removed(Revocation::RefreshTokenOnly("invalid_request".into())),
        Logout::Removed(Revocation::AccessTokenOnly("invalid_request".into())),
        Logout::Removed(Revocation::NotOffered),
        Logout::Removed(Revocation::Failed("unavailable".into())),
    ] {
        let message = logout_message(&selected, &outcome);
        assert!(
            message.contains("https://issuer.example with client \"relay\" and scope \"openid\""),
            "{message}"
        );
        if matches!(outcome, Logout::NotSignedIn) {
            assert!(
                message.contains("Use the same --scope value used for login."),
                "{message}"
            );
        }
    }
}
