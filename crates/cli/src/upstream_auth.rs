// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Upstream credentials, shared by personal gateways and daemon dispatchers.

use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use http::{HeaderMap, HeaderName, HeaderValue, header::AUTHORIZATION};
use serde::{Deserialize, Serialize};
use tokio::io::AsyncReadExt;
use tokio::sync::{Mutex, watch};
use tokio::time::Instant;

use crate::configuration::GatewayConfig;
use crate::error::CliError;

const MAX_TOKEN_BYTES: u64 = 16 * 1024;

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ApiKeyHelper {
    pub(crate) command: String,
    #[serde(default)]
    pub(crate) args: Vec<String>,
    #[serde(default = "default_timeout_ms")]
    pub(crate) timeout_ms: u64,
    /// Zero, the default, runs the helper for every request.
    #[serde(default)]
    pub(crate) cache_ttl_ms: u64,
    /// Absent means the provider's standard scheme (OpenAI bearer, Anthropic x-api-key).
    #[serde(default)]
    pub(crate) auth_scheme: Option<AuthScheme>,
    /// Runtime copies share this cache. Serialized configuration never includes it.
    #[serde(skip)]
    pub(crate) cache: Arc<Mutex<Option<HelperCache>>>,
}

// Arguments may contain secrets. Never render them in Debug-derived config diagnostics.
impl std::fmt::Debug for ApiKeyHelper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ApiKeyHelper { configured: true }")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum AuthScheme {
    Bearer,
    ApiKey,
}

fn default_timeout_ms() -> u64 {
    10_000
}

pub(crate) fn validate_config(config: &GatewayConfig) -> Result<(), CliError> {
    for (provider, base_url, key, header, helper, oidc) in [
        (
            "openai",
            &config.openai_base_url,
            &config.openai_api_key,
            &config.openai_auth_header,
            &config.openai_api_key_helper,
            &config.openai_oidc,
        ),
        (
            "anthropic",
            &config.anthropic_base_url,
            &config.anthropic_api_key,
            &config.anthropic_auth_header,
            &config.anthropic_api_key_helper,
            &config.anthropic_oidc,
        ),
    ] {
        if reqwest::Url::parse(base_url).is_ok_and(|url| crate::configuration::remote_http(&url))
            && (key.is_some() || header.is_some() || helper.is_some() || oidc.is_some())
        {
            return Err(CliError::Config(format!(
                "upstream.{provider}: remote HTTP model upstreams cannot configure api_key, auth_header, or api_key_helper, or oidc"
            )));
        }
        if usize::from(key.is_some())
            + usize::from(header.is_some())
            + usize::from(helper.is_some())
            + usize::from(oidc.is_some())
            > 1
        {
            return Err(CliError::Config(format!(
                "upstream.{provider}: api_key, auth_header, api_key_helper, and oidc are mutually exclusive"
            )));
        }
        if let Some(oidc) = oidc {
            oidc.validate(&format!("upstream.{provider}_oidc"))?;
        }
        if let Some(helper) = helper {
            if helper.command.trim().is_empty() || helper.timeout_ms == 0 {
                return Err(CliError::Config(format!(
                    "upstream.{provider}_api_key_helper requires a nonempty command and positive timeout_ms"
                )));
            }
            if provider == "openai" && matches!(helper.auth_scheme, Some(AuthScheme::ApiKey)) {
                return Err(CliError::Config(
                    "OpenAI API key helpers require bearer authentication".into(),
                ));
            }
            if Instant::now()
                .checked_add(Duration::from_millis(helper.cache_ttl_ms))
                .is_none()
            {
                return Err(CliError::Config(format!(
                    "upstream.{provider}_api_key_helper cache_ttl_ms is too large"
                )));
            }
        }
    }
    Ok(())
}

pub(crate) fn warn_ignored_environment(config: &GatewayConfig) {
    for (enabled, names) in [
        (
            mints_credential(config, false),
            &["OPENAI_API_KEY", "NEMO_RELAY_OPENAI_AUTH_HEADER"][..],
        ),
        (
            mints_credential(config, true),
            &[
                "ANTHROPIC_API_KEY",
                "ANTHROPIC_AUTH_TOKEN",
                "NEMO_RELAY_ANTHROPIC_AUTH_HEADER",
            ][..],
        ),
    ] {
        if enabled {
            for name in names {
                if std::env::var_os(name).is_some() {
                    log::warn!(
                        target: "nemo_relay.configuration",
                        event = "provider_environment_auth_ignored",
                        environment_variable = *name,
                        reason = "relay_credential_configured";
                        "Provider environment credential ignored because Relay supplies this provider's credential"
                    );
                }
            }
        }
    }
}

pub(crate) fn helper(config: &GatewayConfig, anthropic: bool) -> Option<&ApiKeyHelper> {
    if anthropic {
        config.anthropic_api_key_helper.as_ref()
    } else {
        config.openai_api_key_helper.as_ref()
    }
}

/// The OpenID Connect sign-in configured for a provider.
pub(crate) fn oidc(config: &GatewayConfig, anthropic: bool) -> Option<&crate::oidc::OidcSource> {
    if anthropic {
        config.anthropic_oidc.as_ref()
    } else {
        config.openai_oidc.as_ref()
    }
}

/// Explain a discarded OIDC configuration without retaining its credential source.
pub(crate) fn ignored_oidc_warning(config: &GatewayConfig, anthropic: bool) -> Option<String> {
    let (ignored, provider, environment) = if anthropic {
        (
            config.anthropic_oidc_ignored,
            "anthropic",
            "NEMO_RELAY_ANTHROPIC_BASE_URL",
        )
    } else {
        (
            config.openai_oidc_ignored,
            "openai",
            "NEMO_RELAY_OPENAI_BASE_URL",
        )
    };
    (ignored && oidc(config, anthropic).is_none()).then(|| {
        format!(
            "[upstream.{provider}_oidc] was ignored because {environment} overrides the configured base URL; unset {environment} to use the configured sign-in"
        )
    })
}

/// Whether Relay obtains this provider's credential per request (a helper or a sign-in), which
/// replaces the caller's credential and must never follow redirects or be retried elsewhere.
pub(crate) fn mints_credential(config: &GatewayConfig, anthropic: bool) -> bool {
    helper(config, anthropic).is_some() || oidc(config, anthropic).is_some()
}

pub(crate) fn has_replacement(config: &GatewayConfig, anthropic: bool) -> bool {
    if oidc(config, anthropic).is_some() {
        return true;
    }
    if anthropic {
        config.anthropic_api_key_helper.is_some()
            || config.anthropic_api_key.is_some()
            || config.anthropic_auth_header.is_some()
    } else {
        config.openai_api_key_helper.is_some()
            || config.openai_api_key.is_some()
            || config.openai_auth_header.is_some()
    }
}

/// Enforce credential-free forwarding against the final HTTP model destination.
/// Returns false for HTTPS/loopback so their existing authentication policy still applies.
pub(crate) fn prepare_http_model_request(
    headers: &mut HeaderMap,
    destination: &reqwest::Url,
    config: &GatewayConfig,
) -> Result<bool, CliError> {
    if !crate::configuration::remote_http(destination) {
        return Ok(false);
    }
    if headers.contains_key(http::header::UPGRADE) {
        return Err(CliError::Config(
            "remote HTTP model upstreams do not support HTTP Upgrade".into(),
        ));
    }
    let configured = [
        &config.openai_base_url,
        &config.anthropic_base_url,
        &config.gemini_base_url,
    ]
    .iter()
    .any(|base| reqwest::Url::parse(base).is_ok_and(|base| base.origin() == destination.origin()));
    if !configured
        || !config.insecure_http_model_hosts.allows(destination)
        || !destination.username().is_empty()
        || destination.password().is_some()
        || destination.fragment().is_some()
    {
        return Err(CliError::UpstreamTransport(
            crate::daemon::common::transport::TransportError::UntrustedHttpModelDestination,
        ));
    }
    validate_config(config)?;
    // Preserve Connection nominations before the positive allowlist removes Connection itself.
    crate::daemon::common::transport::strip_hop_by_hop_headers(headers)
        .map_err(CliError::UpstreamTransport)?;
    retain_http_model_forward_headers(headers);
    Ok(true)
}

/// Remove a credential sent as a query parameter, such as Gemini's `key`, from a credential-free
/// HTTP model request. Other query parameters are kept.
// Query-string credentials the Gemini API accepts: an API key as `key` or `$key`, and an OAuth token
// as `access_token` or `oauth_token` (the API's discovery document and Google system parameters).
pub(crate) const QUERY_CREDENTIALS: [&str; 4] = ["key", "$key", "access_token", "oauth_token"];

pub(crate) fn has_query_credential(url: &reqwest::Url) -> bool {
    url.query_pairs()
        .any(|(name, _)| QUERY_CREDENTIALS.contains(&name.as_ref()))
}

// Removes every query-string API key. Names are compared after decoding, so `%24key` is `$key`.
pub(crate) fn remove_query_credentials(url: &mut reqwest::Url) {
    if !has_query_credential(url) {
        return;
    }
    let retained: Vec<(String, String)> = url
        .query_pairs()
        .filter(|(name, _)| !QUERY_CREDENTIALS.contains(&name.as_ref()))
        .map(|(name, value)| (name.into_owned(), value.into_owned()))
        .collect();
    if retained.is_empty() {
        url.set_query(None);
    } else {
        url.query_pairs_mut().clear().extend_pairs(retained);
    }
}

/// Retain only content/protocol headers on credential-free HTTP model requests.
/// Unknown/custom credential headers, cookies, and middleware-added auth are excluded.
pub(crate) fn retain_http_model_forward_headers(headers: &mut HeaderMap) {
    let safe = headers
        .iter()
        .filter(|(name, _)| {
            matches!(
                name.as_str(),
                "accept"
                    | "accept-encoding"
                    | "content-type"
                    | "content-length"
                    | "content-encoding"
                    | "content-language"
                    | "anthropic-version"
                    | "anthropic-beta"
                    | "openai-beta"
            )
        })
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect::<HeaderMap>();
    *headers = safe;
}

/// Apply credentials only after checking the selected destination's transport policy.
pub(crate) async fn apply_for_destination(
    headers: &mut HeaderMap,
    destination: &str,
    anthropic: bool,
    allow_configured_auth: bool,
    config: &GatewayConfig,
) -> Result<(), CliError> {
    let destination = reqwest::Url::parse(destination).map_err(|_| {
        CliError::UpstreamTransport(
            crate::daemon::common::transport::TransportError::InvalidDestination,
        )
    })?;
    if prepare_http_model_request(headers, &destination, config)? {
        return Ok(());
    }
    apply(headers, anthropic, allow_configured_auth, config).await
}

/// Choose credentials before sending a request. Cache helper output only when enabled.
pub(crate) async fn apply(
    headers: &mut HeaderMap,
    anthropic: bool,
    allow_configured_auth: bool,
    config: &GatewayConfig,
) -> Result<(), CliError> {
    if !allow_configured_auth {
        return Ok(());
    }
    validate_config(config)?;
    let (provider, helper, key, configured_header) = if anthropic {
        (
            "anthropic",
            &config.anthropic_api_key_helper,
            &config.anthropic_api_key,
            &config.anthropic_auth_header,
        )
    } else {
        (
            "openai",
            &config.openai_api_key_helper,
            &config.openai_api_key,
            &config.openai_auth_header,
        )
    };
    let (name, mut value) = if let Some(oidc) = oidc(config, anthropic) {
        // Read for each request, so the token's expiry and a logout apply immediately.
        token_header(
            &crate::oidc::upstream_token(oidc).await?,
            AuthScheme::Bearer,
        )?
    } else if let Some(helper) = helper {
        let base_url = if anthropic {
            &config.anthropic_base_url
        } else {
            &config.openai_base_url
        };
        let token = helper.resolve_token(provider, base_url).await?;
        token_header(
            &token,
            helper.auth_scheme.unwrap_or(if anthropic {
                AuthScheme::ApiKey
            } else {
                AuthScheme::Bearer
            }),
        )?
    } else {
        if crate::provider_auth::has_provider_credential(headers) {
            return Ok(());
        }
        if let Some(value) = configured_header {
            (
                AUTHORIZATION,
                HeaderValue::from_str(value)
                    .map_err(|_| CliError::Config(format!("invalid {provider} auth header")))?,
            )
        } else if let Some(key) = key {
            token_header(
                key,
                if anthropic {
                    AuthScheme::ApiKey
                } else {
                    AuthScheme::Bearer
                },
            )?
        } else if let Some(key) = fallback_api_key(config, anthropic)? {
            token_header(
                &key,
                if anthropic {
                    AuthScheme::ApiKey
                } else {
                    AuthScheme::Bearer
                },
            )?
        } else {
            return Ok(());
        }
    };
    crate::provider_auth::remove_provider_credentials(headers);
    value.set_sensitive(true);
    headers.insert(name, value);
    Ok(())
}

/// Returns the environment key used when no provider credential is configured.
pub(crate) fn fallback_api_key(
    config: &GatewayConfig,
    anthropic: bool,
) -> Result<Option<String>, CliError> {
    let (key, header, base_url, variable) = if anthropic {
        (
            &config.anthropic_api_key,
            &config.anthropic_auth_header,
            &config.anthropic_base_url,
            "ANTHROPIC_API_KEY",
        )
    } else {
        (
            &config.openai_api_key,
            &config.openai_auth_header,
            &config.openai_base_url,
            "OPENAI_API_KEY",
        )
    };
    if key.is_some()
        || header.is_some()
        || helper(config, anthropic).is_some()
        || oidc(config, anthropic).is_some()
        || !config.environment_destination_matches(anthropic)
        || reqwest::Url::parse(base_url).is_ok_and(|url| crate::configuration::remote_http(&url))
    {
        return Ok(None);
    }
    let Some(key) = std::env::var(variable)
        .ok()
        .filter(|key| !key.trim().is_empty())
    else {
        return Ok(None);
    };
    token_header(
        &key,
        if anthropic {
            AuthScheme::ApiKey
        } else {
            AuthScheme::Bearer
        },
    )?;
    Ok(Some(key))
}

/// Validate configured keys with the same token rules used at request dispatch.
pub(crate) fn validate_api_key(name: &str, value: String) -> Result<String, CliError> {
    token_header(&value, AuthScheme::Bearer).map_err(|_| {
        CliError::Config(format!(
            "{name} must contain one valid bare token without whitespace"
        ))
    })?;
    Ok(value.trim().to_owned())
}

fn token_header(token: &str, scheme: AuthScheme) -> Result<(HeaderName, HeaderValue), CliError> {
    let token = token.trim();
    if token.is_empty()
        || token.chars().any(char::is_control)
        || token.chars().any(char::is_whitespace)
    {
        return Err(CliError::Launch(
            "Upstream API key is invalid. Expected one bare token without whitespace.".into(),
        ));
    }
    let (name, value) = match scheme {
        AuthScheme::Bearer => (AUTHORIZATION, format!("Bearer {token}")),
        AuthScheme::ApiKey => (HeaderName::from_static("x-api-key"), token.to_owned()),
    };
    let value = HeaderValue::from_str(&value).map_err(|_| {
        CliError::Launch("Upstream API key contains an invalid header value.".into())
    })?;
    Ok((name, value))
}

// Do not add Debug or Serialize: arguments and results can contain secrets.
#[derive(PartialEq, Eq)]
struct HelperIdentity {
    provider: String,
    base_url: String,
    command: String,
    args: Vec<String>,
    timeout_ms: u64,
    cache_ttl_ms: u64,
    auth_scheme: Option<AuthScheme>,
}

#[derive(Clone)]
struct CachedToken {
    token: String,
    expires_at: Instant,
}

type RefreshResult = Result<CachedToken, String>;

pub(crate) struct HelperCache {
    identity: HelperIdentity,
    result: watch::Receiver<Option<RefreshResult>>,
}

impl ApiKeyHelper {
    async fn resolve_token(&self, provider: &str, base_url: &str) -> Result<String, CliError> {
        if self.cache_ttl_ms == 0 {
            // Clear any earlier cache when caching is disabled.
            *self.cache.lock().await = None;
            return self.token(provider).await;
        }
        let identity = HelperIdentity {
            provider: provider.to_owned(),
            base_url: base_url.to_owned(),
            command: self.command.clone(),
            args: self.args.clone(),
            timeout_ms: self.timeout_ms,
            cache_ttl_ms: self.cache_ttl_ms,
            auth_scheme: self.auth_scheme,
        };
        let mut cache = self.cache.lock().await;
        let existing = cache.as_ref().filter(|entry| entry.identity == identity);
        let mut result = if let Some(entry) =
            existing.filter(|entry| match entry.result.borrow().as_ref() {
                None => entry.result.has_changed().is_ok(),
                Some(Ok(token)) => Instant::now() < token.expires_at,
                Some(Err(_)) => false,
            }) {
            entry.result.clone()
        } else {
            let (sender, receiver) = watch::channel(None);
            *cache = Some(HelperCache {
                identity,
                result: receiver.clone(),
            });
            let helper = self.clone();
            let provider = provider.to_owned();
            // Cancelling a request must not cancel the refresh other requests share.
            // The helper timeout limits how long this task and its process tree can run.
            tokio::spawn(async move {
                let result = helper.token(&provider).await.and_then(|token| {
                    let expires_at = Instant::now()
                        .checked_add(Duration::from_millis(helper.cache_ttl_ms))
                        .ok_or_else(|| {
                            CliError::Launch(format!(
                                "{provider} API key helper cache TTL is too large"
                            ))
                        })?;
                    Ok(CachedToken { token, expires_at })
                });
                // Share helper errors without including command output or arguments.
                sender.send_replace(Some(result.map_err(|error| match error {
                    CliError::Launch(message) => message,
                    _ => format!("{provider} API key helper refresh failed"),
                })));
            });
            receiver
        };
        drop(cache);
        let completed = result
            .wait_for(|value| value.is_some())
            .await
            .map_err(|_| {
                CliError::Launch(format!("{provider} API key helper refresh interrupted"))
            })?
            .clone()
            .expect("completed helper refresh");
        let token = completed.map_err(CliError::Launch)?;
        if Instant::now() >= token.expires_at {
            return Err(CliError::Launch(format!(
                "{provider} API key helper token expired before dispatch"
            )));
        }
        Ok(token.token)
    }

    async fn token(&self, provider: &str) -> Result<String, CliError> {
        let fail = |reason: &str| CliError::Launch(format!("{provider} API key helper {reason}"));
        let mut command = tokio::process::Command::new(&self.command);
        #[cfg(unix)]
        command.process_group(0);
        command
            .args(&self.args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            // Helper stderr can contain tokens; neither forward nor retain it.
            .stderr(Stdio::null())
            .kill_on_drop(true);
        #[cfg(windows)]
        let (mut child, _tree) = crate::process::spawn_helper(&mut command).await.map_err(
            |_| fail("could not be started in an owned process tree; check command and arguments"),
        )?;
        #[cfg(not(windows))]
        let mut child = command
            .spawn()
            .map_err(|_| fail("could not be started; check command and arguments"))?;
        #[cfg(unix)]
        let _group = HelperProcessGroup(child.id().expect("live helper child") as i32);
        let stdout = child.stdout.take().expect("piped helper stdout");
        let result = tokio::time::timeout(Duration::from_millis(self.timeout_ms), async {
            let mut output = Vec::new();
            stdout
                .take(MAX_TOKEN_BYTES + 1)
                .read_to_end(&mut output)
                .await
                .map_err(|_| fail("stdout could not be read"))?;
            if output.len() as u64 > MAX_TOKEN_BYTES {
                return Err(fail("output exceeds 16 KiB"));
            }
            let status = child
                .wait()
                .await
                .map_err(|_| fail("could not be awaited"))?;
            if !status.success() {
                return Err(fail("exited unsuccessfully"));
            }
            let output = String::from_utf8(output).map_err(|_| fail("output is not UTF-8"))?;
            let token = output.trim();
            // Validate without ever including the output in an error.
            token_header(token, AuthScheme::Bearer).map_err(|_| {
                fail("returned an invalid token. Expected one bare token without whitespace")
            })?;
            Ok(token.to_owned())
        })
        .await;
        match result {
            Ok(Ok(token)) => Ok(token),
            other => {
                let _ = child.kill().await;
                match other {
                    Ok(Err(error)) => Err(error),
                    Err(_) => Err(fail("timed out")),
                    Ok(Ok(_)) => unreachable!(),
                }
            }
        }
    }
}

// Shell pipelines may have descendants holding stdout open. Own their process group so
// timeout, output overflow, request cancellation, and normal completion all clean them up.
#[cfg(unix)]
struct HelperProcessGroup(i32);

#[cfg(unix)]
impl Drop for HelperProcessGroup {
    fn drop(&mut self) {
        // SAFETY: The helper was spawned into its own group, identified by its positive PID.
        unsafe {
            libc::kill(-self.0, libc::SIGKILL);
        }
    }
}

#[cfg(test)]
#[path = "../tests/coverage/shared/upstream_auth_tests.rs"]
pub(crate) mod tests;
