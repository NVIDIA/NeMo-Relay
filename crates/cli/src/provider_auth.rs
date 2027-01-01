// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Provider-credential provenance for CLI gateway requests.
//!
//! Transparent wrappers authenticate to their invocation-owned loopback gateway with a random
//! credential. The gateway consumes that credential before request intercepts run, preserving a
//! clear boundary between wrapper authentication and credentials intended for an upstream model.

use std::sync::Arc;

use axum::http::{HeaderMap, HeaderValue, header};
use ring::digest;
use ring::rand::{SecureRandom, SystemRandom};
use subtle::ConstantTimeEq;

use crate::error::CliError;

pub(crate) const TRANSPARENT_PROXY_CREDENTIAL_ENV: &str = "NEMO_RELAY_PROXY_CREDENTIAL";
pub(crate) const TRANSPARENT_PROXY_CREDENTIAL_HEADER: &str = "x-nemo-relay-proxy-token";
pub(crate) const CODEX_CLIENT_PROOF_PREFIX: &str = "nemo-relay-v1;";
pub(crate) const CODEX_CLIENT_PROOF_HEADER: &str = "openai-project";

/// Consume the persistent Codex proof before request preparation, logging, or forwarding.
/// Unmarked project metadata retains its ordinary meaning. A nested envelope can occur when
/// a Codex child inherits its parent's environment and loads the same .env file again.
pub(crate) fn consume_codex_client_proof(
    headers: &mut HeaderMap,
    key: Option<&crate::configuration::BootstrapChallengeKey>,
) -> Result<bool, CliError> {
    let values = headers.get_all(CODEX_CLIENT_PROOF_HEADER);
    let marked = values.iter().any(|value| {
        value
            .as_bytes()
            .starts_with(CODEX_CLIENT_PROOF_PREFIX.as_bytes())
    });
    if !marked {
        return Ok(false);
    }
    let invalid = || CliError::Unauthorized("invalid Relay Codex client proof".into());
    if values.iter().count() != 1 {
        return Err(invalid());
    }
    let mut value = headers[CODEX_CLIENT_PROOF_HEADER]
        .to_str()
        .map_err(|_| invalid())?;
    while let Some(envelope) = value.strip_prefix(CODEX_CLIENT_PROOF_PREFIX) {
        let (token, project) = envelope.split_once(';').ok_or_else(invalid)?;
        if !key.is_some_and(|key| key.verify_client_token(token)) {
            return Err(invalid());
        }
        value = project;
    }
    let project = if value.is_empty() {
        None
    } else {
        Some(HeaderValue::from_str(value).map_err(|_| invalid())?)
    };
    headers.remove(CODEX_CLIENT_PROOF_HEADER);
    if let Some(project) = project {
        headers.insert(CODEX_CLIENT_PROOF_HEADER, project);
    }
    Ok(true)
}

const TOKEN_BYTES: usize = 32;
const PROVIDER_API_KEY_HEADERS: [&str; 3] = ["x-api-key", "api-key", "anthropic-api-key"];
// Gemini's API-key header. It is removed with the other provider credentials, but it does not
// count as a caller credential for OpenAI- or Anthropic-compatible routes.
const GEMINI_API_KEY_HEADER: &str = "x-goog-api-key";

#[derive(Clone)]
pub(crate) struct TransparentProxyCredential(Arc<str>);

impl TransparentProxyCredential {
    pub(crate) fn generate() -> Result<Self, CliError> {
        let mut bytes = [0_u8; TOKEN_BYTES];
        SystemRandom::new().fill(&mut bytes).map_err(|_| {
            CliError::Launch("failed to generate transparent proxy credential".into())
        })?;
        let encoded = bytes
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        Ok(Self(format!("nrp_{encoded}").into()))
    }

    pub(crate) fn expose(&self) -> &str {
        &self.0
    }

    /// Stable non-secret identity for binding invocation-owned gateway state.
    pub(crate) fn identity(&self) -> String {
        credential_identity(&self.0)
    }

    /// Verify and consume this invocation's proxy credential without disturbing an independent
    /// provider credential carried by a dedicated header.
    pub(crate) fn consume(
        &self,
        headers: &mut HeaderMap,
    ) -> Result<SourceCredentialDisposition, CliError> {
        let mut authenticated = false;
        if let Some(value) = headers.get(TRANSPARENT_PROXY_CREDENTIAL_HEADER) {
            if !self.matches_raw(value) {
                return Err(CliError::Unauthorized(
                    "transparent proxy token did not match this Relay invocation".into(),
                ));
            }
            authenticated = true;
            headers.remove(TRANSPARENT_PROXY_CREDENTIAL_HEADER);
        }

        if headers
            .get(header::AUTHORIZATION)
            .is_some_and(|value| self.matches_bearer(value))
        {
            authenticated = true;
            headers.remove(header::AUTHORIZATION);
        }
        for name in PROVIDER_API_KEY_HEADERS
            .into_iter()
            .chain([GEMINI_API_KEY_HEADER])
        {
            if headers
                .get(name)
                .is_some_and(|value| self.matches_raw(value))
            {
                authenticated = true;
                headers.remove(name);
            }
        }

        if !authenticated {
            return Err(CliError::Unauthorized(
                "request did not present this transparent Relay invocation's proxy token".into(),
            ));
        }
        Ok(SourceCredentialDisposition::RelayProxyCredential {
            provider_credential_present: has_provider_credential(headers),
        })
    }

    fn matches_raw(&self, value: &HeaderValue) -> bool {
        value
            .to_str()
            .ok()
            .is_some_and(|value| constant_time_eq(value.as_bytes(), self.0.as_bytes()))
    }

    fn matches_bearer(&self, value: &HeaderValue) -> bool {
        value
            .to_str()
            .ok()
            .and_then(|value| value.strip_prefix("Bearer "))
            .is_some_and(|value| constant_time_eq(value.as_bytes(), self.0.as_bytes()))
    }

    #[cfg(test)]
    pub(crate) fn from_static(value: &'static str) -> Self {
        Self(value.into())
    }
}

pub(crate) fn credential_identity(value: &str) -> String {
    let digest = digest::digest(&digest::SHA256, value.as_bytes());
    format!(
        "sha256:{}",
        digest
            .as_ref()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SourceCredentialDisposition {
    RelayProxyCredential { provider_credential_present: bool },
    ProviderCredential,
    Absent,
}

impl SourceCredentialDisposition {
    pub(crate) fn from_provider_headers(headers: &HeaderMap) -> Self {
        if has_provider_credential(headers) {
            Self::ProviderCredential
        } else {
            Self::Absent
        }
    }

    /// Whether this request proved it belongs to the invocation that started this gateway.
    ///
    /// The launcher mints the credential per run and hands it only to the process it starts, so
    /// this is the question to ask before honoring anything a client asks the gateway to *do*
    /// rather than merely send -- naming an upstream, for one.
    pub(crate) const fn is_relay_proxy_credential(self) -> bool {
        matches!(self, Self::RelayProxyCredential { .. })
    }

    pub(crate) const fn provider_credential_present(self) -> bool {
        match self {
            Self::RelayProxyCredential {
                provider_credential_present,
            } => provider_credential_present,
            Self::ProviderCredential => true,
            Self::Absent => false,
        }
    }

    pub(crate) fn after_source_normalization(self, headers: &HeaderMap) -> Self {
        let provider_credential_present = has_provider_credential(headers);
        match self {
            Self::RelayProxyCredential { .. } => Self::RelayProxyCredential {
                provider_credential_present,
            },
            Self::ProviderCredential | Self::Absent => Self::from_provider_headers(headers),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ProviderRequestAuthorization {
    pub(crate) source_credential: SourceCredentialDisposition,
    pub(crate) allow_environment_provider_auth: bool,
}

pub(crate) fn has_provider_credential(headers: &HeaderMap) -> bool {
    headers.contains_key(header::AUTHORIZATION)
        || PROVIDER_API_KEY_HEADERS
            .iter()
            .any(|name| headers.contains_key(*name))
}

pub(crate) fn remove_provider_credentials(headers: &mut HeaderMap) {
    headers.remove(header::AUTHORIZATION);
    for name in PROVIDER_API_KEY_HEADERS {
        headers.remove(name);
    }
    headers.remove(GEMINI_API_KEY_HEADER);
}

/// Keeps only the caller's Gemini API key, removing every other provider credential header.
pub(crate) fn retain_only_gemini_credential(headers: &mut HeaderMap) {
    let keys: Vec<header::HeaderValue> = headers
        .get_all(GEMINI_API_KEY_HEADER)
        .iter()
        .cloned()
        .collect();
    remove_provider_credentials(headers);
    for key in keys {
        headers.append(header::HeaderName::from_static("x-goog-api-key"), key);
    }
}

fn constant_time_eq(left: &[u8], right: &[u8]) -> bool {
    left.ct_eq(right).into()
}
