// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Model interpretation and legacy intercept adaptation for buffered HTTP requests.

use std::sync::Arc;

use nemo_relay_codecs::resolve::{ProviderSurface, request_codec};
use nemo_relay_runtime::api::{
    llm::invoke_llm_request_intercept,
    registry::{
        RuntimeRegistrationKind, RuntimeRegistrationOwnerKind, list_runtime_registrations,
        runtime_registration_is_enabled,
    },
};
use nemo_relay_types::{
    Json,
    api::{
        llm::LlmRequest,
        traffic::{
            ModelBody, ModelInspection, ModelInspectionFailure as Failure, TrafficContext,
            TrafficDecision, TrafficEvent, TrafficHeaders, TrafficInput, TrafficOutcome,
        },
    },
    codec::request::AnnotatedLlmRequest,
};
use tonic::Status;

use crate::{OpenShellLegacyInput, OpenShellLegacyRequestCheck};
use nemo_relay_types::error::{FlowError, Result as FlowResult};

pub(super) fn eligible(
    context: &TrafficContext,
    whole_body_limit: Option<u64>,
) -> Result<ProviderSurface, Failure> {
    if context.method != "POST" {
        return Err(Failure::UnsupportedMethod);
    }
    let surface = surface_for_path(&context.path).ok_or(Failure::UnsupportedRoute)?;
    if !json_representation(&context.headers) {
        return Err(Failure::UnsupportedRepresentation);
    }
    whole_body_limit.ok_or(Failure::BodyUnavailable)?;
    Ok(surface)
}

pub(super) fn availability(result: Result<ProviderSurface, Failure>) -> ModelInspection {
    match result {
        Ok(surface) => ModelInspection::Available {
            surface: surface.codec_name().into(),
        },
        Err(reason) => ModelInspection::Unavailable { reason },
    }
}

fn surface_for_path(path: &str) -> Option<ProviderSurface> {
    match path {
        "/v1/chat/completions" => Some(ProviderSurface::OpenAIChat),
        "/v1/responses" => Some(ProviderSurface::OpenAIResponses),
        "/v1/messages" => Some(ProviderSurface::AnthropicMessages),
        "/20231130/actions/chat" => Some(ProviderSurface::OCIGenAI),
        _ if gemini_model(path).is_some() => Some(ProviderSurface::GeminiGenerateContent),
        _ => None,
    }
}

fn gemini_model(path: &str) -> Option<&str> {
    let path = path
        .strip_prefix("/v1beta/models/")
        .or_else(|| path.strip_prefix("/v1/models/"))?;
    let (model, action) = path.split_once(':')?;
    (!model.is_empty()
        && !model.contains('/')
        && matches!(action, "generateContent" | "streamGenerateContent"))
    .then_some(model)
}

fn json_representation(headers: &TrafficHeaders) -> bool {
    let mut content_types = headers
        .iter()
        .filter(|(name, _)| name.eq_ignore_ascii_case("content-type"));
    let json = content_types.next().is_some_and(|(_, value)| {
        value
            .split(';')
            .next()
            .is_some_and(|value| value.trim().eq_ignore_ascii_case("application/json"))
    });
    json && content_types.next().is_none()
        && !headers.iter().any(|(name, value)| {
            if name.eq_ignore_ascii_case("content-encoding") {
                return value
                    .split(',')
                    .any(|coding| !coding.trim().eq_ignore_ascii_case("identity"));
            }
            [
                "content-digest",
                "content-md5",
                "digest",
                "repr-digest",
                "signature",
                "signature-input",
            ]
            .iter()
            .any(|protected| name.eq_ignore_ascii_case(protected))
        })
}

fn provider_request(body: &[u8]) -> Result<LlmRequest, Failure> {
    let content: Json = serde_json::from_slice(body).map_err(|_| Failure::InvalidJson)?;
    if !content.is_object() {
        return Err(Failure::InvalidJson);
    }
    Ok(LlmRequest {
        headers: Default::default(),
        content,
    })
}

pub(super) struct DecodedRequest {
    surface: ProviderSurface,
    original: LlmRequest,
    baseline: AnnotatedLlmRequest,
}

impl DecodedRequest {
    pub(super) fn decode(
        surface: ProviderSurface,
        headers: &TrafficHeaders,
        body: &[u8],
    ) -> Result<Self, Failure> {
        if !json_representation(headers) {
            return Err(Failure::UnsupportedRepresentation);
        }
        let original = provider_request(body)?;
        let baseline = request_codec(surface)
            .decode(&original)
            .map_err(|_| Failure::DecodeFailed)?;
        Ok(Self {
            surface,
            original,
            baseline,
        })
    }

    pub(super) fn body(&self) -> ModelBody {
        ModelBody::Decoded {
            surface: self.surface.codec_name().into(),
            request: Box::new(self.baseline.clone()),
        }
    }

    pub(super) fn replacement(
        &self,
        edited: &AnnotatedLlmRequest,
    ) -> Result<Option<Vec<u8>>, Status> {
        if edited == &self.baseline {
            return Ok(None);
        }
        let content = request_codec(self.surface)
            .encode_with_baseline(edited, &self.original, &self.baseline)
            .map_err(|_| Status::failed_precondition("could not encode model request"))?
            .content;
        replacement_json(&self.original.content, content)
    }
}

fn replacement_json(original: &Json, edited: Json) -> Result<Option<Vec<u8>>, Status> {
    if !edited.is_object() {
        return Err(Status::failed_precondition(
            "model request replacement must be a JSON object",
        ));
    }
    if &edited == original {
        return Ok(None);
    }
    serde_json::to_vec(&edited)
        .map(Some)
        .map_err(|_| Status::internal("could not encode rewritten body"))
}

#[derive(Clone)]
pub(super) struct LegacyCheck {
    effective_name: Arc<str>,
    input: OpenShellLegacyInput,
}

impl LegacyCheck {
    pub(super) fn new(effective_name: &str, input: OpenShellLegacyInput) -> Self {
        Self {
            effective_name: Arc::from(effective_name),
            input,
        }
    }

    pub(super) fn resolve(selection: OpenShellLegacyRequestCheck) -> FlowResult<Self> {
        let name = &selection.legacy_intercept;
        let kind = RuntimeRegistrationKind::LlmRequestIntercept;
        let registrations = list_runtime_registrations(Some(&[kind].into())).map_err(|error| {
            FlowError::InvalidArgument(format!("cannot list Relay checks: {error}"))
        })?;
        let mut matches = registrations.into_iter().filter(|entry| {
            entry.owner.kind == RuntimeRegistrationOwnerKind::Plugin && &entry.local_name == name
        });
        let entry = matches.next().ok_or_else(|| {
            FlowError::InvalidArgument(format!("Relay check '{name}' is not registered"))
        })?;
        if matches.next().is_some() {
            return Err(FlowError::InvalidArgument(format!(
                "Relay check '{name}' is ambiguous"
            )));
        }
        if !runtime_registration_is_enabled(kind, &entry.effective_name) {
            return Err(FlowError::InvalidArgument(format!(
                "Relay check '{name}' is disabled"
            )));
        }
        Ok(Self::new(&entry.effective_name, selection.input))
    }

    pub(super) async fn decide(&self, input: TrafficInput) -> Result<TrafficOutcome, Status> {
        let decision = match input.event {
            TrafficEvent::HttpHead {
                model_inspection: Some(ModelInspection::Available { .. }),
                ..
            } => match self.input {
                OpenShellLegacyInput::Decoded => TrafficDecision::InspectModelRequest,
                OpenShellLegacyInput::ProviderJson => TrafficDecision::InspectBody,
            },
            TrafficEvent::HttpHead {
                model_inspection: Some(ModelInspection::Unavailable { reason }),
                ..
            } => return Err(legacy_failure(reason)),
            TrafficEvent::HttpBody {
                data,
                trailers,
                model,
            } => {
                if !trailers.is_empty() {
                    return Err(Status::failed_precondition(
                        "invalid body size or unexpected trailers",
                    ));
                }
                self.body(&input.context, &data, model).await?
            }
            TrafficEvent::HttpBegin { .. } | TrafficEvent::SessionEnd { .. } => {
                TrafficDecision::Allow
            }
            _ => return Err(super::http::invalid_decision()),
        };
        Ok(TrafficOutcome {
            decision,
            state: input.state,
        })
    }

    async fn body(
        &self,
        context: &TrafficContext,
        bytes: &[u8],
        model: Option<ModelBody>,
    ) -> Result<TrafficDecision, Status> {
        let surface = eligible(context, Some(1)).map_err(legacy_failure)?;
        let annotation = match (self.input, model) {
            (OpenShellLegacyInput::ProviderJson, None) => None,
            (OpenShellLegacyInput::Decoded, Some(ModelBody::Decoded { request, .. })) => {
                Some(*request)
            }
            (OpenShellLegacyInput::Decoded, Some(ModelBody::Unavailable { reason })) => {
                return Err(legacy_failure(reason));
            }
            _ => return Err(super::http::invalid_decision()),
        };
        let request = provider_request(bytes).map_err(legacy_failure)?;
        let model_name = request
            .content
            .get("model")
            .and_then(Json::as_str)
            .or_else(|| match surface {
                ProviderSurface::GeminiGenerateContent => gemini_model(&context.path),
                ProviderSurface::OCIGenAI => request
                    .content
                    .pointer("/servingMode/modelId")
                    .and_then(Json::as_str),
                _ => None,
            })
            .unwrap_or("model-api");
        let decoded = annotation.is_some();
        let outcome = invoke_llm_request_intercept(
            &self.effective_name,
            model_name,
            request.clone(),
            annotation,
        )
        .await
        .map_err(|_| Status::failed_precondition("Relay request intercept failed"))?;
        if !outcome.request.headers.is_empty()
            || !outcome.pending_marks.is_empty()
            || !outcome.optimization_contributions.is_empty()
        {
            return Err(Status::failed_precondition(
                "expected a body-only Relay intercept outcome",
            ));
        }
        match (decoded, outcome.annotated_request) {
            (true, Some(edited)) => Ok(TrafficDecision::ReplaceDecodedRequest {
                request: Box::new(edited),
            }),
            (false, None) => Ok(replacement_json(&request.content, outcome.request.content)?
                .map_or(TrafficDecision::Allow, |data| {
                    TrafficDecision::ReplaceBytes { data }
                })),
            _ => Err(Status::failed_precondition(
                "unexpected decoded request outcome",
            )),
        }
    }
}

fn legacy_failure(reason: Failure) -> Status {
    match reason {
        Failure::UnsupportedMethod => Status::failed_precondition("expected a model request POST"),
        Failure::UnsupportedRoute => Status::failed_precondition("unsupported model request route"),
        Failure::UnsupportedRepresentation | Failure::BodyUnavailable => {
            Status::failed_precondition("bounded unencoded JSON inspection required")
        }
        Failure::InvalidJson => Status::invalid_argument("invalid model request JSON object"),
        Failure::DecodeFailed => Status::failed_precondition("could not decode model request"),
    }
}
