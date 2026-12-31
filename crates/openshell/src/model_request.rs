// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared model interpretation and named-interceptor adaptation for OpenShell hooks.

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
        openshell::{
            Headers, HookContext, HookDecision, HookEvent, HookInput, HookOutcome, ModelBody,
            ModelInspection, ModelInspectionFailure as Failure,
        },
    },
    codec::request::AnnotatedLlmRequest,
};
use tonic::Status;

use crate::{LegacyInput, LegacyRequestCheck};
use nemo_relay_types::error::{FlowError, Result as FlowResult};

pub(super) fn eligible(
    context: &HookContext,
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

pub(super) fn websocket_eligible(context: &HookContext) -> Result<ProviderSurface, Failure> {
    match context.path.as_str() {
        "/v1/responses" => Ok(ProviderSurface::OpenAIResponses),
        _ => Err(Failure::UnsupportedRoute),
    }
}

// Keep WebSocket dispatch and warmup controls outside the shared model-request view.
const WEBSOCKET_ENVELOPE_FIELDS: [&str; 4] = ["type", "stream_id", "event_id", "generate"];

struct WebSocketRequest {
    request: LlmRequest,
    envelope: serde_json::Map<String, Json>,
}

fn websocket_request(text: &str) -> Result<Option<WebSocketRequest>, Failure> {
    let mut request = provider_request(text.as_bytes())?;
    if request.content.get("type").and_then(Json::as_str) != Some("response.create") {
        return Ok(None);
    }
    if ["stream", "background"]
        .iter()
        .any(|field| request.content.get(*field).is_some())
    {
        return Err(Failure::UnsupportedRepresentation);
    }
    let content = request
        .content
        .as_object_mut()
        .ok_or(Failure::InvalidJson)?;
    let envelope = WEBSOCKET_ENVELOPE_FIELDS
        .into_iter()
        .filter_map(|field| content.remove(field).map(|value| (field.to_owned(), value)))
        .collect();
    Ok(Some(WebSocketRequest { request, envelope }))
}

fn encode_websocket_replacement(
    envelope: &serde_json::Map<String, Json>,
    mut edited: Json,
) -> Result<String, Status> {
    let content = edited.as_object_mut().ok_or_else(|| {
        Status::failed_precondition("model request replacement must be a JSON object")
    })?;
    if WEBSOCKET_ENVELOPE_FIELDS
        .iter()
        .any(|field| content.contains_key(*field))
        || ["stream", "background"]
            .iter()
            .any(|field| content.contains_key(*field))
    {
        return Err(Status::failed_precondition(
            "model edits must preserve WebSocket event identity and routing without HTTP-only flags",
        ));
    }
    content.extend(envelope.clone());
    serde_json::to_string(&edited)
        .map_err(|_| Status::internal("could not encode WebSocket model request"))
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

fn json_representation(headers: &Headers) -> bool {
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
    websocket_envelope: Option<serde_json::Map<String, Json>>,
}

impl DecodedRequest {
    pub(super) fn decode_buffered_body(
        surface: ProviderSurface,
        headers: &Headers,
        body: &[u8],
    ) -> Result<Self, Failure> {
        if !json_representation(headers) {
            return Err(Failure::UnsupportedRepresentation);
        }
        Self::decode_request(surface, provider_request(body)?)
    }

    pub(super) fn decode_websocket(
        surface: ProviderSurface,
        text: &str,
    ) -> Option<Result<Self, Failure>> {
        match websocket_request(text) {
            Ok(Some(WebSocketRequest { request, envelope })) => {
                Some(Self::decode_request(surface, request).map(|mut decoded| {
                    decoded.websocket_envelope = Some(envelope);
                    decoded
                }))
            }
            Ok(None) => None,
            Err(reason) => Some(Err(reason)),
        }
    }

    fn decode_request(surface: ProviderSurface, original: LlmRequest) -> Result<Self, Failure> {
        let baseline = request_codec(surface)
            .decode(&original)
            .map_err(|_| Failure::DecodeFailed)?;
        Ok(Self {
            surface,
            original,
            baseline,
            websocket_envelope: None,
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
        self.edited_content(edited)?
            .map(|content| {
                serde_json::to_vec(&content)
                    .map_err(|_| Status::internal("could not encode rewritten body"))
            })
            .transpose()
    }

    pub(super) fn websocket_replacement(
        &self,
        edited: &AnnotatedLlmRequest,
    ) -> Result<Option<String>, Status> {
        let Some(content) = self.edited_content(edited)? else {
            return Ok(None);
        };
        let envelope = self
            .websocket_envelope
            .as_ref()
            .ok_or_else(super::http::invalid_decision)?;
        encode_websocket_replacement(envelope, content).map(Some)
    }

    fn edited_content(&self, edited: &AnnotatedLlmRequest) -> Result<Option<Json>, Status> {
        if edited == &self.baseline {
            return Ok(None);
        }
        let content = request_codec(self.surface)
            .encode_with_baseline(edited, &self.original, &self.baseline)
            .map_err(|_| Status::failed_precondition("could not encode model request"))?
            .content;
        if !content.is_object() {
            return Err(Status::failed_precondition(
                "model request replacement must be a JSON object",
            ));
        }
        Ok((content != self.original.content).then_some(content))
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
    input: LegacyInput,
}

impl LegacyCheck {
    pub(super) fn new(effective_name: &str, input: LegacyInput) -> Self {
        Self {
            effective_name: Arc::from(effective_name),
            input,
        }
    }

    pub(super) fn resolve(selection: LegacyRequestCheck) -> FlowResult<Self> {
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

    pub(super) async fn decide(&self, input: HookInput) -> Result<HookOutcome, Status> {
        let decision = match input.event {
            HookEvent::HttpHead {
                model_inspection: Some(ModelInspection::Available { .. }),
                ..
            } => match self.input {
                LegacyInput::Decoded => HookDecision::InspectModelRequest,
                LegacyInput::ProviderJson => HookDecision::InspectBody,
            },
            HookEvent::HttpHead {
                model_inspection: Some(ModelInspection::Unavailable { reason }),
                ..
            } => return Err(legacy_failure(reason)),
            HookEvent::WebSocketUpgrade {
                model_inspection: Some(ModelInspection::Available { .. }),
                ..
            } => match self.input {
                LegacyInput::Decoded => HookDecision::InspectModelRequest,
                LegacyInput::ProviderJson => HookDecision::InspectMessages,
            },
            HookEvent::WebSocketUpgrade {
                model_inspection: Some(ModelInspection::Unavailable { reason }),
                ..
            } => return Err(legacy_failure(reason)),
            HookEvent::HttpBody {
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
            HookEvent::WebSocketText { text, model, .. } => {
                self.websocket_text(&input.context, &text, model).await?
            }
            HookEvent::HttpBegin { .. }
            | HookEvent::SessionEnd { .. }
            | HookEvent::WebSocketStart { .. }
            | HookEvent::WebSocketEnd { .. } => HookDecision::Allow,
            _ => return Err(super::http::invalid_decision()),
        };
        Ok(HookOutcome {
            decision,
            state: input.state,
        })
    }

    async fn body(
        &self,
        context: &HookContext,
        bytes: &[u8],
        model: Option<ModelBody>,
    ) -> Result<HookDecision, Status> {
        let surface = eligible(context, Some(1)).map_err(legacy_failure)?;
        let request = provider_request(bytes).map_err(legacy_failure)?;
        self.invoke_request(context, surface, request, model).await
    }

    async fn websocket_text(
        &self,
        context: &HookContext,
        text: &str,
        model: Option<ModelBody>,
    ) -> Result<HookDecision, Status> {
        let surface = websocket_eligible(context).map_err(legacy_failure)?;
        let Some(WebSocketRequest { request, envelope }) =
            websocket_request(text).map_err(legacy_failure)?
        else {
            return Ok(HookDecision::Allow);
        };
        match self
            .invoke_request(context, surface, request, model)
            .await?
        {
            HookDecision::ReplaceBytes { data } => {
                let edited = provider_request(&data).map_err(legacy_failure)?;
                let text = encode_websocket_replacement(&envelope, edited.content)?;
                Ok(HookDecision::ReplaceText { text })
            }
            decision => Ok(decision),
        }
    }

    async fn invoke_request(
        &self,
        context: &HookContext,
        surface: ProviderSurface,
        request: LlmRequest,
        model: Option<ModelBody>,
    ) -> Result<HookDecision, Status> {
        let annotation = match (self.input, model) {
            (LegacyInput::ProviderJson, None) => None,
            (LegacyInput::Decoded, Some(ModelBody::Decoded { request, .. })) => Some(*request),
            (LegacyInput::Decoded, Some(ModelBody::Unavailable { reason })) => {
                return Err(legacy_failure(reason));
            }
            _ => return Err(super::http::invalid_decision()),
        };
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
            (true, Some(edited)) => Ok(HookDecision::ReplaceDecodedRequest {
                request: Box::new(edited),
            }),
            (false, None) => Ok(replacement_json(&request.content, outcome.request.content)?
                .map_or(HookDecision::Allow, |data| HookDecision::ReplaceBytes {
                    data,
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
