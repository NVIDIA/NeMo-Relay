// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use super::*;
use nemo_relay_types::codec::response::AnnotatedLlmResponse;
/// Host-provided capability for decoding and re-encoding provider requests.
#[derive(Clone)]
pub struct RequestCodec(Arc<a::CodecBox>);
impl RequestCodec {
    /// Decode a request through the invocation's live request codec capability.
    pub fn decode(&self, request: &LlmRequest) -> Result<AnnotatedLlmRequest> {
        decode(local(self.0.decode(encode(request)?))?)
    }
    /// Encode an annotated request while retaining fields from the original provider request.
    pub fn encode(
        &self,
        annotated: &AnnotatedLlmRequest,
        original: &LlmRequest,
    ) -> Result<LlmRequest> {
        decode(local(self.0.encode(encode(annotated)?, encode(original)?))?)
    }
}
/// Host-provided capability for decoding provider responses.
#[derive(Clone)]
pub struct ResponseCodec(Arc<a::CodecBox>);
impl ResponseCodec {
    /// Decode a provider response through the invocation's live response codec capability.
    pub fn decode(&self, response: &Json) -> Result<AnnotatedLlmResponse> {
        decode(local(self.0.decode(encode(response)?))?)
    }
}
/// Resolve request codec identity and expose operations only when the host reports an available capability.
fn request(value: Option<a::CodecBox>) -> Result<(LlmCodecIdentity, Option<RequestCodec>)> {
    match value {
        None => Ok((LlmCodecIdentity::None, None)),
        Some(v) => {
            let record: Json = decode(local(v.identity())?)?;
            let identity =
                serde_json::from_value(record["identity"].clone()).map_err(|e| e.to_string())?;
            let available = record["available"].as_bool().unwrap_or(false);
            Ok((identity, available.then(|| RequestCodec(Arc::new(v)))))
        }
    }
}
/// Resolve response codec identity and expose operations only when the host reports an available capability.
fn response(value: Option<a::CodecBox>) -> Result<(LlmCodecIdentity, Option<ResponseCodec>)> {
    match value {
        None => Ok((LlmCodecIdentity::None, None)),
        Some(v) => {
            let record: Json = decode(local(v.identity())?)?;
            let identity =
                serde_json::from_value(record["identity"].clone()).map_err(|e| e.to_string())?;
            let available = record["available"].as_bool().unwrap_or(false);
            Ok((identity, available.then(|| ResponseCodec(Arc::new(v)))))
        }
    }
}
/// Request codec identity and capabilities borrowed for one request sanitizer invocation.
pub struct LlmSanitizeRequestContext<'a> {
    /// Identity of the codec selected by the host, including unavailable codecs.
    pub codec: LlmCodecIdentity,
    resolved: Option<RequestCodec>,
    _borrow: PhantomData<&'a ()>,
}
impl LlmSanitizeRequestContext<'_> {
    /// Bind request codec identity and capabilities to one sanitizer invocation.
    pub(super) fn new(value: Option<a::CodecBox>) -> Result<Self> {
        let (codec, resolved) = request(value)?;
        Ok(Self {
            codec,
            resolved,
            _borrow: PhantomData,
        })
    }
    /// Return the codec capability when the host made it available for this invocation.
    pub fn resolve_codec(&self) -> Option<&RequestCodec> {
        self.resolved.as_ref()
    }
}
/// Response codec identity and capabilities borrowed for one response sanitizer invocation.
pub struct LlmSanitizeResponseContext<'a> {
    /// Identity of the codec selected by the host, including unavailable codecs.
    pub codec: LlmCodecIdentity,
    resolved: Option<ResponseCodec>,
    _borrow: PhantomData<&'a ()>,
}
impl LlmSanitizeResponseContext<'_> {
    /// Bind response codec identity and capabilities to one sanitizer invocation.
    pub(super) fn new(value: Option<a::CodecBox>) -> Result<Self> {
        let (codec, resolved) = response(value)?;
        Ok(Self {
            codec,
            resolved,
            _borrow: PhantomData,
        })
    }
    /// Return the codec capability when the host made it available for this invocation.
    pub fn resolve_codec(&self) -> Option<&ResponseCodec> {
        self.resolved.as_ref()
    }
}
/// Request codec identity and optional decoding and encoding capability for an LLM callback.
pub struct LlmRequestContext {
    /// Identity of the codec selected by the host, including unavailable codecs.
    pub codec: LlmCodecIdentity,
    resolved: Option<RequestCodec>,
}
impl LlmRequestContext {
    /// Return the codec capability when the host made it available for this invocation.
    pub fn resolve_codec(&self) -> Option<&RequestCodec> {
        self.resolved.as_ref()
    }
}
/// Response codec identity and optional decoding capability for an LLM callback.
pub struct LlmResponseContext {
    /// Identity of the codec selected by the host, including unavailable codecs.
    pub codec: LlmCodecIdentity,
    resolved: Option<ResponseCodec>,
}
impl LlmResponseContext {
    /// Return the codec capability when the host made it available for this invocation.
    pub fn resolve_codec(&self) -> Option<&ResponseCodec> {
        self.resolved.as_ref()
    }
}
/// Application execution data and codec capabilities for an LLM execution intercept.
///
/// Streaming execution may omit the response codec; check [`Self::response_codec`]
/// before decoding a unary response.
pub struct LlmExecutionContext {
    execution_context: Option<nemo_relay_types::api::llm::ApplicationExecutionContext>,
    request_codec: LlmRequestContext,
    response_codec: Option<LlmResponseContext>,
}
impl LlmExecutionContext {
    pub(super) fn with_execution_context(mut self, value: Option<abi::Json>) -> Result<Self> {
        self.execution_context = value.map(decode).transpose()?;
        Ok(self)
    }

    /// Application data supplied for this invocation only.
    pub fn execution_context(
        &self,
    ) -> Option<&nemo_relay_types::api::llm::ApplicationExecutionContext> {
        self.execution_context.as_ref()
    }

    /// Build invocation codec context with an optional response capability for unary execution.
    pub(super) fn new(req: Option<a::CodecBox>, res: Option<a::CodecBox>) -> Result<Self> {
        let (codec, resolved) = request(req)?;
        let request_codec = LlmRequestContext { codec, resolved };
        let response_codec = if res.is_some() {
            let (codec, resolved) = response(res)?;
            Some(LlmResponseContext { codec, resolved })
        } else {
            None
        };
        Ok(Self {
            execution_context: None,
            request_codec,
            response_codec,
        })
    }
    /// Return the request codec context for this invocation.
    pub fn request_codec(&self) -> &LlmRequestContext {
        &self.request_codec
    }
    /// Return the response codec context when supplied for unary execution.
    pub fn response_codec(&self) -> Option<&LlmResponseContext> {
        self.response_codec.as_ref()
    }
}
