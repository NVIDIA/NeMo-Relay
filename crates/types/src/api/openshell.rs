// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! OpenShell hook contracts shared by applications and plugin SDKs.

use std::{future::Future, pin::Pin, sync::Arc};

use serde::{Deserialize, Serialize};

use crate::Json;
pub use crate::codec::request::{AnnotatedLlmRequest, ContentPart, Message, MessageContent};

/// Hook selected by the service configuration.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Hook {
    /// HTTP request before upstream forwarding.
    HttpRequest,
    /// HTTP response before sandbox delivery.
    HttpResponse,
    /// WebSocket upgrade and outbound text.
    WebSocket,
}

/// Filtered HTTP headers and trailers, preserving repeated values and order.
pub type Headers = Vec<(String, String)>;

/// Immutable metadata for the current evaluation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HookContext {
    /// Selected hook.
    pub hook: Hook,
    /// OpenShell request correlation ID.
    pub request_id: String,
    /// OpenShell sandbox identity.
    pub sandbox_id: String,
    /// Display name of the sandbox, which may be reused by OpenShell.
    pub sandbox: String,
    /// Display name of the originating workspace.
    pub workspace: String,
    /// Phase advertised by the OpenShell middleware binding.
    pub binding_phase: Code,
    /// Name under which OpenShell registered the service.
    pub middleware_name: String,
    /// Optional OpenShell attachment settings supplied to the check as data.
    pub config: Option<Json>,
    /// WebSocket session identity when present.
    pub session_id: Option<String>,
    /// Request method.
    pub method: String,
    /// Destination scheme.
    pub scheme: String,
    /// Destination host.
    pub host: String,
    /// Destination port.
    pub port: u32,
    /// Request path with no query string.
    pub path: String,
    /// Request query when provided. Response and upgrade hooks redact it.
    pub query: String,
    /// Originating process if OpenShell could resolve it.
    pub process: Option<Process>,
    /// HTTP response status, for response evaluations.
    pub status: Option<u32>,
    /// Filtered headers on the evaluated HTTP message.
    pub headers: Headers,
    /// Filtered originating request headers for responses.
    pub request_headers: Headers,
}

/// Supervisor-reported connection origin.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Process {
    /// Executable path.
    pub binary: String,
    /// Sandbox process ID.
    pub pid: u32,
    /// Executable paths of ancestors, nearest first.
    pub ancestors: Vec<String>,
}

/// A numeric value supplied by the hook, with its protocol name when known.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Code {
    /// Original numeric value, including values from newer peers.
    pub code: i32,
    /// Protocol enum name, when recognized.
    pub name: Option<String>,
}

/// Original body limits advertised by the hook.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BodyLimits {
    /// Maximum duplex chunk size.
    pub max_chunk_bytes: u64,
    /// Maximum complete body size.
    pub max_whole_body_bytes: u64,
    /// Idle timeout, when supplied.
    pub idle_timeout: Option<Duration>,
    /// Total output cap, when supplied.
    pub max_output_body_bytes: Option<u64>,
}

/// The components of the hook's protobuf duration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Duration {
    /// Whole seconds.
    pub seconds: i64,
    /// Nanosecond remainder.
    pub nanos: i32,
}

/// A body mode withheld by the hook and the reason it was withheld.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnavailableBodyMode {
    /// The body mode.
    pub mode: Code,
    /// Why this mode was withheld.
    pub reason: Code,
}

/// Whether a hook can offer decoded model-request inspection at preflight.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ModelInspection {
    /// Model decoding is available for eligible requests on this route.
    Available {
        /// Name of the Relay codec surface for the route.
        surface: String,
    },
    /// The check can choose raw inspection when a body mode permits it.
    Unavailable {
        /// Why decoded inspection is unavailable.
        reason: ModelInspectionFailure,
    },
}

/// Model interpretation alongside the original body or WebSocket text.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ModelBody {
    /// Successfully decoded using the provider codec.
    Decoded {
        /// Name of the Relay codec surface.
        surface: String,
        /// Decoded model request.
        request: Box<AnnotatedLlmRequest>,
    },
    /// Relay received bytes but could not provide a decoded view.
    Unavailable {
        /// Why the decoded view is unavailable.
        reason: ModelInspectionFailure,
    },
}

/// Why decoded inspection could not be offered or completed.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelInspectionFailure {
    /// The method does not use a model request body.
    UnsupportedMethod,
    /// The request route has no supported codec.
    UnsupportedRoute,
    /// The body is not eligible for model interpretation.
    UnsupportedRepresentation,
    /// OpenShell did not offer a bounded whole body.
    BodyUnavailable,
    /// The body is not a JSON object.
    InvalidJson,
    /// The route codec could not decode the provider request.
    DecodeFailed,
}

/// A single event in an evaluation. A duplex chunk is an arbitrary byte range.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "phase", rename_all = "snake_case")]
pub enum HookEvent {
    /// Select a permitted mode for an HTTP message.
    HttpHead {
        /// Maximum whole body size, when eligible.
        whole_body_limit: Option<u64>,
        /// Maximum duplex input/output chunk size, when eligible.
        duplex_chunk_limit: Option<u64>,
        /// Input size when declared.
        declared_body_bytes: Option<u64>,
        /// Protocol-owned codes explaining unavailable modes.
        unavailable_body_modes: Vec<String>,
        /// Original modes advertised by OpenShell, in order.
        permitted_body_modes: Vec<Code>,
        /// Each withheld mode and its reason.
        unavailable_body_mode_details: Vec<UnavailableBodyMode>,
        /// Original limits supplied by OpenShell, when present.
        limits: Option<BodyLimits>,
        /// Availability of decoded inspection for an HTTP request.
        model_inspection: Option<ModelInspection>,
    },
    /// Effective headers at the start of body input.
    HttpBegin {
        /// Headers in the order supplied by OpenShell.
        headers: Headers,
    },
    /// Complete buffered message body.
    HttpBody {
        /// Raw body bytes.
        data: Vec<u8>,
        /// Filtered trailers.
        trailers: Headers,
        /// Decoded view or explicit failure when model inspection was selected.
        model: Option<ModelBody>,
    },
    /// One streaming body chunk.
    HttpChunk {
        /// Raw chunk bytes.
        data: Vec<u8>,
    },
    /// End of the streaming input.
    HttpEnd {
        /// Filtered trailers.
        trailers: Headers,
    },
    /// Best-effort terminal HTTP notification.
    SessionEnd {
        /// Terminal reason.
        reason: Code,
        /// Protocol-error category, when supplied.
        protocol_error: Option<WebSocketProtocolError>,
    },
    /// Before contacting the WebSocket destination.
    WebSocketUpgrade {
        /// Requested application subprotocols.
        subprotocols: Vec<String>,
        /// Availability of decoded inspection for supported outbound model messages.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        model_inspection: Option<ModelInspection>,
    },
    /// After a successful upstream upgrade.
    WebSocketStart {
        /// Negotiated subprotocol, when present.
        subprotocol: Option<String>,
    },
    /// One complete sandbox-to-upstream text message.
    WebSocketText {
        /// Strictly increasing connection sequence.
        sequence: u64,
        /// Decoded UTF-8 message.
        text: String,
        /// Decoded request or explicit failure when model inspection was selected.
        /// Absent for raw inspection and messages that do not create model requests.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        model: Option<ModelBody>,
    },
    /// Binary logical payload when delivered by a WebSocket peer.
    WebSocketBinary {
        /// Strictly increasing connection sequence.
        sequence: u64,
        /// Original message bytes.
        data: Vec<u8>,
    },
    /// Best-effort notification before evaluation state is disposed.
    WebSocketEnd {
        /// OpenShell's terminal reason, including unrecognized numeric codes.
        reason: WebSocketEndReason,
        /// Protocol-error category when OpenShell included a detail message.
        protocol_error: Option<WebSocketProtocolError>,
    },
}

/// Why OpenShell ended a WebSocket middleware session.
pub type WebSocketEndReason = Code;

/// Domain of a protocol error reported by OpenShell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WebSocketProtocolError {
    /// The WebSocket protocol was violated.
    WebSocket,
    /// The middleware exchange protocol was violated.
    MiddlewareExchange,
    /// OpenShell provided a detail message with an unrecognized or unset domain.
    Unknown,
}

/// Input to a named check.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HookInput {
    /// Context supplied by the enforcement point.
    pub context: HookContext,
    /// Current protocol event.
    pub event: HookEvent,
    /// Bounded private state returned by the preceding check invocation.
    pub state: Vec<u8>,
}

/// A result valid for the corresponding event.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum HookDecision {
    /// Keep the input unchanged or acknowledge a notification.
    Allow,
    /// Inspect an eligible complete HTTP body.
    InspectBody,
    /// At HTTP preflight, inspect a complete request using its Relay model codec.
    /// At WebSocket upgrade, decode supported outbound model-request messages.
    InspectModelRequest,
    /// Replace a decoded HTTP body or WebSocket model request using its original codec.
    /// WebSocket event identity and routing fields must remain unchanged.
    ReplaceDecodedRequest {
        /// Edited decoded request.
        request: Box<AnnotatedLlmRequest>,
    },
    /// Inspect HTTP response body chunks when preflight provides a duplex chunk limit.
    /// Mutable streams permit replacements.
    InspectStream {
        /// Whether the check may change streamed bytes.
        mutable: bool,
    },
    /// Inspect outbound WebSocket text after a successful upgrade.
    InspectMessages,
    /// Reject the request, block response delivery, or deny an upgrade or message.
    Deny,
    /// Replace a whole HTTP body, a mutable response chunk, or a WebSocket binary message.
    /// At the end of a mutable response stream, emit final bytes.
    ReplaceBytes {
        /// Replacement bytes. An empty vector removes HTTP body bytes or sends an empty binary message.
        data: Vec<u8>,
    },
    /// Replace an outbound text message.
    ReplaceText {
        /// Replacement message, including an empty message.
        text: String,
    },
}

/// Output from a named check.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HookOutcome {
    /// Action to apply.
    pub decision: HookDecision,
    /// State to retain on this evaluation only.
    #[serde(default)]
    pub state: Vec<u8>,
}

/// An independently invoked check installed by a plugin component.
pub type HookCheck = Arc<
    dyn Fn(HookInput) -> Pin<Box<dyn Future<Output = crate::error::Result<HookOutcome>> + Send>>
        + Send
        + Sync,
>;
