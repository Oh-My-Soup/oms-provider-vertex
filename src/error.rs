//! Error definitions for `oms-provider-vertex` (RFC-0001 v5 §4.4 Slot 1, B4, B5, R19).

use std::{fmt, time::Duration};

use oms_contracts::{ContractError, LogicalCallId};
use oms_provider_support::{
    ErrorCodeField, ImageEncodeError, JsonErrorFormat, LogicalCallIdsExhausted,
    ReplayDigestMismatch, ThinkingLoopDetection, ThinkingLoopKind, UnresolvedContribution,
};
use oms_sdk::SdkError;
use thiserror::Error;

/// How the Vertex AI API reports errors.
pub(crate) const ERROR_FORMAT: JsonErrorFormat =
    JsonErrorFormat::new(ErrorCodeField::StatusOrNumber);

/// Classification of an RFC-0001 B4 malformed native correlation failure for Vertex Gemini `functionCall` parts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MalformedCorrelationKind {
    /// A `functionCall` omitted or sent an empty/whitespace `name`.
    MissingOrEmptyFunctionName,
    /// A `functionCall` included an explicit `id` field that was empty, whitespace, or invalid.
    EmptyExplicitCallId,
    /// Two or more `functionCall` parts in the same batch shared the same explicit `id`.
    DuplicateExplicitCallId,
}

impl fmt::Display for MalformedCorrelationKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingOrEmptyFunctionName => f.write_str("missing_or_empty_function_name"),
            Self::EmptyExplicitCallId => f.write_str("empty_explicit_call_id"),
            Self::DuplicateExplicitCallId => f.write_str("duplicate_explicit_call_id"),
        }
    }
}

/// Typed errors produced by [`crate::VertexGeminiProvider`], Vertex endpoint validation,
/// request encoding, verbatim `thoughtSignature` replay verification, and SSE/JSON parsing.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum VertexError {
    /// RFC-0001 B4: Provider batch contained malformed/empty function names or empty/colliding
    /// explicit `functionCall.id`s.
    ///
    /// Distinct internal [`LogicalCallId`]s are assigned for diagnostics, and the malformed
    /// batch is rejected BEFORE execution without fabricating synthetic native IDs.
    #[error("MalformedNativeCorrelation ({kind}): {detail}")]
    MalformedNativeCorrelation {
        kind: MalformedCorrelationKind,
        logical_call_ids: Vec<LogicalCallId>,
        native_call_id: Option<String>,
        detail: String,
    },

    /// Checked non-wrapping identifier counter overflowed `u64::MAX`.
    #[error("checked identifier overflow: {0}")]
    IdOverflow(String),

    /// Invalid Vertex configuration, traversal injection, embedded credential query parameter,
    /// or forbidden redirect policy (RFC-0001 R19, B5).
    #[error("invalid Google Vertex AI provider config: {0}")]
    InvalidConfig(String),

    /// Native GCP authentication chain, JWT signing, ADC parsing, or `OAuth2` exchange failure
    /// (secret-redacted per RFC-0001 R19).
    #[error("Google Vertex AI authentication error: {0}")]
    Auth(String),

    /// Runaway degenerate reasoning loop detected by [`oms_provider_support::ThinkingLoopDetector`]
    /// during streaming.
    #[error("Google Vertex AI reasoning loop detected ({kind}): {detection}")]
    ThinkingLoopDetected {
        detection: ThinkingLoopDetection,
        kind: ThinkingLoopKind,
    },

    /// HTTP credential broker returned a non-2xx status code.
    #[error("Google Vertex AI HTTP error {status} (code={provider_code:?}): {body_excerpt}")]
    HttpStatus {
        status: u16,
        provider_code: Option<String>,
        body_excerpt: String,
        retryable: bool,
        retry_after: Option<Duration>,
    },

    /// Provider emitted an explicit in-band JSON `error` payload.
    #[error("Google Vertex AI provider failed (code={code:?}): {message}")]
    ProviderResponseFailed {
        code: Option<String>,
        message: String,
        retry_after: Option<Duration>,
    },

    /// Response body or SSE stream was syntactically or semantically malformed.
    #[error("malformed Google Vertex AI payload: {0}")]
    MalformedResponse(String),

    /// Response stream ended before an explicit `finishReason`, leaving its outcome incomplete.
    #[error("incomplete Google Vertex AI response: {0}")]
    IncompleteResponse(String),

    /// Verbatim `thoughtSignature` or correlation replay payload failed digest verification.
    #[error("replay payload integrity error: {0}")]
    ReplayIntegrityError(String),

    /// A prompt contribution that the request must contain has no stored text.
    #[error(transparent)]
    UnresolvedContribution(#[from] UnresolvedContribution),

    /// Inline image MIME validation, size cap, digest verification, or payload resolution failed.
    #[error("image encoding error: {0}")]
    ImageEncode(#[from] ImageEncodeError),

    /// JSON encoding or decoding failure.
    #[error("JSON codec error: {0}")]
    Json(String),

    /// Downstream `mpsc::Sender<ProviderEvent>` receiver was dropped mid-stream.
    #[error("provider event stream receiver dropped")]
    StreamReceiverClosed,

    /// Underlying `oms-contracts` validation failure.
    #[error("contract error: {0}")]
    Contract(#[from] ContractError),

    /// Underlying `oms-sdk` / `HttpCredentialBroker` transport or capability failure.
    #[error("broker error: {0}")]
    Broker(#[from] SdkError),
}

impl VertexError {
    /// Returns `true` if this error is an RFC-0001 B4 malformed native correlation rejection.
    pub const fn is_malformed_native_correlation(&self) -> bool {
        matches!(self, Self::MalformedNativeCorrelation { .. })
    }

    /// Returns `true` if this error was raised by [`oms_provider_support::ThinkingLoopDetector`].
    pub const fn is_thinking_loop(&self) -> bool {
        matches!(self, Self::ThinkingLoopDetected { .. })
    }
}

impl From<LogicalCallIdsExhausted> for VertexError {
    fn from(error: LogicalCallIdsExhausted) -> Self {
        Self::IdOverflow(error.to_string())
    }
}

impl From<ReplayDigestMismatch> for VertexError {
    fn from(error: ReplayDigestMismatch) -> Self {
        Self::ReplayIntegrityError(error.to_string())
    }
}

impl From<VertexError> for SdkError {
    fn from(err: VertexError) -> Self {
        match err {
            VertexError::Broker(sdk_err) => sdk_err,
            VertexError::Contract(contract_err) => Self::Contract(contract_err),
            VertexError::InvalidConfig(msg) => Self::InvalidArgument(msg),
            VertexError::Auth(msg) => Self::CapabilityDenied(msg),
            VertexError::HttpStatus {
                status,
                retryable,
                retry_after,
                ref body_excerpt,
                ..
            } => {
                let context_overflow = is_vertex_context_overflow(status, body_excerpt);
                Self::ProviderRejected {
                    status,
                    retryable,
                    retry_after,
                    context_overflow,
                    message: err.to_string(),
                }
            }
            VertexError::ProviderResponseFailed {
                ref code,
                ref message,
                retry_after,
            } => {
                let status = vertex_error_code_status(code.as_deref());
                let retryable = crate::provider::is_retryable_vertex_error_code(code.as_deref());
                let context_overflow = is_vertex_context_overflow(status, message);
                Self::ProviderRejected {
                    status,
                    retryable,
                    retry_after,
                    context_overflow,
                    message: err.to_string(),
                }
            }
            VertexError::ImageEncode(img_err) => match img_err {
                ImageEncodeError::DigestMismatch(_) => Self::Internal(img_err.to_string()),
                ImageEncodeError::MissingPayload { .. } => Self::NotFound(img_err.to_string()),
                ImageEncodeError::UnsupportedMediaType { .. }
                | ImageEncodeError::EmptyPayload { .. }
                | ImageEncodeError::PayloadTooLarge { .. }
                | ImageEncodeError::NotContentAddressed { .. } => {
                    Self::InvalidArgument(img_err.to_string())
                }
            },
            VertexError::StreamReceiverClosed => {
                Self::Cancelled("provider event receiver dropped".to_owned())
            }
            VertexError::IncompleteResponse(message) => Self::connection_lost(message),
            VertexError::MalformedNativeCorrelation { .. }
            | VertexError::IdOverflow(_)
            | VertexError::ThinkingLoopDetected { .. }
            | VertexError::MalformedResponse(_)
            | VertexError::ReplayIntegrityError(_)
            | VertexError::UnresolvedContribution(_)
            | VertexError::Json(_) => Self::Internal(err.to_string()),
        }
    }
}

fn vertex_error_code_status(code: Option<&str>) -> u16 {
    let Some(raw) = code.map(str::trim).filter(|text| !text.is_empty()) else {
        return 500;
    };
    if let Ok(status) = raw.parse::<u16>() {
        return status;
    }
    match raw.to_ascii_uppercase().as_str() {
        "INVALID_ARGUMENT" | "FAILED_PRECONDITION" | "OUT_OF_RANGE" => 400,
        "UNAUTHENTICATED" => 401,
        "PERMISSION_DENIED" => 403,
        "NOT_FOUND" => 404,
        "ABORTED" | "ALREADY_EXISTS" => 409,
        "RESOURCE_EXHAUSTED" => 429,
        "CANCELLED" => 499,
        "UNIMPLEMENTED" => 501,
        "UNAVAILABLE" | "OVERLOADED" => 503,
        "DEADLINE_EXCEEDED" => 504,
        _ => 500,
    }
}

pub(crate) fn is_vertex_context_overflow(status: u16, text: &str) -> bool {
    if status != 400 {
        return false;
    }

    let lower = text.to_ascii_lowercase();
    lower.contains("exceeds the maximum number of tokens")
        || lower.contains("input token count")
        || lower.contains("token count exceeds")
        || lower.contains("too many tokens")
        || lower.contains("context length")
        || lower.contains("context window")
}
