//! `oms-provider-vertex` — Google Vertex AI Gemini Streaming Provider for OMS v2
//! (Slot 1, RFC-0001 v5 §§4.3, 4.4 Slot 1, R9–R11, R19, B4, B5).
//!
//! # Key Guarantees
//! - `#![forbid(unsafe_code)]`
//! - **Regional / Global Vertex Routing & Strict Input Validation (`R19`)**: Supports
//!   `VertexLocation::Global` (`https://aiplatform.googleapis.com/v1/...`), regional
//!   endpoints (`https://{location}-aiplatform.googleapis.com/v1/...`), multi-region REP
//!   (`us`/`eu`), and validated Private Service Connect / VPC `endpoint_override` URLs.
//!   Rejects path traversal (`..`, `/`, `?`, `#`, whitespace) and `?key=` query parameters
//!   fail-closed.
//! - **Brokered `OAuth2` HTTP & Credential Isolation (`R19`, `B5`)**: Injects `OAuth2`
//!   `Authorization: Bearer <token>` exclusively at the [`oms_sdk::HttpCredentialBroker`]
//!   boundary via opaque [`oms_contracts::SecretHandleId`], supports optional
//!   `x-goog-user-project` quota project headers, and enforces `RedirectPolicy::DenyAll`.
//! - **Verbatim `thoughtSignature` Replay (`replay.rs`, `encode.rs`, `parse.rs`)**:
//!   Captures and replays byte-exact `thoughtSignature` values via SHA-256 verified durable
//!   `ReplayMode::SignedBlock` attachments, stripping foreign or mismatched attachments safely.
//! - **Explicit & Positional Function Correlation (`B4`)**: Handles both explicit
//!   `functionCall.id` (rejecting empty or duplicate non-empty explicit IDs fail-closed BEFORE
//!   execution) and positional id-less correlation via `ReplayMode::CorrelationMetadata`.
//! - **Safety / Recitation / Prohibited Content Isolation**: Isolates `SAFETY`, `RECITATION`,
//!   `PROHIBITED_CONTENT`, `MALFORMED_FUNCTION_CALL`, and `promptFeedback.blockReason` into
//!   `ProviderEvent::RefusalDiagnostic` rather than canonical replay.
//! - **UTF-8-Safe Chunked SSE Parsing**: Incrementally buffers raw bytes across network
//!   chunk boundaries so multi-byte UTF-8 characters split across frames decode losslessly.

#![forbid(unsafe_code)]

pub mod config;
pub mod encode;
pub mod error;
pub mod parse;
pub mod provider;
pub mod replay;

pub use config::{
    AtomicEpochProvider, Clock, DEFAULT_COMPAT_CLASS, DEFAULT_ENCODING_REV, DEFAULT_TIMEOUT_MS,
    DEFAULT_VERTEX_API_VERSION, DEFAULT_VERTEX_PUBLISHER, EpochProvider, EpochSnapshot, FixedClock,
    GOOGLE_VERTEX_API_FAMILY, LogicalCallIdAllocator, PROVIDER_ID, PROVIDER_MODULE_ID,
    PROVIDER_VERSION, StaticEpochProvider, SystemClock, VertexGeminiConfig, VertexLocation,
    VertexSafetySetting, VertexServiceTier, VertexThinkingConfig, VertexThinkingLevel,
    model_family, resolve_vertex_endpoint, validate_location_str, validate_model_id,
    validate_project_id, validate_publisher,
};
pub use encode::{
    ContributionResolver, EncodeOptions, EncodedVertexRequest, InMemoryContributionResolver,
    compute_projection_digest, effective_model, encode_function_declaration, encode_tool_outcome,
    encode_vertex_request, encode_vertex_request_with_options,
};
pub use error::{MalformedCorrelationKind, VertexError};
pub use oms_contracts::ProviderEvent as ProviderStreamEvent;
pub use oms_sdk::Provider as ModelProvider;
pub use parse::{
    ParseContext, VertexSseParser, is_sse_response, parse_vertex_body, parse_vertex_chunks,
    parse_vertex_stream,
};
pub use provider::VertexGeminiProvider;
pub use replay::{
    InMemoryReplayPayloadStore, ReplayPayloadStore, VertexCallCorrelation,
    VertexCorrelationPayload, VertexSignedBlocksPayload, VertexSignedPartKind,
    VertexSignedPartRecord, VertexSignedSegment, load_verified_payload, store_verified_payload,
};
