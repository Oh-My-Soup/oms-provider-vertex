//! Immutable verbatim replay payload storage and typed envelopes for Vertex AI Gemini
//! `thoughtSignature` blocks and positional/explicit function call correlation metadata
//! (RFC-0001 v5 §4.4 Slot 1, R9, B4).

use oms_contracts::{ExecutionOwner, LogicalCallId, ProviderCallId, TurnId};
pub use oms_provider_support::{
    InMemoryReplayPayloadStore, ReplayPayloadStore, load_verified_payload, store_verified_payload,
};
use serde::{Deserialize, Serialize};

/// Kind of Vertex Gemini model output part carrying a verbatim `thoughtSignature`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VertexSignedPartKind {
    /// Thought summary part (`{"thought": true, "text": "...", "thoughtSignature": "..."}`).
    Thought,
    /// Visible model text part carrying a `thoughtSignature`.
    Text,
    /// Model `functionCall` part carrying a `thoughtSignature`.
    FunctionCall,
}

/// One verbatim wire piece of a streamed `Thought` or `Text` block, with the signature it
/// arrived with.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VertexSignedSegment {
    /// Exact text of this wire part (may be empty `""`, e.g. a trailing signed carrier chunk).
    pub text: String,
    /// Exact immutable `thoughtSignature` bytes that arrived on this piece, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thought_signature: Option<String>,
}

/// Single verbatim `thoughtSignature` record captured from a Vertex Gemini model turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VertexSignedPartRecord {
    /// Position among the logical items of the model turn that are sent back: signed items, and
    /// text and calls without a signature.
    pub part_index: usize,
    /// Part kind (`thought`, `text`, or `function_call`).
    pub kind: VertexSignedPartKind,
    /// Exact immutable `thoughtSignature` bytes (never reformatted, trimmed, or moved).
    /// When `segments` is non-empty, each segment carries its own optional signature and this
    /// field holds the first signature in the block.
    pub thought_signature: String,
    /// Exact text associated with a `Thought` or `Text` part (may be empty `""`).
    /// When `segments` is non-empty, this equals the concatenation of all segment texts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// Per-piece split of a streamed `Thought` or `Text` block when signed and unsigned pieces
    /// (or multiple signed pieces) arrived across chunks. Empty when the whole part carries
    /// `thought_signature` as a single wire part.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub segments: Vec<VertexSignedSegment>,
    /// Tool name when `kind == FunctionCall`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    /// Native explicit `functionCall.id`, if Vertex Gemini provided one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_call_id: Option<String>,
    /// [`LogicalCallId`] that the provider gave the call when `kind == FunctionCall`. The runtime
    /// numbers the calls of a session anew, so it does not identify the call in the history.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logical_call_id: Option<LogicalCallId>,
}

/// Durable payload for `ReplayMode::SignedBlock` attachments produced by `oms/provider-vertex`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VertexSignedBlocksPayload {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_id: Option<String>,
    pub turn_id: TurnId,
    #[serde(default)]
    pub covered_entries: Vec<u64>,
    pub parts: Vec<VertexSignedPartRecord>,
}

/// Correlation record persisted inside a durable `ReplayMode::CorrelationMetadata` attachment.
///
/// Captures BOTH explicit `functionCall.id` (when emitted by Vertex) AND sequential
/// `(call_ordinal, tool_name)` position for positional Vertex Gemini turns without fabricating IDs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VertexCallCorrelation {
    pub logical_call_id: LogicalCallId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_call_id: Option<ProviderCallId>,
    pub tool_name: String,
    pub call_ordinal: usize,
    pub execution_owner: ExecutionOwner,
}

/// Durable payload for `ReplayMode::CorrelationMetadata` attachments.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VertexCorrelationPayload {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_id: Option<String>,
    pub turn_id: TurnId,
    #[serde(default)]
    pub covered_entries: Vec<u64>,
    pub correlations: Vec<VertexCallCorrelation>,
}
