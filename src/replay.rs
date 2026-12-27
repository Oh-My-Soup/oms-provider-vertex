//! Immutable verbatim replay payload storage and typed envelopes for Vertex AI Gemini
//! `thoughtSignature` blocks and positional/explicit function call correlation metadata
//! (RFC-0001 v5 §4.4 Slot 1, R9, B4).

use oms_contracts::{ExecutionOwner, LogicalCallId, ProviderCallId, TurnId};
pub use oms_provider_support::{
    InMemoryReplayPayloadStore, ReplayPayloadStore, load_verified_payload, store_verified_payload,
};
use serde::{Deserialize, Deserializer, Serialize, de};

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

/// One verbatim wire segment of a streamed `Thought` or `Text` block.
///
/// Only the byte length is persisted because [`VertexSignedPartRecord::text`] already owns the
/// complete text. Deserialization also accepts the legacy `{ "text": ... }` representation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct VertexSignedSegment {
    /// UTF-8 byte length of this wire part (zero for an empty signed carrier).
    pub byte_len: usize,
    /// Exact immutable `thoughtSignature` bytes that arrived on this segment, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thought_signature: Option<String>,
}

impl<'de> Deserialize<'de> for VertexSignedSegment {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct WireSegment {
            #[serde(default)]
            byte_len: Option<usize>,
            #[serde(default)]
            text: Option<String>,
            #[serde(default)]
            thought_signature: Option<String>,
        }

        let wire = WireSegment::deserialize(deserializer)?;
        let byte_len = match (wire.byte_len, wire.text) {
            (Some(byte_len), None) => byte_len,
            (None, Some(text)) => text.len(),
            (Some(byte_len), Some(text)) if byte_len == text.len() => byte_len,
            (Some(_), Some(_)) => {
                return Err(de::Error::custom(
                    "signed segment byte_len does not match legacy text",
                ));
            }
            (None, None) => return Err(de::Error::missing_field("byte_len")),
        };
        Ok(Self {
            byte_len,
            thought_signature: wire.thought_signature,
        })
    }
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
    /// Segment records reference non-overlapping ranges of this string by UTF-8 byte length.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// Per-wire-part byte lengths and signatures for streamed `Thought` or `Text` blocks.
    /// Empty when the whole part carries `thought_signature` as a single wire part.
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

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::VertexSignedSegment;

    #[test]
    fn signed_segment_reads_legacy_text_and_writes_only_byte_length() {
        let segment: VertexSignedSegment = serde_json::from_value(json!({
            "text": "é",
            "thought_signature": "sig"
        }))
        .expect("legacy signed segment");
        assert_eq!(segment.byte_len, 2);
        assert_eq!(segment.thought_signature.as_deref(), Some("sig"));

        let encoded = serde_json::to_value(segment).expect("current signed segment");
        assert_eq!(encoded["byte_len"], 2);
        assert!(encoded.get("text").is_none());
    }
}
