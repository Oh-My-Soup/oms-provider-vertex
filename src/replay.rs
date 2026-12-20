//! Immutable verbatim replay payload storage and typed envelopes for Vertex AI Gemini
//! `thoughtSignature` blocks and positional/explicit function call correlation metadata
//! (RFC-0001 v5 §4.4 Slot 1, R9, B4).

use crate::error::VertexError;
use oms_contracts::{
    BlobRef, ContentDigest, ExecutionOwner, LogicalCallId, ProviderCallId, TurnId,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::RwLock;

/// Content-addressed blob store used to persist and resolve immutable
/// [`oms_contracts::ReplayAttachment`] payloads referenced by [`BlobRef`].
pub trait ReplayPayloadStore: Send + Sync {
    /// Persist immutable raw payload bytes under `blob_ref`.
    fn store_bytes(&self, blob_ref: BlobRef, bytes: Vec<u8>);

    /// Load immutable raw payload bytes for `blob_ref`, if present.
    fn load_bytes(&self, blob_ref: &BlobRef) -> Option<Vec<u8>>;
}

/// Thread-safe in-memory [`ReplayPayloadStore`] keyed by content-addressed [`BlobRef`].
#[derive(Debug, Default)]
pub struct InMemoryReplayPayloadStore {
    blobs: RwLock<BTreeMap<BlobRef, Vec<u8>>>,
}

impl InMemoryReplayPayloadStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.blobs.read().map(|g| g.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn contains(&self, blob_ref: &BlobRef) -> bool {
        self.blobs
            .read()
            .map(|g| g.contains_key(blob_ref))
            .unwrap_or(false)
    }
}

impl ReplayPayloadStore for InMemoryReplayPayloadStore {
    fn store_bytes(&self, blob_ref: BlobRef, bytes: Vec<u8>) {
        if let Ok(mut guard) = self.blobs.write() {
            guard.insert(blob_ref, bytes);
        }
    }

    fn load_bytes(&self, blob_ref: &BlobRef) -> Option<Vec<u8>> {
        self.blobs
            .read()
            .ok()
            .and_then(|g| g.get(blob_ref).cloned())
    }
}

/// Content-address raw payload bytes with SHA-256 (`blob:sha256:<hex>`) and persist them
/// in `store` (if provided).
pub fn store_verified_payload(
    store: Option<&dyn ReplayPayloadStore>,
    bytes: Vec<u8>,
) -> Result<BlobRef, VertexError> {
    let digest = ContentDigest::sha256_of(&bytes);
    let blob_ref = BlobRef::new(format!("blob:sha256:{}", digest.as_hex()))?;
    if let Some(s) = store {
        s.store_bytes(blob_ref.clone(), bytes);
    }
    Ok(blob_ref)
}

/// Load raw payload bytes from `store` and verify SHA-256 integrity whenever `blob_ref`
/// carries a `blob:sha256:<hex>` content digest.
pub fn load_verified_payload(
    store: &dyn ReplayPayloadStore,
    blob_ref: &BlobRef,
) -> Result<Option<Vec<u8>>, VertexError> {
    let Some(bytes) = store.load_bytes(blob_ref) else {
        return Ok(None);
    };
    if let Some(expected_hex) = blob_ref.as_str().strip_prefix("blob:sha256:") {
        let actual = ContentDigest::sha256_of(&bytes);
        if actual.as_hex() != expected_hex {
            return Err(VertexError::ReplayIntegrityError(format!(
                "digest mismatch for {blob_ref}: expected {expected_hex}, got {}",
                actual.as_hex()
            )));
        }
    }
    Ok(Some(bytes))
}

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

/// Single verbatim `thoughtSignature` record captured from a Vertex Gemini model turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VertexSignedPartRecord {
    /// Original 0-based part position within the model turn.
    pub part_index: usize,
    /// Part kind (`thought`, `text`, or `function_call`).
    pub kind: VertexSignedPartKind,
    /// Exact immutable `thoughtSignature` bytes (never reformatted, trimmed, or moved).
    pub thought_signature: String,
    /// Exact text associated with a `Thought` or `Text` part (may be empty `""`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// Tool name when `kind == FunctionCall`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    /// Native explicit `functionCall.id`, if Vertex Gemini provided one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_call_id: Option<String>,
    /// Internal [`LogicalCallId`] when `kind == FunctionCall`.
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
