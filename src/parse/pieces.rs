//! Streamed part accumulation state and verbatim signed-segment helpers for Vertex AI Gemini
//! response parsing.

use oms_contracts::LogicalCallId;
use serde_json::Value;

use crate::replay::VertexSignedSegment;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum ExplicitIdField {
    Omitted,
    Explicit(String),
}

/// Distinguishes native Vertex `thought: true` parts from leaked reasoning routed out of visible
/// text by [`oms_provider_support::StreamMarkupHealer`] so healer-routed text can never coalesce
/// into or steal a verbatim `thoughtSignature` from native thought parts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ThoughtOrigin {
    Native,
    Healed,
}

#[derive(Debug, Clone)]
pub(super) struct TextPiece {
    pub(super) text: String,
    pub(super) thought_signature: Option<String>,
}

#[derive(Debug, Clone)]
pub(super) enum PartState {
    Thought {
        pieces: Vec<TextPiece>,
        origin: ThoughtOrigin,
    },
    Text {
        pieces: Vec<TextPiece>,
    },
    FunctionCall {
        logical_call_id: LogicalCallId,
        call_ordinal: usize,
        raw_name: String,
        explicit_id: ExplicitIdField,
        arguments_json: Value,
        thought_signature: Option<String>,
    },
}

pub(super) fn push_text_piece(
    pieces: &mut Vec<TextPiece>,
    piece: &str,
    thought_sig: Option<String>,
) {
    if piece.is_empty() && thought_sig.is_none() {
        return;
    }
    if thought_sig.is_none() {
        if let Some(last) = pieces
            .last_mut()
            .filter(|last| last.thought_signature.is_none())
        {
            last.text.push_str(piece);
            return;
        }
    }
    pieces.push(TextPiece {
        text: piece.to_owned(),
        thought_signature: thought_sig,
    });
}

pub(super) fn join_pieces(pieces: &[TextPiece]) -> String {
    let total_len: usize = pieces.iter().map(|piece| piece.text.len()).sum();
    let mut joined = String::with_capacity(total_len);
    for piece in pieces {
        joined.push_str(&piece.text);
    }
    joined
}

pub(super) fn pieces_to_segments(pieces: &[TextPiece]) -> Vec<VertexSignedSegment> {
    if pieces.len() <= 1 {
        Vec::new()
    } else {
        pieces
            .iter()
            .map(|piece| VertexSignedSegment {
                text: piece.text.clone(),
                thought_signature: piece.thought_signature.clone(),
            })
            .collect()
    }
}

pub(super) fn append_thought_part(
    parts: &mut Vec<PartState>,
    piece: &str,
    thought_sig: Option<String>,
    origin: ThoughtOrigin,
    allow_coalesce: bool,
) {
    // Keep consecutive streamed thought chunks of the same origin inside one logical Reasoning
    // block while preserving exact per-piece signature boundaries for replay (only coalescing
    // adjacent unsigned chunks so signed and unsigned pieces are never merged together).
    if allow_coalesce {
        if let Some(PartState::Thought {
            pieces,
            origin: existing_origin,
        }) = parts.last_mut()
        {
            if *existing_origin == origin {
                push_text_piece(pieces, piece, thought_sig);
                return;
            }
        }
    }
    if !piece.is_empty() || thought_sig.is_some() {
        parts.push(PartState::Thought {
            pieces: vec![TextPiece {
                text: piece.to_owned(),
                thought_signature: thought_sig,
            }],
            origin,
        });
    }
}

pub(super) fn append_text_part(
    parts: &mut Vec<PartState>,
    piece: &str,
    thought_sig: Option<String>,
    allow_coalesce: bool,
) {
    if allow_coalesce {
        if let Some(PartState::Text { pieces }) = parts.last_mut() {
            push_text_piece(pieces, piece, thought_sig);
            return;
        }
    }
    if !piece.is_empty() || thought_sig.is_some() {
        parts.push(PartState::Text {
            pieces: vec![TextPiece {
                text: piece.to_owned(),
                thought_signature: thought_sig,
            }],
        });
    }
}

/// Append a healer holdback suffix that came from the exact same signed wire chunk as the
/// trailing [`TextPiece`], avoiding synthetic signature duplication on flush.
pub(super) fn append_same_chunk_text_tail(
    parts: &mut [PartState],
    piece: &str,
    expected_sig: &str,
) -> bool {
    if let Some(PartState::Text { pieces }) = parts.last_mut() {
        if let Some(last) = pieces
            .last_mut()
            .filter(|last| last.thought_signature.as_deref() == Some(expected_sig))
        {
            last.text.push_str(piece);
            return true;
        }
    }
    false
}
