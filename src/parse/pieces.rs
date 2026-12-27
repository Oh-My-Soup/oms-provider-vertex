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

fn append_segment(
    text: &mut String,
    segments: &mut Vec<VertexSignedSegment>,
    piece: &str,
    thought_signature: Option<String>,
) {
    if piece.is_empty() && thought_signature.is_none() {
        return;
    }
    text.push_str(piece);
    if thought_signature.is_none() {
        if let Some(last) = segments
            .last_mut()
            .filter(|last| last.thought_signature.is_none())
        {
            last.byte_len += piece.len();
            return;
        }
    }
    segments.push(VertexSignedSegment {
        byte_len: piece.len(),
        thought_signature,
    });
}

#[derive(Debug, Clone)]
pub(super) enum PartState {
    Thought {
        text: String,
        segments: Vec<VertexSignedSegment>,
        origin: ThoughtOrigin,
    },
    Text {
        text: String,
        segments: Vec<VertexSignedSegment>,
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

pub(super) fn replay_segments(segments: Vec<VertexSignedSegment>) -> Vec<VertexSignedSegment> {
    if segments.len() <= 1 {
        Vec::new()
    } else {
        segments
    }
}

pub(super) fn append_thought_part(
    parts: &mut Vec<PartState>,
    piece: &str,
    thought_signature: Option<String>,
    origin: ThoughtOrigin,
) {
    if let Some(PartState::Thought {
        text,
        segments,
        origin: existing_origin,
    }) = parts.last_mut()
    {
        if *existing_origin == origin {
            append_segment(text, segments, piece, thought_signature);
            return;
        }
    }
    if !piece.is_empty() || thought_signature.is_some() {
        let mut text = String::with_capacity(piece.len());
        let mut segments = Vec::with_capacity(1);
        append_segment(&mut text, &mut segments, piece, thought_signature);
        parts.push(PartState::Thought {
            text,
            segments,
            origin,
        });
    }
}

pub(super) fn append_text_part(
    parts: &mut Vec<PartState>,
    piece: &str,
    thought_signature: Option<String>,
) {
    if let Some(PartState::Text { text, segments }) = parts.last_mut() {
        append_segment(text, segments, piece, thought_signature);
        return;
    }
    if !piece.is_empty() || thought_signature.is_some() {
        let mut text = String::with_capacity(piece.len());
        let mut segments = Vec::with_capacity(1);
        append_segment(&mut text, &mut segments, piece, thought_signature);
        parts.push(PartState::Text { text, segments });
    }
}

/// Append a healer holdback suffix that came from the exact same signed wire chunk as the
/// trailing signed segment, avoiding synthetic signature duplication on flush.
pub(super) fn append_same_chunk_text_tail(
    parts: &mut [PartState],
    piece: &str,
    expected_sig: &str,
) -> bool {
    if let Some(PartState::Text { text, segments }) = parts.last_mut() {
        if let Some(last) = segments
            .last_mut()
            .filter(|last| last.thought_signature.as_deref() == Some(expected_sig))
        {
            text.push_str(piece);
            last.byte_len += piece.len();
            return true;
        }
    }
    false
}
