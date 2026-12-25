//! Finish-reason classification and `usageMetadata` parsing for Vertex AI Gemini responses.

use std::collections::HashMap;

use oms_contracts::{
    ContentBlock, LogicalCallId, ModuleId, PROVIDER_ATTACHMENT_VERSION, ProviderCallId,
    ProviderFinishReason, ReplayAttachment, ReplayMode, TokenUsage,
};
use oms_provider_support::scrub_error_label;
use serde_json::Value;

use super::{ExplicitIdField, ParseContext, PartState, join_pieces};
use crate::{
    config::PROVIDER_MODULE_ID,
    error::{MalformedCorrelationKind, VertexError},
    replay::{
        ReplayPayloadStore, VertexCallCorrelation, VertexCorrelationPayload,
        VertexSignedBlocksPayload, VertexSignedPartRecord, store_verified_payload,
    },
};

pub(super) fn is_safety_or_refusal_finish_reason(reason: &str) -> bool {
    matches!(
        reason,
        "SAFETY"
            | "RECITATION"
            | "PROHIBITED_CONTENT"
            | "BLOCKLIST"
            | "SPII"
            | "MODEL_ARMOR"
            | "IMAGE_SAFETY"
            | "IMAGE_RECITATION"
            | "IMAGE_PROHIBITED_CONTENT"
            | "MALFORMED_FUNCTION_CALL"
            | "MALFORMED_RESPONSE"
            | "UNEXPECTED_TOOL_CALL"
    )
}

pub(super) fn is_malformed_finish_reason(reason: &str) -> bool {
    matches!(
        reason,
        "MALFORMED_FUNCTION_CALL" | "MALFORMED_RESPONSE" | "UNEXPECTED_TOOL_CALL"
    )
}

/// Non-normal Gemini termination reasons (other than safety/refusal/malformed isolation)
/// that must never propose or execute tool calls or produce replay attachments.
pub(super) fn aborted_finish_reason(finish_reason: Option<&str>) -> Option<ProviderFinishReason> {
    match finish_reason? {
        "STOP" | "MAX_TOKENS" | "CONTINUATION" => None,
        reason if is_safety_or_refusal_finish_reason(reason) => None,
        // Every other reason, such as `OTHER`, `LANGUAGE`, or `TOO_MANY_TOOL_CALLS`,
        // means that the reply was broken off.
        _ => Some(ProviderFinishReason::Error),
    }
}

pub(super) fn determine_finish_reason(
    has_host_tool_calls: bool,
    finish_reason: Option<&str>,
) -> ProviderFinishReason {
    if let Some(reason) = finish_reason {
        if is_malformed_finish_reason(reason) {
            return ProviderFinishReason::Error;
        }
        if is_safety_or_refusal_finish_reason(reason) {
            return ProviderFinishReason::ContentFilter;
        }
    }
    if let Some(aborted) = aborted_finish_reason(finish_reason) {
        return aborted;
    }
    if has_host_tool_calls {
        return ProviderFinishReason::ToolCalls;
    }
    match finish_reason {
        Some("STOP") | None => ProviderFinishReason::Stop,
        Some("MAX_TOKENS" | "CONTINUATION") => ProviderFinishReason::Length,
        // Every other reason, such as `OTHER`, `LANGUAGE`, or `TOO_MANY_TOOL_CALLS`,
        // means that the reply was broken off.
        Some(_) => ProviderFinishReason::Error,
    }
}

/// Retain arrived text and unsigned reasoning for a broken-off reply while dropping any
/// `functionCall` parts and replay signatures.
pub(super) fn collect_aborted_assistant_content(parts: Vec<PartState>) -> Vec<ContentBlock> {
    let mut assistant_content = Vec::new();
    for part in parts {
        match part {
            PartState::Text { pieces } => {
                let text = join_pieces(&pieces);
                if !text.is_empty() {
                    assistant_content.push(ContentBlock::Text { text });
                }
            }
            PartState::Thought { pieces, .. } => {
                let text = join_pieces(&pieces);
                if !text.is_empty() {
                    assistant_content.push(ContentBlock::Reasoning {
                        text,
                        signature: None,
                    });
                }
            }
            PartState::FunctionCall { .. } => {}
        }
    }
    assistant_content
}

pub(super) fn parse_usage_metadata(val: &Value) -> Option<TokenUsage> {
    if !val.is_object() {
        return None;
    }
    let candidates = val
        .get("candidatesTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let thoughts = val
        .get("thoughtsTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let total = val
        .get("totalTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let prompt = val
        .get("promptTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| total.saturating_sub(candidates.saturating_add(thoughts)));
    let cached = val
        .get("cachedContentTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or(0)
        .min(prompt);

    Some(TokenUsage {
        input_tokens: prompt,
        output_tokens: candidates.saturating_add(thoughts),
        cached_input_tokens: cached,
        reasoning_tokens: thoughts,
    })
}

pub(super) fn build_replay_attachments(
    ctx: &ParseContext,
    response_id: Option<&str>,
    signed_parts: Vec<VertexSignedPartRecord>,
    correlations: Vec<VertexCallCorrelation>,
    replay_store: Option<&dyn ReplayPayloadStore>,
) -> Result<Vec<ReplayAttachment>, VertexError> {
    let owner = ModuleId::new(PROVIDER_MODULE_ID)?;
    let format_version = semver::Version::parse(PROVIDER_ATTACHMENT_VERSION)
        .unwrap_or_else(|_| semver::Version::new(0, 1, 0));

    let mut attachments = Vec::new();

    if !signed_parts.is_empty() {
        let payload = VertexSignedBlocksPayload {
            response_id: response_id.map(ToOwned::to_owned),
            turn_id: ctx.turn_id,
            covered_entries: ctx.covered_entries.clone(),
            parts: signed_parts,
        };
        let bytes =
            serde_json::to_vec(&payload).map_err(|error| VertexError::Json(error.to_string()))?;
        let payload_ref = store_verified_payload(replay_store, bytes)?;

        attachments.push(ReplayAttachment {
            owner: owner.clone(),
            format_version: format_version.clone(),
            scope: format!("turn:{}:thought_signatures", ctx.turn_id.as_u64()),
            covered_entries: ctx.covered_entries.clone(),
            base_projection_digest: ctx.base_projection_digest.clone(),
            compatibility_key: ctx.compatibility_key.clone(),
            payload_ref,
            replay_mode: ReplayMode::SignedBlock,
        });
    }

    if !correlations.is_empty() {
        let payload = VertexCorrelationPayload {
            response_id: response_id.map(ToOwned::to_owned),
            turn_id: ctx.turn_id,
            covered_entries: ctx.covered_entries.clone(),
            correlations,
        };
        let bytes =
            serde_json::to_vec(&payload).map_err(|error| VertexError::Json(error.to_string()))?;
        let payload_ref = store_verified_payload(replay_store, bytes)?;

        attachments.push(ReplayAttachment {
            owner,
            format_version,
            scope: format!("turn:{}:correlation_metadata", ctx.turn_id.as_u64()),
            covered_entries: ctx.covered_entries.clone(),
            base_projection_digest: ctx.base_projection_digest.clone(),
            compatibility_key: ctx.compatibility_key.clone(),
            payload_ref,
            replay_mode: ReplayMode::CorrelationMetadata,
        });
    }

    Ok(attachments)
}

pub(super) fn validate_function_call_batch(parts: &[PartState]) -> Result<(), VertexError> {
    let mut explicit_id_order: Vec<String> = Vec::new();
    let mut logical_ids_by_explicit: HashMap<String, Vec<LogicalCallId>> = HashMap::new();

    for part in parts {
        let PartState::FunctionCall {
            logical_call_id,
            raw_name,
            explicit_id,
            ..
        } = part
        else {
            continue;
        };

        if raw_name.trim().is_empty() {
            return Err(VertexError::MalformedNativeCorrelation {
                kind: MalformedCorrelationKind::MissingOrEmptyFunctionName,
                logical_call_ids: vec![*logical_call_id],
                native_call_id: match explicit_id {
                    ExplicitIdField::Explicit(id) if !id.trim().is_empty() => {
                        Some(scrub_error_label(id.trim()))
                    }
                    _ => None,
                },
                detail: format!(
                    "functionCall ({logical_call_id}) missing or empty function name; batch rejected before execution"
                ),
            });
        }

        if let ExplicitIdField::Explicit(raw_id) = explicit_id {
            let trimmed = raw_id.trim();
            if trimmed.is_empty() {
                return Err(VertexError::MalformedNativeCorrelation {
                    kind: MalformedCorrelationKind::EmptyExplicitCallId,
                    logical_call_ids: vec![*logical_call_id],
                    native_call_id: None,
                    detail: format!(
                        "functionCall `{}` ({logical_call_id}) supplied empty explicit id; batch rejected before execution",
                        scrub_error_label(raw_name)
                    ),
                });
            }
            if let Err(err) = ProviderCallId::new(trimmed) {
                return Err(VertexError::MalformedNativeCorrelation {
                    kind: MalformedCorrelationKind::EmptyExplicitCallId,
                    logical_call_ids: vec![*logical_call_id],
                    native_call_id: Some(scrub_error_label(trimmed)),
                    detail: format!(
                        "functionCall `{}` ({logical_call_id}) supplied invalid explicit id: {err}",
                        scrub_error_label(raw_name)
                    ),
                });
            }

            let entry = logical_ids_by_explicit
                .entry(trimmed.to_owned())
                .or_insert_with(|| {
                    explicit_id_order.push(trimmed.to_owned());
                    Vec::new()
                });
            entry.push(*logical_call_id);
        }
    }

    for native_id in explicit_id_order {
        if let Some(logical_ids) = logical_ids_by_explicit.get(&native_id) {
            if logical_ids.len() > 1 {
                return Err(VertexError::MalformedNativeCorrelation {
                    kind: MalformedCorrelationKind::DuplicateExplicitCallId,
                    logical_call_ids: logical_ids.clone(),
                    native_call_id: Some(scrub_error_label(&native_id)),
                    detail: format!(
                        "duplicate explicit Vertex functionCall.id `{}` across {} calls ({:?}); batch rejected before execution",
                        scrub_error_label(&native_id),
                        logical_ids.len(),
                        logical_ids
                    ),
                });
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use oms_contracts::ProviderFinishReason::{
        self, ContentFilter, Error, Length, Stop, ToolCalls,
    };

    use super::determine_finish_reason;

    #[test]
    fn determine_finish_reason_gates_tool_calls_on_finish_reason() {
        let cases: &[(Option<&str>, ProviderFinishReason, ProviderFinishReason)] = &[
            (None, ToolCalls, Stop),
            (Some("STOP"), ToolCalls, Stop),
            (Some("MAX_TOKENS"), ToolCalls, Length),
            (Some("CONTINUATION"), ToolCalls, Length),
            (Some("OTHER"), Error, Error),
            (Some("LANGUAGE"), Error, Error),
            (Some("TOO_MANY_TOOL_CALLS"), Error, Error),
            (Some("UNKNOWN_REASON"), Error, Error),
            (Some(""), Error, Error),
            (Some("SAFETY"), ContentFilter, ContentFilter),
            (Some("RECITATION"), ContentFilter, ContentFilter),
            (Some("MALFORMED_FUNCTION_CALL"), Error, Error),
            (Some("UNEXPECTED_TOOL_CALL"), Error, Error),
        ];
        for &(reason, expected_with_tools, expected_without_tools) in cases {
            assert_eq!(
                determine_finish_reason(true, reason),
                expected_with_tools,
                "has_host_tool_calls=true finish_reason={reason:?}"
            );
            assert_eq!(
                determine_finish_reason(false, reason),
                expected_without_tools,
                "has_host_tool_calls=false finish_reason={reason:?}"
            );
        }
    }
}
