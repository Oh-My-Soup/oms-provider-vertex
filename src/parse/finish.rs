//! Finish-reason classification and token-usage parsing for Vertex AI Gemini responses.

use oms_contracts::{ContentBlock, ProviderFinishReason, TokenUsage};
use serde_json::Value;

use super::pieces::{PartState, join_pieces};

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
