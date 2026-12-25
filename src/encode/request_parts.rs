//! Vertex Gemini multimodal `inlineData` part encoding, tool-output image extraction,
//! and `generationConfig` construction with Wave 0 [`ModelRequestOptions`].

use oms_contracts::{BlobRef, ContentBlock, ModelRequestOptions, SamplingParams, ToolOutcome};
use oms_provider_support::{
    ImagePayloadResolver, resolve_and_encode_image_ref, validate_image_media_type,
};
use serde_json::{Map, Value, json};

use crate::{
    config::VertexGeminiConfig, error::VertexError, thinking::resolve_vertex_thinking_config,
};

/// Resolve and wire-encode a canonical [`ContentBlock::ImageRef`] into a native Vertex Gemini
/// `{"inlineData": {"mimeType": ..., "data": ...}}` part object.
///
/// Fails closed if `media_type` is not in the allowlist, if no [`ImagePayloadResolver`] is
/// configured, if the blob is missing/empty/oversized, or if SHA-256 verification fails.
pub(super) fn encode_image_ref_part(
    blob_ref: &BlobRef,
    media_type: &str,
    image_resolver: Option<&dyn ImagePayloadResolver>,
) -> Result<Value, VertexError> {
    let Some(resolver) = image_resolver else {
        let _ = validate_image_media_type(media_type)?;
        return Err(VertexError::MissingImageResolver {
            blob_ref: blob_ref.clone(),
        });
    };
    let encoded = resolve_and_encode_image_ref(blob_ref, media_type, resolver, None)?;
    Ok(encoded.to_google_inline_data_block())
}

/// Encode a canonical [`ToolOutcome`] into a Vertex `functionResponse.response` JSON object plus
/// any resolved native `inlineData` parts for `ContentBlock::ImageRef` blocks inside the tool
/// output.
pub(super) fn encode_tool_outcome_with_images(
    outcome: &ToolOutcome,
    image_resolver: Option<&dyn ImagePayloadResolver>,
) -> Result<(Value, Vec<Value>), VertexError> {
    let ToolOutcome::Completed { output } = outcome else {
        return Ok((super::encode_tool_outcome(outcome), Vec::new()));
    };

    let has_images = output
        .content_blocks
        .iter()
        .any(|block| matches!(block, ContentBlock::ImageRef { .. }));
    if !has_images {
        return Ok((super::encode_tool_outcome(outcome), Vec::new()));
    }

    let mut text_segments: Vec<String> = Vec::new();
    let mut inline_image_parts: Vec<Value> = Vec::new();
    for block in &output.content_blocks {
        match block {
            ContentBlock::Text { text } => text_segments.push(text.clone()),
            ContentBlock::Redacted { reason, .. } => {
                text_segments.push(format!("[redacted: {reason}]"));
            }
            ContentBlock::ArtifactRef {
                blob_ref,
                media_type,
                label,
            } => {
                let display = label.as_deref().unwrap_or(blob_ref.as_str());
                text_segments.push(format!("[artifact: {display} ({media_type})]"));
            }
            ContentBlock::ImageRef {
                blob_ref,
                media_type,
            } => {
                inline_image_parts.push(encode_image_ref_part(
                    blob_ref,
                    media_type,
                    image_resolver,
                )?);
            }
            ContentBlock::Reasoning { .. }
            | ContentBlock::ToolCall(_)
            | ContentBlock::ToolResult(_) => {}
        }
    }

    let joined = text_segments.join("\n");
    let text_value = if !joined.trim().is_empty() {
        joined
    } else if !output.details_json.is_null() {
        serde_json::to_string(&output.details_json).unwrap_or_else(|_| "{}".to_owned())
    } else if output.is_error {
        "tool execution failed".to_owned()
    } else {
        String::new()
    };

    let response_obj = if output.is_error {
        let non_empty = if text_value.trim().is_empty() {
            "tool execution failed".to_owned()
        } else {
            text_value
        };
        json!({ "error": non_empty })
    } else {
        json!({ "output": text_value })
    };

    Ok((response_obj, inline_image_parts))
}

/// Build the Vertex Gemini `generationConfig` JSON object merging per-request
/// [`ModelRequestOptions::sampling`] overrides with [`VertexGeminiConfig`] defaults and
/// model-aware Gemini 2.5 `thinkingBudget` / Gemini 3+ `thinkingLevel` resolution.
pub(super) fn build_generation_config(
    config: &VertexGeminiConfig,
    effective_model: &str,
    request_options: Option<&ModelRequestOptions>,
) -> Option<Value> {
    let sampling = request_options.and_then(|opts| opts.sampling.as_ref());
    let mut cfg = Map::new();

    if let Some(temperature) = sampling.and_then(SamplingParams::temperature) {
        cfg.insert("temperature".to_owned(), json!(temperature));
    }
    if let Some(top_p) = sampling.and_then(SamplingParams::top_p) {
        cfg.insert("topP".to_owned(), json!(top_p));
    }
    if let Some(top_k) = sampling.and_then(SamplingParams::top_k) {
        cfg.insert("topK".to_owned(), json!(top_k));
    }
    if let Some(max_tokens) = sampling
        .and_then(SamplingParams::max_output_tokens)
        .or(config.max_output_tokens)
    {
        cfg.insert("maxOutputTokens".to_owned(), json!(max_tokens));
    }
    if let Some(stops) = sampling
        .map(SamplingParams::stop_sequences)
        .filter(|seqs| !seqs.is_empty())
    {
        cfg.insert("stopSequences".to_owned(), json!(stops));
    }

    let resolved_thinking = config.thinking.clone().or_else(|| {
        config.thinking_effort.and_then(|policy| {
            resolve_vertex_thinking_config(
                effective_model,
                policy,
                None,
                config.thinking_effort_ceiling,
            )
        })
    });

    if let Some(thinking) = resolved_thinking {
        let mut tc = Map::new();
        tc.insert(
            "includeThoughts".to_owned(),
            Value::Bool(thinking.include_thoughts),
        );
        if let Some(budget) = thinking.thinking_budget {
            tc.insert("thinkingBudget".to_owned(), json!(budget));
        }
        if let Some(level) = thinking.thinking_level {
            tc.insert(
                "thinkingLevel".to_owned(),
                Value::String(level.as_wire_str().to_owned()),
            );
        }
        cfg.insert("thinkingConfig".to_owned(), Value::Object(tc));
    }

    if cfg.is_empty() {
        None
    } else {
        Some(Value::Object(cfg))
    }
}
