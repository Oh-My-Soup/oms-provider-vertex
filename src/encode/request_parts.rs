//! Vertex Gemini multimodal `inlineData` part encoding, request-wide image byte budgeting,
//! tool-output formatting, and `generationConfig` construction with [`ModelRequestOptions`]
//! (RFC-0001 §4.4 Slot 1, `CS-34`, `CS-37`, `CS-85`).

use std::collections::HashMap;

use oms_contracts::{
    BlobRef, CanonicalMessage, ContentBlock, MessageRole, ModelRequestOptions, SamplingParams,
    ToolOutcome,
};
use oms_provider_support::{
    AllowedImageMime, ImageEncodeError, ImagePayloadResolver,
    resolve_and_encode_image_ref_with_limit,
};
use serde_json::{Map, Value, json};

use crate::{
    config::VertexGeminiConfig, error::VertexError, thinking::resolve_vertex_thinking_config,
};

/// Maximum number of `stopSequences` accepted by the Vertex AI Gemini `GenerateContent` API.
pub const MAX_VERTEX_STOP_SEQUENCES: usize = 5;

/// Maximum number of images in one request (`CS-37`):
/// <https://docs.cloud.google.com/gemini/platform/models/capabilities/image-understanding>
pub const MAX_VERTEX_REQUEST_IMAGES: usize = 3_000;

/// Maximum base64 size of all inline images in one request (`CS-37`).
///
/// A Flex request has at most 20 MB, so more than 3.2 MB stay free for text and tools:
/// <https://docs.cloud.google.com/gemini/platform/models/consumption-options/paygo/flex>
/// The other tiers accept more, but get the same limit, so that the tier does not change what the
/// model sees.
///
/// Images are budgeted newest-first. An image that does not fit into the rest of the budget
/// degrades cleanly to `[image_ref: <mime> <blob_ref>]` placeholder text, and smaller older images
/// are still sent.
pub const MAX_TOTAL_INLINE_IMAGE_BYTES: usize = 16 * 1024 * 1024;

/// Result of resolving one [`ContentBlock::ImageRef`] slot for wire encoding.
#[derive(Debug, Clone)]
pub(super) enum ResolvedImagePart {
    /// Resolved native Vertex Gemini `{"inlineData": {"mimeType": ..., "data": ...}}` part.
    Inline(Value),
    /// Placeholder text used when no resolver is configured, the blob is unavailable/oversized/empty,
    /// the image format is unsupported by Vertex Gemini (such as `image/gif` or legacy media types),
    /// or the request-wide image limits have been reached by newer images.
    Placeholder(String),
}

impl ResolvedImagePart {
    /// Convert into a Vertex content `parts` entry (`inlineData` or `{"text": ...}`).
    pub(super) fn into_content_part(self) -> Value {
        match self {
            Self::Inline(part) => part,
            Self::Placeholder(text) => json!({ "text": text }),
        }
    }
}

/// Stable coordinate of a [`ContentBlock::ImageRef`] inside `plan.messages`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct ImageSlotKey {
    pub(super) message: usize,
    pub(super) block: usize,
    pub(super) tool_result_part: Option<usize>,
}

/// Pre-resolved multimodal image table enforcing [`MAX_VERTEX_REQUEST_IMAGES`] and
/// [`MAX_TOTAL_INLINE_IMAGE_BYTES`] newest-first.
pub(super) enum RequestImagePlan {
    /// No [`ImagePayloadResolver`] was configured; every `ImageRef` degrades to placeholder text.
    NoResolver,
    /// All reachable `ImageRef` slots have been resolved or degraded into owned wire parts.
    Resolved(HashMap<ImageSlotKey, ResolvedImagePart>),
}

impl RequestImagePlan {
    /// Resolve all [`ContentBlock::ImageRef`] occurrences from `msg_start_idx..` newest-first.
    ///
    /// - When `image_resolver` is `None`, returns [`Self::NoResolver`] so every image degrades to
    ///   `[image_ref: ...]` placeholder text and sessions remain operable without a resolver.
    /// - When `image_resolver` is `Some`:
    ///   - Fails closed on SHA-256 digest mismatches.
    ///   - Degrades unsupported/disallowed MIME types (including `image/gif` and legacy
    ///     `application/octet-stream`), non-content-addressed `BlobRef`s, empty payloads,
    ///     missing/evicted blobs, and images beyond [`MAX_VERTEX_REQUEST_IMAGES`] or the rest of
    ///     [`MAX_TOTAL_INLINE_IMAGE_BYTES`] to placeholder text so session history never bricks
    ///     subsequent turns.
    pub(super) fn resolve(
        messages: &[CanonicalMessage],
        msg_start_idx: usize,
        image_resolver: Option<&dyn ImagePayloadResolver>,
    ) -> Result<Self, VertexError> {
        let Some(resolver) = image_resolver else {
            return Ok(Self::NoResolver);
        };

        let mut slots: Vec<(ImageSlotKey, &BlobRef, &str)> = Vec::new();
        for (msg_idx, msg) in messages.iter().enumerate().skip(msg_start_idx) {
            match msg.role {
                MessageRole::System | MessageRole::Developer | MessageRole::User => {
                    for (block_idx, block) in msg.content.iter().enumerate() {
                        match block {
                            ContentBlock::ImageRef {
                                blob_ref,
                                media_type,
                            } => slots.push((
                                ImageSlotKey {
                                    message: msg_idx,
                                    block: block_idx,
                                    tool_result_part: None,
                                },
                                blob_ref,
                                media_type,
                            )),
                            ContentBlock::ToolResult(result) => {
                                collect_tool_outcome_image_slots(
                                    msg_idx,
                                    block_idx,
                                    &result.outcome,
                                    &mut slots,
                                );
                            }
                            ContentBlock::Text { .. }
                            | ContentBlock::Reasoning { .. }
                            | ContentBlock::ToolCall(_)
                            | ContentBlock::ArtifactRef { .. }
                            | ContentBlock::Redacted { .. } => {}
                        }
                    }
                }
                MessageRole::Assistant => {}
                MessageRole::Tool => {
                    for (block_idx, block) in msg.content.iter().enumerate() {
                        if let ContentBlock::ToolResult(result) = block {
                            collect_tool_outcome_image_slots(
                                msg_idx,
                                block_idx,
                                &result.outcome,
                                &mut slots,
                            );
                        }
                    }
                }
            }
        }

        let mut encoded_slots = HashMap::with_capacity(slots.len());
        let mut remaining_encoded_bytes = MAX_TOTAL_INLINE_IMAGE_BYTES;
        let mut inline_images = 0usize;

        // The resolver gets the rest of the budget as its limit, so an image that does not fit is
        // neither read nor encoded, and takes nothing from older images.
        for (key, blob_ref, media_type) in slots.into_iter().rev() {
            let Ok(parsed_mime) = AllowedImageMime::parse(media_type) else {
                encoded_slots.insert(
                    key,
                    ResolvedImagePart::Placeholder(image_placeholder_text(blob_ref, media_type)),
                );
                continue;
            };
            if parsed_mime == AllowedImageMime::Gif || inline_images >= MAX_VERTEX_REQUEST_IMAGES {
                encoded_slots.insert(
                    key,
                    ResolvedImagePart::Placeholder(image_placeholder_text(blob_ref, media_type)),
                );
                continue;
            }

            let max_raw_bytes = remaining_encoded_bytes / 4 * 3;
            match resolve_and_encode_image_ref_with_limit(
                blob_ref,
                media_type,
                resolver,
                max_raw_bytes,
                None,
            ) {
                Ok(encoded) => {
                    inline_images += 1;
                    remaining_encoded_bytes =
                        remaining_encoded_bytes.saturating_sub(encoded.base64_data().len());
                    encoded_slots.insert(
                        key,
                        ResolvedImagePart::Inline(encoded.to_google_inline_data_block()),
                    );
                }
                Err(
                    ImageEncodeError::MissingPayload { .. }
                    | ImageEncodeError::PayloadTooLarge { .. }
                    | ImageEncodeError::UnsupportedMediaType { .. }
                    | ImageEncodeError::EmptyPayload { .. }
                    | ImageEncodeError::NotContentAddressed { .. },
                ) => {
                    encoded_slots.insert(
                        key,
                        ResolvedImagePart::Placeholder(image_placeholder_text(
                            blob_ref, media_type,
                        )),
                    );
                }
                Err(err @ ImageEncodeError::DigestMismatch(_)) => {
                    return Err(VertexError::ImageEncode(err));
                }
            }
        }

        Ok(Self::Resolved(encoded_slots))
    }

    /// Take ownership of the resolved part for `key` without cloning base64 image payloads.
    ///
    /// Returns placeholder text under [`Self::NoResolver`]; fails closed if a pre-resolved key is
    /// unexpectedly absent under [`Self::Resolved`].
    pub(super) fn take(
        &mut self,
        key: ImageSlotKey,
        blob_ref: &BlobRef,
        media_type: &str,
    ) -> Result<ResolvedImagePart, VertexError> {
        match self {
            Self::NoResolver => Ok(ResolvedImagePart::Placeholder(image_placeholder_text(
                blob_ref, media_type,
            ))),
            Self::Resolved(slots) => slots.remove(&key).ok_or_else(|| {
                VertexError::InvalidConfig(format!(
                    "internal encoder mismatch: missing pre-resolved image slot {key:?}"
                ))
            }),
        }
    }
}

fn collect_tool_outcome_image_slots<'a>(
    msg_idx: usize,
    block_idx: usize,
    outcome: &'a ToolOutcome,
    out: &mut Vec<(ImageSlotKey, &'a BlobRef, &'a str)>,
) {
    let ToolOutcome::Completed { output } = outcome else {
        return;
    };
    for (sub_idx, block) in output.content_blocks.iter().enumerate() {
        if let ContentBlock::ImageRef {
            blob_ref,
            media_type,
        } = block
        {
            out.push((
                ImageSlotKey {
                    message: msg_idx,
                    block: block_idx,
                    tool_result_part: Some(sub_idx),
                },
                blob_ref,
                media_type,
            ));
        }
    }
}

/// Canonical placeholder text emitted when an `ImageRef` cannot be sent inline.
pub(super) fn image_placeholder_text(blob_ref: &BlobRef, media_type: &str) -> String {
    format!("[image_ref: {media_type} {blob_ref}]")
}

/// Encoded Vertex `functionResponse.response` JSON object plus any resolved inline image parts.
pub(super) struct EncodedToolOutcome {
    pub(super) response: Value,
    pub(super) inline_images: Vec<(Option<String>, Value)>,
}

/// Single implementation encoding a canonical [`ToolOutcome`] into Vertex Gemini's
/// `functionResponse.response` JSON object plus any resolved native `inlineData` parts (`CS-85`).
///
/// When `next_image_label` is `Some`, each resolved inline image receives a sequential `[image N]`
/// label embedded both in `response.output` and paired with its returned `inlineData` part so
/// older Gemini models (which lack `functionResponse.parts`) can correlate images delivered in a
/// separate follow-up `user` turn.
pub(super) fn encode_tool_outcome_parts<E>(
    outcome: &ToolOutcome,
    mut resolve_image: impl FnMut(usize, &BlobRef, &str) -> Result<ResolvedImagePart, E>,
    mut next_image_label: Option<&mut usize>,
) -> Result<EncodedToolOutcome, E> {
    match outcome {
        ToolOutcome::Completed { output } => {
            let mut text_segments: Vec<String> = Vec::new();
            let mut inline_images: Vec<(Option<String>, Value)> = Vec::new();
            for (sub_idx, block) in output.content_blocks.iter().enumerate() {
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
                    } => match resolve_image(sub_idx, blob_ref, media_type)? {
                        ResolvedImagePart::Placeholder(placeholder) => {
                            text_segments.push(placeholder);
                        }
                        ResolvedImagePart::Inline(inline_part) => {
                            if let Some(counter) = next_image_label.as_deref_mut() {
                                *counter += 1;
                                let label = format!("[image {counter}]");
                                text_segments.push(label.clone());
                                inline_images.push((Some(label), inline_part));
                            } else {
                                inline_images.push((None, inline_part));
                            }
                        }
                    },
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
            } else if inline_images.len() == 1 {
                "Returned 1 image.".to_owned()
            } else if inline_images.len() > 1 {
                format!("Returned {} images.", inline_images.len())
            } else {
                String::new()
            };

            let response = if output.is_error {
                let non_empty = if text_value.trim().is_empty() {
                    "tool execution failed".to_owned()
                } else {
                    text_value
                };
                json!({ "error": non_empty })
            } else {
                json!({ "output": text_value })
            };

            Ok(EncodedToolOutcome {
                response,
                inline_images,
            })
        }
        ToolOutcome::Failed {
            error_code,
            message,
            retryable,
        } => {
            let non_empty = if message.trim().is_empty() {
                "tool execution failed"
            } else {
                message.as_str()
            };
            let code = if error_code.trim().is_empty() {
                "tool_failed"
            } else {
                error_code.as_str()
            };
            Ok(EncodedToolOutcome {
                response: json!({
                    "error": non_empty,
                    "status": "failed",
                    "error_code": code,
                    "retryable": retryable,
                }),
                inline_images: Vec::new(),
            })
        }
        ToolOutcome::Denied {
            reason,
            hard_denial,
        } => {
            let non_empty = if reason.trim().is_empty() {
                "tool execution denied"
            } else {
                reason.as_str()
            };
            Ok(EncodedToolOutcome {
                response: json!({
                    "error": non_empty,
                    "status": "denied",
                    "hard_denial": hard_denial,
                }),
                inline_images: Vec::new(),
            })
        }
        ToolOutcome::Cancelled {
            reason,
            non_execution_proven,
        } => {
            let non_empty = if reason.trim().is_empty() {
                "tool execution cancelled"
            } else {
                reason.as_str()
            };
            Ok(EncodedToolOutcome {
                response: json!({
                    "error": non_empty,
                    "status": "cancelled",
                    "non_execution_proven": non_execution_proven,
                }),
                inline_images: Vec::new(),
            })
        }
        ToolOutcome::OutcomeUnknown {
            reason,
            last_observed_state,
        } => {
            let non_empty = if reason.trim().is_empty() {
                "tool execution outcome unknown"
            } else {
                reason.as_str()
            };
            Ok(EncodedToolOutcome {
                response: json!({
                    "error": non_empty,
                    "status": "outcome_unknown",
                    "last_observed_state": last_observed_state,
                }),
                inline_images: Vec::new(),
            })
        }
    }
}

/// Build the Vertex Gemini `generationConfig` JSON object merging per-request
/// [`ModelRequestOptions::sampling`] overrides with [`VertexGeminiConfig`] defaults and
/// model-aware Gemini 2.5 `thinkingBudget` / Gemini 3+ `thinkingLevel` resolution.
///
/// Rejects more than [`MAX_VERTEX_STOP_SEQUENCES`] (5) stop sequences fail-closed.
pub(super) fn build_generation_config(
    config: &VertexGeminiConfig,
    effective_model: &str,
    request_options: Option<&ModelRequestOptions>,
) -> Result<Option<Value>, VertexError> {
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
        if stops.len() > MAX_VERTEX_STOP_SEQUENCES {
            return Err(VertexError::InvalidConfig(format!(
                "Vertex Gemini accepts at most {MAX_VERTEX_STOP_SEQUENCES} stop sequences, got {}",
                stops.len()
            )));
        }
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
        Ok(None)
    } else {
        Ok(Some(Value::Object(cfg)))
    }
}
