//! Google Vertex AI Gemini incremental UTF-8-safe SSE (`data: {...}`) & JSON parser,
//! verbatim `thoughtSignature` capture, safety/recitation/prohibited-content isolation,
//! `usageMetadata` extraction, and RFC-0001 B4 explicit/positional function-call correlation.

mod hooks;
mod pieces;
mod stream;
mod usage;

use std::collections::HashMap;

use oms_contracts::{
    ContentBlock, ContentDigest, ExecutionOwner, LogicalCallId, ModuleId,
    PROVIDER_ATTACHMENT_VERSION, ProviderCallId, ProviderEvent, ProviderFinishReason,
    ProviderTurnResult, ReplayAttachment, ReplayCompatibilityKey, ReplayMode, TokenUsage,
    ToolCallSpec, TurnId,
};
pub use oms_provider_support::is_sse_response;
use oms_provider_support::{
    EventGate, MAX_SSE_BODY_BYTES, SseBodyError, scrub_error_label, scrub_error_message,
};
use serde_json::{Value, json};
use tokio::sync::mpsc;

pub(crate) use self::stream::StreamFinishError;
pub use self::{
    hooks::VertexStreamHooks,
    stream::{
        VertexSseParser, parse_vertex_chunks, parse_vertex_chunks_with_hooks, parse_vertex_stream,
        parse_vertex_stream_with_hooks,
    },
};
use self::{
    hooks::{StreamHookState, emit_healed_flush, flush_healer_into_parts, ingest_healed_text_part},
    pieces::{
        ExplicitIdField, PartState, ThoughtOrigin, append_same_chunk_text_tail, append_text_part,
        append_thought_part, replay_segments,
    },
    stream::sse_limit_error,
    usage::parse_usage_metadata,
};
use crate::{
    config::{LogicalCallIdAllocator, PROVIDER_MODULE_ID},
    error::{ERROR_FORMAT, MalformedCorrelationKind, VertexError},
    replay::{
        ReplayPayloadStore, VertexCallCorrelation, VertexCorrelationPayload,
        VertexSignedBlocksPayload, VertexSignedPartKind, VertexSignedPartRecord,
        store_verified_payload,
    },
};

fn scrub_finish_reason_label(reason: &str) -> String {
    let scrubbed = scrub_error_label(reason);
    if scrubbed.chars().any(char::is_control) {
        scrubbed
            .chars()
            .map(|ch| if ch.is_control() { ' ' } else { ch })
            .collect()
    } else {
        scrubbed
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum VertexFinishReason {
    Stop,
    MaxTokens,
    Continuation,
    Safety(String),
    Malformed(String),
    BrokenOff(String),
}

impl VertexFinishReason {
    fn parse(reason: &str) -> Option<Self> {
        let reason = reason.trim();
        if reason.is_empty() || reason == "FINISH_REASON_UNSPECIFIED" {
            return None;
        }
        Some(match reason {
            "STOP" => Self::Stop,
            "MAX_TOKENS" => Self::MaxTokens,
            "CONTINUATION" => Self::Continuation,
            "MALFORMED_FUNCTION_CALL" | "MALFORMED_RESPONSE" | "UNEXPECTED_TOOL_CALL" => {
                Self::Malformed(reason.to_owned())
            }
            "SAFETY"
            | "RECITATION"
            | "PROHIBITED_CONTENT"
            | "BLOCKLIST"
            | "SPII"
            | "MODEL_ARMOR"
            | "IMAGE_SAFETY"
            | "IMAGE_RECITATION"
            | "IMAGE_PROHIBITED_CONTENT" => Self::Safety(reason.to_owned()),
            _ => Self::BrokenOff(scrub_finish_reason_label(reason)),
        })
    }

    fn provider_code(&self) -> &str {
        match self {
            Self::Stop => "STOP",
            Self::MaxTokens => "MAX_TOKENS",
            Self::Continuation => "CONTINUATION",
            Self::Safety(reason) | Self::Malformed(reason) | Self::BrokenOff(reason) => reason,
        }
    }

    const fn is_refusal(&self) -> bool {
        matches!(self, Self::Safety(_) | Self::Malformed(_))
    }

    const fn is_broken_off(&self) -> bool {
        matches!(self, Self::BrokenOff(_))
    }

    const fn provider_finish_reason(&self, has_host_tool_calls: bool) -> ProviderFinishReason {
        match self {
            Self::Safety(_) => ProviderFinishReason::ContentFilter,
            Self::Malformed(_) | Self::BrokenOff(_) => ProviderFinishReason::Error,
            Self::MaxTokens | Self::Continuation if !has_host_tool_calls => {
                ProviderFinishReason::Length
            }
            Self::Stop | Self::MaxTokens | Self::Continuation if has_host_tool_calls => {
                ProviderFinishReason::ToolCalls
            }
            Self::Stop => ProviderFinishReason::Stop,
            Self::MaxTokens | Self::Continuation => ProviderFinishReason::Length,
        }
    }
}

fn determine_finish_reason(
    has_host_tool_calls: bool,
    finish_reason: &VertexFinishReason,
) -> ProviderFinishReason {
    finish_reason.provider_finish_reason(has_host_tool_calls)
}

fn collect_aborted_assistant_content(parts: Vec<PartState>) -> Vec<ContentBlock> {
    let mut assistant_content = Vec::new();
    for part in parts {
        match part {
            PartState::Text { text, .. } => {
                if !text.is_empty() {
                    assistant_content.push(ContentBlock::Text { text });
                }
            }
            PartState::Thought { text, .. } => {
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

/// Contextual metadata needed to mint durable [`oms_contracts::ReplayAttachment`]s during Vertex
/// response parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseContext {
    pub turn_id: TurnId,
    pub covered_entries: Vec<u64>,
    pub base_projection_digest: ContentDigest,
    pub compatibility_key: ReplayCompatibilityKey,
    pub now_unix_ms: u64,
}

#[derive(Debug, Default)]
struct StreamAccumulator {
    acknowledged: bool,
    response_id: Option<String>,
    finish_reason: Option<VertexFinishReason>,
    prompt_block_reason: Option<String>,
    prompt_block_message: Option<String>,
    usage: Option<TokenUsage>,
    parts: Vec<PartState>,
    next_call_ordinal: usize,
    hooks: StreamHookState,
}

impl StreamAccumulator {
    fn with_hooks(hooks: VertexStreamHooks) -> Self {
        Self {
            hooks: StreamHookState::from_hooks(hooks),
            ..Self::default()
        }
    }

    /// Whether the last chunk of a reply has arrived.
    const fn has_end_marker(&self) -> bool {
        self.finish_reason.is_some() || self.prompt_block_reason.is_some()
    }
}

async fn process_sse_data(
    data: &str,
    acc: &mut StreamAccumulator,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    gate: &mut EventGate<'_>,
) -> Result<bool, VertexError> {
    let trimmed = data.trim();
    if trimmed.is_empty() {
        return Ok(false);
    }
    if trimmed == "[DONE]" {
        return Ok(true);
    }

    let chunk: Value = serde_json::from_str(trimmed).map_err(|error| {
        VertexError::MalformedResponse(format!("invalid Vertex SSE JSON chunk: {error}"))
    })?;
    ingest_chunk(acc, &chunk, ctx, id_alloc, gate).await?;
    Ok(false)
}

fn chunk_has_end_marker(chunk: &Value) -> bool {
    let prompt_blocked = chunk
        .pointer("/promptFeedback/blockReason")
        .and_then(Value::as_str)
        .map(str::trim)
        .is_some_and(|reason| !reason.is_empty() && reason != "BLOCK_REASON_UNSPECIFIED");
    prompt_blocked
        || chunk
            .pointer("/candidates/0/finishReason")
            .and_then(Value::as_str)
            .map(str::trim)
            .is_some_and(|reason| !reason.is_empty() && reason != "FINISH_REASON_UNSPECIFIED")
}

fn json_payload_has_end_marker(payload: &Value) -> bool {
    match payload {
        Value::Object(_) => chunk_has_end_marker(payload),
        Value::Array(chunks) => chunks.iter().any(chunk_has_end_marker),
        _ => false,
    }
}

fn json_payload_has_error(payload: &Value) -> bool {
    match payload {
        Value::Object(_) => payload.get("error").is_some_and(|error| !error.is_null()),
        Value::Array(chunks) => chunks
            .iter()
            .any(|chunk| chunk.get("error").is_some_and(|error| !error.is_null())),
        _ => false,
    }
}

/// Parse a non-streaming Vertex AI Gemini JSON response (single object or JSON chunk array).
pub async fn parse_vertex_body(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    replay_store: Option<&dyn ReplayPayloadStore>,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<ProviderTurnResult, VertexError> {
    parse_vertex_body_with_hooks(
        json_bytes,
        ctx,
        id_alloc,
        replay_store,
        VertexStreamHooks::default(),
        event_tx,
    )
    .await
}

/// Parse a non-streaming Vertex AI Gemini JSON response with optional [`VertexStreamHooks`].
pub async fn parse_vertex_body_with_hooks(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    replay_store: Option<&dyn ReplayPayloadStore>,
    hooks: VertexStreamHooks,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<ProviderTurnResult, VertexError> {
    let mut gate = EventGate::passthrough(event_tx);
    parse_vertex_body_with_gate(json_bytes, ctx, id_alloc, replay_store, hooks, &mut gate).await
}

pub(crate) async fn parse_vertex_body_with_gate(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    replay_store: Option<&dyn ReplayPayloadStore>,
    hooks: VertexStreamHooks,
    gate: &mut EventGate<'_>,
) -> Result<ProviderTurnResult, VertexError> {
    if json_bytes.len() > MAX_SSE_BODY_BYTES {
        return Err(sse_limit_error(SseBodyError::BodyTooLong {
            length: json_bytes.len(),
        }));
    }
    let payload: Value = serde_json::from_slice(json_bytes).map_err(|error| {
        VertexError::MalformedResponse(format!("invalid Vertex JSON response body: {error}"))
    })?;

    match &payload {
        Value::Object(_) => {}
        Value::Array(chunks) if chunks.is_empty() => {
            return Err(VertexError::MalformedResponse(
                "Vertex AI JSON response contained zero chunks".to_owned(),
            ));
        }
        Value::Array(chunks) if chunks.iter().all(Value::is_object) => {}
        Value::Array(_) => {
            return Err(VertexError::MalformedResponse(
                "expected every Vertex AI response chunk to be a JSON object".to_owned(),
            ));
        }
        _ => {
            return Err(VertexError::MalformedResponse(
                "expected JSON object or array for Vertex AI Gemini response".to_owned(),
            ));
        }
    }

    if !json_payload_has_end_marker(&payload) && !json_payload_has_error(&payload) {
        return Err(VertexError::IncompleteResponse(
            "Vertex AI JSON response ended before `finishReason`, so the reply is incomplete"
                .to_owned(),
        ));
    }

    let mut acc = StreamAccumulator::with_hooks(hooks);
    match &payload {
        Value::Object(_) => {
            ingest_chunk(&mut acc, &payload, ctx, id_alloc, gate).await?;
        }
        Value::Array(chunks) => {
            for chunk in chunks {
                ingest_chunk(&mut acc, chunk, ctx, id_alloc, gate).await?;
            }
        }
        _ => {
            return Err(VertexError::MalformedResponse(
                "expected JSON object or array for Vertex AI Gemini response".to_owned(),
            ));
        }
    }

    finalize_turn(acc, ctx, replay_store, gate).await
}

async fn ingest_chunk(
    acc: &mut StreamAccumulator,
    chunk: &Value,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    gate: &mut EventGate<'_>,
) -> Result<(), VertexError> {
    if !chunk.is_object() {
        return Err(VertexError::MalformedResponse(
            "expected Vertex AI response chunk to be a JSON object".to_owned(),
        ));
    }

    if let Some(err_obj) = chunk.get("error").filter(|error| !error.is_null()) {
        let (code, message) = ERROR_FORMAT.read_error(Some(err_obj), "Google Vertex AI API error");
        let retry_after = crate::provider::parse_google_retry_delay_value(chunk);
        return Err(VertexError::ProviderResponseFailed {
            code,
            message,
            retry_after,
        });
    }

    if let Some(resp_id) = chunk
        .get("responseId")
        .and_then(Value::as_str)
        .filter(|id| !id.trim().is_empty())
    {
        acc.response_id = Some(resp_id.to_owned());
    }
    ensure_acknowledged(acc, ctx, gate).await?;

    if let Some(pf) = chunk.get("promptFeedback") {
        if let Some(block_reason) = pf
            .get("blockReason")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|reason| !reason.is_empty() && *reason != "BLOCK_REASON_UNSPECIFIED")
        {
            acc.prompt_block_reason = Some(scrub_error_label(block_reason));
            acc.prompt_block_message = pf
                .get("blockReasonMessage")
                .and_then(Value::as_str)
                .map(scrub_error_message);
        }
    }

    if let Some(usage_val) = chunk.get("usageMetadata") {
        if let Some(usage) = parse_usage_metadata(usage_val) {
            acc.usage = Some(usage);
        }
    }

    if let Some(candidate) = chunk
        .get("candidates")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
    {
        if let Some(parts_arr) = candidate
            .pointer("/content/parts")
            .and_then(Value::as_array)
        {
            for (part_index, part) in parts_arr.iter().enumerate() {
                ingest_part(acc, part, part_index == 0, id_alloc, gate).await?;
            }
        }
        if let Some(reason) = candidate
            .get("finishReason")
            .and_then(Value::as_str)
            .and_then(VertexFinishReason::parse)
        {
            acc.finish_reason = Some(reason);
        }
    }

    Ok(())
}

async fn ingest_part(
    acc: &mut StreamAccumulator,
    part: &Value,
    continues_streamed_part: bool,
    id_alloc: &LogicalCallIdAllocator,
    gate: &mut EventGate<'_>,
) -> Result<(), VertexError> {
    let thought_sig = part
        .get("thoughtSignature")
        .and_then(Value::as_str)
        .filter(|signature| !signature.is_empty())
        .map(ToOwned::to_owned);

    if let Some(fc) = part.get("functionCall") {
        flush_healer_into_parts(acc, gate).await?;

        let logical_call_id = id_alloc.allocate()?;
        let call_ordinal = acc.next_call_ordinal;
        acc.next_call_ordinal += 1;

        let raw_name = fc
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();

        let explicit_id = match fc.get("id") {
            None | Some(Value::Null) => ExplicitIdField::Omitted,
            Some(Value::String(id)) => ExplicitIdField::Explicit(id.clone()),
            Some(_) => ExplicitIdField::Explicit(String::new()),
        };

        let arguments_json = fc
            .get("args")
            .cloned()
            .filter(|args| !args.is_null())
            .unwrap_or_else(|| json!({}));

        if let Ok(args_str) = serde_json::to_string(&arguments_json) {
            if !args_str.is_empty() && args_str != "{}" {
                send_gate_event(
                    gate,
                    ProviderEvent::ToolCallArgumentsDelta {
                        logical_call_id,
                        delta_json: args_str,
                    },
                )
                .await?;
            }
        }

        acc.parts.push(PartState::FunctionCall {
            logical_call_id,
            call_ordinal,
            raw_name,
            explicit_id,
            arguments_json,
            thought_signature: thought_sig,
        });
        return Ok(());
    }

    let is_thought = part.get("thought").and_then(Value::as_bool) == Some(true);
    if is_thought {
        flush_healer_into_parts(acc, gate).await?;

        let piece = part.get("text").and_then(Value::as_str).unwrap_or("");
        acc.hooks.inspect_thinking(piece)?;
        if !piece.is_empty() {
            send_gate_event(
                gate,
                ProviderEvent::ReasoningDelta {
                    delta: piece.to_owned(),
                },
            )
            .await?;
        }

        append_thought_part(&mut acc.parts, piece, thought_sig, ThoughtOrigin::Native);
        return Ok(());
    }

    if let Some(piece) = part.get("text").and_then(Value::as_str) {
        if acc.hooks.has_healer() {
            return ingest_healed_text_part(acc, piece, thought_sig, continues_streamed_part, gate)
                .await;
        }

        if !piece.is_empty() {
            send_gate_event(
                gate,
                ProviderEvent::TextDelta {
                    delta: piece.to_owned(),
                },
            )
            .await?;
        }
        append_text_part(&mut acc.parts, piece, thought_sig);
    }

    Ok(())
}

async fn complete_without_tools(
    response_id: Option<String>,
    assistant_content: Vec<ContentBlock>,
    finish_reason: ProviderFinishReason,
    usage: TokenUsage,
    has_usage: bool,
    diagnostic: (String, String),
    gate: &mut EventGate<'_>,
) -> Result<ProviderTurnResult, VertexError> {
    send_gate_event(
        gate,
        ProviderEvent::RefusalDiagnostic {
            message: diagnostic.0,
            provider_code: Some(diagnostic.1),
        },
    )
    .await?;
    if has_usage {
        send_gate_event(gate, ProviderEvent::UsageUpdate(usage)).await?;
    }
    let result = ProviderTurnResult {
        response_id,
        assistant_content,
        tool_calls: Vec::new(),
        finish_reason,
        usage,
        replay_attachments: Vec::new(),
        continuation: None,
    };
    send_gate_event(gate, ProviderEvent::Completed(result.clone())).await?;
    Ok(result)
}

async fn finalize_turn(
    mut acc: StreamAccumulator,
    ctx: &ParseContext,
    replay_store: Option<&dyn ReplayPayloadStore>,
    gate: &mut EventGate<'_>,
) -> Result<ProviderTurnResult, VertexError> {
    let usage = acc.usage.unwrap_or_default();
    let has_usage = acc.usage.is_some();

    // Safety / Recitation / Prohibited Content / Prompt-Block Isolation:
    if let Some(block_reason) = &acc.prompt_block_reason {
        let message = acc
            .prompt_block_message
            .as_deref()
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map_or_else(
                || format!("Vertex prompt blocked by safety filter ({block_reason})"),
                |detail| format!("Vertex prompt blocked ({block_reason}): {detail}"),
            );
        return complete_without_tools(
            acc.response_id,
            Vec::new(),
            ProviderFinishReason::ContentFilter,
            usage,
            has_usage,
            (message, block_reason.clone()),
            gate,
        )
        .await;
    }

    if let Some(reason) = acc
        .finish_reason
        .as_ref()
        .filter(|reason| reason.is_refusal())
    {
        let provider_code = reason.provider_code().to_owned();
        let message = format!("Vertex response isolated due to finishReason={provider_code}");
        return complete_without_tools(
            acc.response_id,
            Vec::new(),
            reason.provider_finish_reason(false),
            usage,
            has_usage,
            (message, provider_code),
            gate,
        )
        .await;
    }

    // Flush optional StreamMarkupHealer & ThinkingLoopDetector hooks on clean EOF.
    if let Some(tail) = acc.hooks.finish()? {
        emit_healed_flush(&mut acc, tail, gate).await?;
    } else {
        for pending_sig in acc.hooks.drain_pending_text_signatures() {
            append_text_part(&mut acc.parts, "", Some(pending_sig.signature));
        }
    }

    // A reply that was broken off (e.g. `OTHER`, `LANGUAGE`, `TOO_MANY_TOOL_CALLS`)
    // keeps arrived text and unsigned reasoning, but never proposes or executes tool calls
    // or produces replay attachments.
    if let Some(reason) = acc
        .finish_reason
        .as_ref()
        .filter(|reason| reason.is_broken_off())
    {
        let provider_code = reason.provider_code().to_owned();
        let assistant_content = collect_aborted_assistant_content(acc.parts);
        return complete_without_tools(
            acc.response_id,
            assistant_content,
            ProviderFinishReason::Error,
            usage,
            has_usage,
            (
                format!("Vertex response ended early with finishReason={provider_code}"),
                provider_code,
            ),
            gate,
        )
        .await;
    }

    // RFC-0001 B4: Validate all `functionCall` parts BEFORE emitting ToolCallProposed / Completed.
    validate_function_call_batch(&acc.parts)?;

    let mut assistant_content: Vec<ContentBlock> = Vec::new();
    let mut tool_calls: Vec<ToolCallSpec> = Vec::new();
    let mut signed_parts: Vec<VertexSignedPartRecord> = Vec::new();
    let mut correlations: Vec<VertexCallCorrelation> = Vec::new();
    let mut has_host_tool_calls = false;

    let mut part_index = 0usize;
    for part in acc.parts {
        let is_sent_back = match part {
            PartState::Thought { text, segments, .. } => {
                let first_sig = segments
                    .iter()
                    .find_map(|segment| segment.thought_signature.clone());
                let has_sig = first_sig.is_some();
                if let Some(sig) = &first_sig {
                    signed_parts.push(VertexSignedPartRecord {
                        part_index,
                        kind: VertexSignedPartKind::Thought,
                        thought_signature: sig.clone(),
                        text: Some(text.clone()),
                        segments: replay_segments(segments),
                        tool_name: None,
                        provider_call_id: None,
                        logical_call_id: None,
                    });
                }
                if !text.is_empty() || has_sig {
                    assistant_content.push(ContentBlock::Reasoning {
                        text,
                        signature: first_sig,
                    });
                }
                has_sig
            }

            PartState::Text { text, segments } => {
                let first_sig = segments
                    .iter()
                    .find_map(|segment| segment.thought_signature.clone());
                let has_sig = first_sig.is_some();
                if let Some(sig) = &first_sig {
                    signed_parts.push(VertexSignedPartRecord {
                        part_index,
                        kind: VertexSignedPartKind::Text,
                        thought_signature: sig.clone(),
                        text: Some(text.clone()),
                        segments: replay_segments(segments),
                        tool_name: None,
                        provider_call_id: None,
                        logical_call_id: None,
                    });
                }
                let non_empty = !text.is_empty();
                if non_empty {
                    assistant_content.push(ContentBlock::Text { text });
                }
                non_empty || has_sig
            }

            PartState::FunctionCall {
                logical_call_id,
                call_ordinal,
                raw_name,
                explicit_id,
                arguments_json,
                thought_signature,
            } => {
                let provider_call_id = match explicit_id {
                    ExplicitIdField::Omitted => None,
                    ExplicitIdField::Explicit(raw) => {
                        let trimmed = raw.trim();
                        Some(ProviderCallId::new(trimmed).map_err(|error| {
                            VertexError::MalformedNativeCorrelation {
                                kind: MalformedCorrelationKind::EmptyExplicitCallId,
                                logical_call_ids: vec![logical_call_id],
                                native_call_id: Some(scrub_error_label(trimmed)),
                                detail: format!("invalid explicit functionCall.id: {error}"),
                            }
                        })?)
                    }
                };

                if let Some(sig) = thought_signature {
                    signed_parts.push(VertexSignedPartRecord {
                        part_index,
                        kind: VertexSignedPartKind::FunctionCall,
                        thought_signature: sig,
                        text: None,
                        segments: Vec::new(),
                        tool_name: Some(raw_name.clone()),
                        provider_call_id: provider_call_id
                            .as_ref()
                            .map(|id| id.as_str().to_owned()),
                        logical_call_id: Some(logical_call_id),
                    });
                }

                correlations.push(VertexCallCorrelation {
                    logical_call_id,
                    provider_call_id: provider_call_id.clone(),
                    tool_name: raw_name.clone(),
                    call_ordinal,
                    execution_owner: ExecutionOwner::Host,
                });

                let spec = ToolCallSpec {
                    logical_call_id,
                    provider_call_id,
                    provider_item_id: None,
                    execution_owner: ExecutionOwner::Host,
                    tool_name: raw_name,
                    arguments_json,
                };
                has_host_tool_calls = true;
                assistant_content.push(ContentBlock::ToolCall(spec.clone()));
                tool_calls.push(spec);
                true
            }
        };
        part_index += usize::from(is_sent_back);
    }

    for spec in &tool_calls {
        send_gate_event(gate, ProviderEvent::ToolCallProposed(spec.clone())).await?;
    }

    if has_usage {
        send_gate_event(gate, ProviderEvent::UsageUpdate(usage)).await?;
    }

    let replay_attachments = build_replay_attachments(
        ctx,
        acc.response_id.as_deref(),
        signed_parts,
        correlations,
        replay_store,
    )?;
    for att in &replay_attachments {
        send_gate_event(gate, ProviderEvent::ReplayAttachmentProduced(att.clone())).await?;
    }

    let typed_finish_reason = acc.finish_reason.as_ref().ok_or_else(|| {
        VertexError::IncompleteResponse(
            "Vertex AI response reached finalization without `finishReason`".to_owned(),
        )
    })?;
    let finish_reason = determine_finish_reason(has_host_tool_calls, typed_finish_reason);

    let result = ProviderTurnResult {
        response_id: acc.response_id,
        assistant_content,
        tool_calls,
        finish_reason,
        usage,
        replay_attachments,
        continuation: None,
    };

    send_gate_event(gate, ProviderEvent::Completed(result.clone())).await?;
    Ok(result)
}

fn build_replay_attachments(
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

fn validate_function_call_batch(parts: &[PartState]) -> Result<(), VertexError> {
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

async fn ensure_acknowledged(
    acc: &mut StreamAccumulator,
    ctx: &ParseContext,
    gate: &mut EventGate<'_>,
) -> Result<(), VertexError> {
    if !acc.acknowledged {
        acc.acknowledged = true;
        send_gate_event(
            gate,
            ProviderEvent::RequestAcknowledged {
                response_id: acc.response_id.clone(),
                acknowledged_at_unix_ms: ctx.now_unix_ms,
            },
        )
        .await?;
    }
    Ok(())
}

pub(super) async fn send_gate_event(
    gate: &mut EventGate<'_>,
    event: ProviderEvent,
) -> Result<(), VertexError> {
    gate.send(event)
        .await
        .map_err(|_| VertexError::StreamReceiverClosed)
}

#[cfg(test)]
mod finish_tests {
    use oms_contracts::ProviderFinishReason::{
        self, ContentFilter, Error, Length, Stop, ToolCalls,
    };

    use super::{VertexFinishReason, determine_finish_reason};

    #[test]
    fn determine_finish_reason_gates_tool_calls_on_finish_reason() {
        let cases: &[(&str, ProviderFinishReason, ProviderFinishReason)] = &[
            ("STOP", ToolCalls, Stop),
            ("MAX_TOKENS", ToolCalls, Length),
            ("CONTINUATION", ToolCalls, Length),
            ("OTHER", Error, Error),
            ("LANGUAGE", Error, Error),
            ("TOO_MANY_TOOL_CALLS", Error, Error),
            ("UNKNOWN_REASON", Error, Error),
            ("SAFETY", ContentFilter, ContentFilter),
            ("RECITATION", ContentFilter, ContentFilter),
            ("MALFORMED_FUNCTION_CALL", Error, Error),
            ("UNEXPECTED_TOOL_CALL", Error, Error),
        ];
        for &(raw, expected_with_tools, expected_without_tools) in cases {
            let reason = VertexFinishReason::parse(raw).expect("typed finish reason");
            assert_eq!(
                determine_finish_reason(true, &reason),
                expected_with_tools,
                "has_host_tool_calls=true finish_reason={raw}"
            );
            assert_eq!(
                determine_finish_reason(false, &reason),
                expected_without_tools,
                "has_host_tool_calls=false finish_reason={raw}"
            );
        }
    }
}
