//! Google Vertex AI Gemini incremental UTF-8-safe SSE (`data: {...}`) & JSON parser,
//! verbatim `thoughtSignature` capture, safety/recitation/prohibited-content isolation,
//! `usageMetadata` extraction, and RFC-0001 B4 explicit/positional function-call correlation.

mod event_gate;
mod finish;

use std::collections::HashMap;

use oms_contracts::{
    ContentBlock, ContentDigest, ExecutionOwner, LogicalCallId, ModuleId,
    PROVIDER_ATTACHMENT_VERSION, ProviderCallId, ProviderEvent, ProviderFinishReason,
    ProviderTurnResult, ReplayAttachment, ReplayCompatibilityKey, ReplayMode, TokenUsage,
    ToolCallSpec, TurnId,
};
pub use oms_provider_support::is_sse_response;
use oms_provider_support::{SseDecoder, SseUtf8Error, scrub_error_label, scrub_error_message};
use serde_json::{Value, json};
use tokio::sync::mpsc;

pub(crate) use self::event_gate::{EventSink, PreDeltaEventGate, send_direct};
use self::finish::{
    aborted_finish_reason, determine_finish_reason, is_malformed_finish_reason,
    is_safety_or_refusal_finish_reason, parse_usage_metadata,
};
use crate::{
    config::{LogicalCallIdAllocator, PROVIDER_MODULE_ID},
    error::{ERROR_FORMAT, MalformedCorrelationKind, VertexError},
    replay::{
        ReplayPayloadStore, VertexCallCorrelation, VertexCorrelationPayload,
        VertexSignedBlocksPayload, VertexSignedPartKind, VertexSignedPartRecord,
        VertexSignedSegment, store_verified_payload,
    },
};

/// Contextual metadata needed to mint durable [`ReplayAttachment`]s during Vertex response parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseContext {
    pub turn_id: TurnId,
    pub covered_entries: Vec<u64>,
    pub base_projection_digest: ContentDigest,
    pub compatibility_key: ReplayCompatibilityKey,
    pub now_unix_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ExplicitIdField {
    Omitted,
    Explicit(String),
}

#[derive(Debug, Clone)]
struct TextPiece {
    text: String,
    thought_signature: Option<String>,
}

#[derive(Debug, Clone)]
enum PartState {
    Thought {
        pieces: Vec<TextPiece>,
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

fn push_text_piece(pieces: &mut Vec<TextPiece>, piece: &str, thought_sig: Option<String>) {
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

fn join_pieces(pieces: &[TextPiece]) -> String {
    let total_len: usize = pieces.iter().map(|piece| piece.text.len()).sum();
    let mut joined = String::with_capacity(total_len);
    for piece in pieces {
        joined.push_str(&piece.text);
    }
    joined
}

fn pieces_to_segments(pieces: &[TextPiece]) -> Vec<VertexSignedSegment> {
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

#[derive(Debug, Default)]
struct StreamAccumulator {
    acknowledged: bool,
    response_id: Option<String>,
    finish_reason: Option<String>,
    prompt_block_reason: Option<String>,
    prompt_block_message: Option<String>,
    usage: Option<TokenUsage>,
    parts: Vec<PartState>,
    next_call_ordinal: usize,
    seen_any_chunk: bool,
}

impl StreamAccumulator {
    /// Whether the last chunk of a reply has arrived.
    const fn has_end_marker(&self) -> bool {
        self.finish_reason.is_some() || self.prompt_block_reason.is_some()
    }
}

/// Incremental byte-buffered SSE parser for Vertex AI Gemini `streamGenerateContent?alt=sse`.
///
/// Buffers raw network bytes up to line ending boundaries before decoding UTF-8,
/// guaranteeing lossless decoding even when multi-byte UTF-8 characters are split right
/// across consecutive network frames or SSE chunks.
#[derive(Debug, Default)]
pub struct VertexSseParser {
    decoder: SseDecoder,
    acc: StreamAccumulator,
    done: bool,
}

impl VertexSseParser {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed an arbitrary raw byte chunk into the parser.
    ///
    /// Returns `Ok(true)` once `[DONE]` has been observed.
    pub async fn push_chunk(
        &mut self,
        chunk: &[u8],
        ctx: &ParseContext,
        id_alloc: &LogicalCallIdAllocator,
        event_tx: &mpsc::Sender<ProviderEvent>,
    ) -> Result<bool, VertexError> {
        let mut sink = EventSink::Direct(event_tx);
        self.push_chunk_with_sink(chunk, ctx, id_alloc, &mut sink)
            .await
    }

    pub(crate) async fn push_chunk_with_sink(
        &mut self,
        chunk: &[u8],
        ctx: &ParseContext,
        id_alloc: &LogicalCallIdAllocator,
        sink: &mut EventSink<'_>,
    ) -> Result<bool, VertexError> {
        if self.done || chunk.is_empty() {
            return Ok(self.done);
        }

        self.decoder.push(chunk);
        while let Some(frame) = self.decoder.next_frame().map_err(sse_utf8_error)? {
            if process_sse_data(&frame.data, &mut self.acc, ctx, id_alloc, sink).await? {
                self.done = true;
                break;
            }
        }
        Ok(self.done)
    }

    /// Flush any trailing buffered bytes/frame and finalize the turn (enforcing safety
    /// isolation and RFC-0001 B4 validation before emitting `ToolCallProposed` or `Completed`).
    pub async fn finish(
        self,
        ctx: &ParseContext,
        id_alloc: &LogicalCallIdAllocator,
        replay_store: Option<&dyn ReplayPayloadStore>,
        event_tx: &mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, VertexError> {
        let mut sink = EventSink::Direct(event_tx);
        self.finish_with_sink(ctx, id_alloc, replay_store, &mut sink)
            .await
    }

    pub(crate) async fn finish_with_sink(
        mut self,
        ctx: &ParseContext,
        id_alloc: &LogicalCallIdAllocator,
        replay_store: Option<&dyn ReplayPayloadStore>,
        sink: &mut EventSink<'_>,
    ) -> Result<ProviderTurnResult, VertexError> {
        if !self.done {
            if let Some(frame) = self.decoder.finish().map_err(sse_utf8_error)? {
                self.done =
                    process_sse_data(&frame.data, &mut self.acc, ctx, id_alloc, sink).await?;
            }
        }

        if !self.acc.seen_any_chunk {
            return Err(VertexError::MalformedResponse(
                "Google Vertex AI SSE stream contained zero response chunks".to_owned(),
            ));
        }

        if !self.done && !self.acc.has_end_marker() {
            return Err(VertexError::MalformedResponse(
                "Google Vertex AI SSE stream ended before `finishReason`, so the reply is incomplete"
                    .to_owned(),
            ));
        }

        finalize_turn(self.acc, ctx, replay_store, sink).await
    }
}

fn sse_utf8_error(error: SseUtf8Error) -> VertexError {
    let prefix = if error.in_last_line { "trailing " } else { "" };
    VertexError::MalformedResponse(format!(
        "{prefix}Vertex SSE line is not valid UTF-8: {}",
        error.line_error
    ))
}

/// Parse a Vertex AI Gemini `streamGenerateContent?alt=sse` stream from arbitrary byte chunks
/// (losslessly reassembling multi-byte UTF-8 characters split across network chunks).
pub async fn parse_vertex_chunks<I, B>(
    chunks: I,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    replay_store: Option<&dyn ReplayPayloadStore>,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<ProviderTurnResult, VertexError>
where
    I: IntoIterator<Item = B>,
    B: AsRef<[u8]>,
{
    let mut parser = VertexSseParser::new();
    for chunk in chunks {
        if parser
            .push_chunk(chunk.as_ref(), ctx, id_alloc, event_tx)
            .await?
        {
            break;
        }
    }
    parser.finish(ctx, id_alloc, replay_store, event_tx).await
}

/// Parse a complete Vertex AI Gemini SSE payload.
pub async fn parse_vertex_stream(
    sse_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    replay_store: Option<&dyn ReplayPayloadStore>,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<ProviderTurnResult, VertexError> {
    parse_vertex_chunks([sse_bytes], ctx, id_alloc, replay_store, event_tx).await
}

async fn process_sse_data(
    data: &str,
    acc: &mut StreamAccumulator,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    sink: &mut EventSink<'_>,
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
    ingest_chunk(acc, &chunk, ctx, id_alloc, sink).await?;
    Ok(false)
}

/// Parse a non-streaming Vertex AI Gemini JSON response (single object or JSON chunk array).
pub async fn parse_vertex_body(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    replay_store: Option<&dyn ReplayPayloadStore>,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<ProviderTurnResult, VertexError> {
    let mut sink = EventSink::Direct(event_tx);
    parse_vertex_body_with_sink(json_bytes, ctx, id_alloc, replay_store, &mut sink).await
}

pub(crate) async fn parse_vertex_body_with_sink(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    replay_store: Option<&dyn ReplayPayloadStore>,
    sink: &mut EventSink<'_>,
) -> Result<ProviderTurnResult, VertexError> {
    let payload: Value = serde_json::from_slice(json_bytes).map_err(|error| {
        VertexError::MalformedResponse(format!("invalid Vertex JSON response body: {error}"))
    })?;

    let mut acc = StreamAccumulator::default();
    match &payload {
        Value::Object(_) => {
            ingest_chunk(&mut acc, &payload, ctx, id_alloc, sink).await?;
        }
        Value::Array(chunks) => {
            for chunk in chunks {
                ingest_chunk(&mut acc, chunk, ctx, id_alloc, sink).await?;
            }
        }
        _ => {
            return Err(VertexError::MalformedResponse(
                "expected JSON object or array for Vertex AI Gemini response".to_owned(),
            ));
        }
    }

    if !acc.seen_any_chunk {
        return Err(VertexError::MalformedResponse(
            "Vertex AI JSON response contained zero chunks".to_owned(),
        ));
    }

    finalize_turn(acc, ctx, replay_store, sink).await
}

async fn ingest_chunk(
    acc: &mut StreamAccumulator,
    chunk: &Value,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    sink: &mut EventSink<'_>,
) -> Result<(), VertexError> {
    if !chunk.is_object() {
        return Err(VertexError::MalformedResponse(
            "expected Vertex AI response chunk to be a JSON object".to_owned(),
        ));
    }
    acc.seen_any_chunk = true;

    if let Some(err_obj) = chunk.get("error").filter(|error| !error.is_null()) {
        let (code, message) = ERROR_FORMAT.read_error(Some(err_obj), "Google Vertex AI API error");
        return Err(VertexError::ProviderResponseFailed { code, message });
    }

    if let Some(resp_id) = chunk
        .get("responseId")
        .and_then(Value::as_str)
        .filter(|id| !id.trim().is_empty())
    {
        acc.response_id = Some(resp_id.to_owned());
    }
    ensure_acknowledged(acc, ctx, sink).await?;

    if let Some(pf) = chunk.get("promptFeedback") {
        if let Some(block_reason) = pf
            .get("blockReason")
            .and_then(Value::as_str)
            .filter(|reason| !reason.trim().is_empty() && *reason != "BLOCK_REASON_UNSPECIFIED")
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
            for (part_idx, part) in parts_arr.iter().enumerate() {
                ingest_part(acc, part, part_idx == 0, id_alloc, sink).await?;
            }
        }
        if let Some(reason) = candidate
            .get("finishReason")
            .and_then(Value::as_str)
            .filter(|reason| !reason.trim().is_empty() && *reason != "FINISH_REASON_UNSPECIFIED")
        {
            acc.finish_reason = Some(reason.to_owned());
        }
    }

    Ok(())
}

async fn ingest_part(
    acc: &mut StreamAccumulator,
    part: &Value,
    allow_coalesce: bool,
    id_alloc: &LogicalCallIdAllocator,
    sink: &mut EventSink<'_>,
) -> Result<(), VertexError> {
    let thought_sig = part
        .get("thoughtSignature")
        .and_then(Value::as_str)
        .filter(|signature| !signature.is_empty())
        .map(ToOwned::to_owned);

    if let Some(fc) = part.get("functionCall") {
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
                sink.emit(ProviderEvent::ToolCallArgumentsDelta {
                    logical_call_id,
                    delta_json: args_str,
                })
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
        let piece = part.get("text").and_then(Value::as_str).unwrap_or("");
        if !piece.is_empty() {
            sink.emit(ProviderEvent::ReasoningDelta {
                delta: piece.to_owned(),
            })
            .await?;
        }

        // Keep consecutive streamed thought chunks inside one logical Reasoning block while
        // preserving exact per-piece signature boundaries for replay (only coalescing adjacent
        // unsigned chunks so signed and unsigned pieces are never merged together).
        if allow_coalesce {
            if let Some(PartState::Thought { pieces }) = acc.parts.last_mut() {
                push_text_piece(pieces, piece, thought_sig);
                return Ok(());
            }
        }
        if !piece.is_empty() || thought_sig.is_some() {
            acc.parts.push(PartState::Thought {
                pieces: vec![TextPiece {
                    text: piece.to_owned(),
                    thought_signature: thought_sig,
                }],
            });
        }
        return Ok(());
    }

    if let Some(piece) = part.get("text").and_then(Value::as_str) {
        if !piece.is_empty() {
            sink.emit(ProviderEvent::TextDelta {
                delta: piece.to_owned(),
            })
            .await?;
        }

        if allow_coalesce {
            if let Some(PartState::Text { pieces }) = acc.parts.last_mut() {
                push_text_piece(pieces, piece, thought_sig);
                return Ok(());
            }
        }
        if !piece.is_empty() || thought_sig.is_some() {
            acc.parts.push(PartState::Text {
                pieces: vec![TextPiece {
                    text: piece.to_owned(),
                    thought_signature: thought_sig,
                }],
            });
        }
    }

    Ok(())
}

async fn finalize_turn(
    acc: StreamAccumulator,
    ctx: &ParseContext,
    replay_store: Option<&dyn ReplayPayloadStore>,
    sink: &mut EventSink<'_>,
) -> Result<ProviderTurnResult, VertexError> {
    let usage = acc.usage.unwrap_or_default();
    let has_usage = acc.usage.is_some();

    // Safety / Recitation / Prohibited Content / Prompt-Block Isolation:
    if let Some(ref block_reason) = acc.prompt_block_reason {
        let msg = acc
            .prompt_block_message
            .as_deref()
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map_or_else(
                || format!("Vertex prompt blocked by safety filter ({block_reason})"),
                |detail| format!("Vertex prompt blocked ({block_reason}): {detail}"),
            );

        sink.emit(ProviderEvent::RefusalDiagnostic {
            message: msg,
            provider_code: Some(block_reason.clone()),
        })
        .await?;
        if has_usage {
            sink.emit(ProviderEvent::UsageUpdate(usage)).await?;
        }

        let result = ProviderTurnResult {
            response_id: acc.response_id,
            assistant_content: Vec::new(),
            tool_calls: Vec::new(),
            finish_reason: ProviderFinishReason::ContentFilter,
            usage,
            replay_attachments: Vec::new(),
            continuation: None,
        };
        sink.emit(ProviderEvent::Completed(result.clone())).await?;
        return Ok(result);
    }

    if let Some(ref reason) = acc.finish_reason {
        if is_safety_or_refusal_finish_reason(reason) {
            let msg = format!("Vertex response isolated due to finishReason={reason}");
            sink.emit(ProviderEvent::RefusalDiagnostic {
                message: msg,
                provider_code: Some(reason.clone()),
            })
            .await?;
            if has_usage {
                sink.emit(ProviderEvent::UsageUpdate(usage)).await?;
            }

            let finish_reason = if is_malformed_finish_reason(reason) {
                ProviderFinishReason::Error
            } else {
                ProviderFinishReason::ContentFilter
            };

            let result = ProviderTurnResult {
                response_id: acc.response_id,
                assistant_content: Vec::new(),
                tool_calls: Vec::new(),
                finish_reason,
                usage,
                replay_attachments: Vec::new(),
                continuation: None,
            };
            sink.emit(ProviderEvent::Completed(result.clone())).await?;
            return Ok(result);
        }
    }

    // A reply that was broken off (e.g. `OTHER`, `LANGUAGE`, `TOO_MANY_TOOL_CALLS`)
    // keeps arrived text and unsigned reasoning, but never proposes or executes tool calls
    // or produces replay attachments.
    if let Some(finish_reason) = aborted_finish_reason(acc.finish_reason.as_deref()) {
        let mut assistant_content: Vec<ContentBlock> = Vec::new();
        for part in acc.parts {
            match part {
                PartState::Text { pieces } => {
                    let text = join_pieces(&pieces);
                    if !text.is_empty() {
                        assistant_content.push(ContentBlock::Text { text });
                    }
                }
                PartState::Thought { pieces } => {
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

        if has_usage {
            sink.emit(ProviderEvent::UsageUpdate(usage)).await?;
        }

        let result = ProviderTurnResult {
            response_id: acc.response_id,
            assistant_content,
            tool_calls: Vec::new(),
            finish_reason,
            usage,
            replay_attachments: Vec::new(),
            continuation: None,
        };
        sink.emit(ProviderEvent::Completed(result.clone())).await?;
        return Ok(result);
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
            PartState::Thought { pieces } => {
                let text = join_pieces(&pieces);
                let first_sig = pieces
                    .iter()
                    .find_map(|piece| piece.thought_signature.clone());
                let has_sig = first_sig.is_some();
                if let Some(ref sig) = first_sig {
                    signed_parts.push(VertexSignedPartRecord {
                        part_index,
                        kind: VertexSignedPartKind::Thought,
                        thought_signature: sig.clone(),
                        text: Some(text.clone()),
                        segments: pieces_to_segments(&pieces),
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

            PartState::Text { pieces } => {
                let text = join_pieces(&pieces);
                let first_sig = pieces
                    .iter()
                    .find_map(|piece| piece.thought_signature.clone());
                let has_sig = first_sig.is_some();
                if let Some(ref sig) = first_sig {
                    signed_parts.push(VertexSignedPartRecord {
                        part_index,
                        kind: VertexSignedPartKind::Text,
                        thought_signature: sig.clone(),
                        text: Some(text.clone()),
                        segments: pieces_to_segments(&pieces),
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
        sink.emit(ProviderEvent::ToolCallProposed(spec.clone()))
            .await?;
    }

    if has_usage {
        sink.emit(ProviderEvent::UsageUpdate(usage)).await?;
    }

    let replay_attachments = build_replay_attachments(
        ctx,
        acc.response_id.as_deref(),
        signed_parts,
        correlations,
        replay_store,
    )?;
    for att in &replay_attachments {
        sink.emit(ProviderEvent::ReplayAttachmentProduced(att.clone()))
            .await?;
    }

    let finish_reason = determine_finish_reason(has_host_tool_calls, acc.finish_reason.as_deref());

    let result = ProviderTurnResult {
        response_id: acc.response_id,
        assistant_content,
        tool_calls,
        finish_reason,
        usage,
        replay_attachments,
        continuation: None,
    };

    sink.emit(ProviderEvent::Completed(result.clone())).await?;
    Ok(result)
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

async fn ensure_acknowledged(
    acc: &mut StreamAccumulator,
    ctx: &ParseContext,
    sink: &mut EventSink<'_>,
) -> Result<(), VertexError> {
    if !acc.acknowledged {
        acc.acknowledged = true;
        sink.emit(ProviderEvent::RequestAcknowledged {
            response_id: acc.response_id.clone(),
            acknowledged_at_unix_ms: ctx.now_unix_ms,
        })
        .await?;
    }
    Ok(())
}
