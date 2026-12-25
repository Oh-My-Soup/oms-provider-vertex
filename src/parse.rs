//! Google Vertex AI Gemini incremental UTF-8-safe SSE (`data: {...}`) & JSON parser,
//! verbatim `thoughtSignature` capture, safety/recitation/prohibited-content isolation,
//! `usageMetadata` extraction, and RFC-0001 B4 explicit/positional function-call correlation.

mod event_gate;
mod hooks;
mod metadata;

use oms_contracts::{
    ContentBlock, ContentDigest, ExecutionOwner, LogicalCallId, ProviderCallId, ProviderEvent,
    ProviderFinishReason, ProviderTurnResult, ReplayCompatibilityKey, TokenUsage, ToolCallSpec,
    TurnId,
};
pub use oms_provider_support::is_sse_response;
use oms_provider_support::{
    MAX_SSE_BODY_BYTES, MAX_SSE_LINE_BYTES, SseBodyError, SseDecoder, SseFrame, SseUtf8Error,
    scrub_error_label, scrub_error_message,
};
use serde_json::{Value, json};
use tokio::sync::mpsc;

pub(crate) use self::event_gate::{EventSink, PreDeltaEventGate, send_direct};
pub use self::hooks::VertexStreamHooks;
use self::{
    hooks::{StreamHookState, emit_healed_flush, flush_healer_into_parts, ingest_healed_text_part},
    metadata::{
        aborted_finish_reason, build_replay_attachments, collect_aborted_assistant_content,
        determine_finish_reason, is_malformed_finish_reason, is_safety_or_refusal_finish_reason,
        parse_usage_metadata, validate_function_call_batch,
    },
};
use crate::{
    config::LogicalCallIdAllocator,
    error::{ERROR_FORMAT, MalformedCorrelationKind, VertexError},
    replay::{
        ReplayPayloadStore, VertexCallCorrelation, VertexSignedPartKind, VertexSignedPartRecord,
    },
};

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

#[derive(Debug, Clone, PartialEq, Eq)]
enum ExplicitIdField {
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
enum PartState {
    Thought {
        text: String,
        thought_signature: Option<String>,
        origin: ThoughtOrigin,
    },
    Text {
        text: String,
        thought_signature: Option<String>,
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
    total_bytes: usize,
    current_line_bytes: usize,
}

impl VertexSseParser {
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct a parser with optional [`VertexStreamHooks`] (`StreamMarkupHealer` and/or
    /// `ThinkingLoopDetector`).
    pub fn with_hooks(hooks: VertexStreamHooks) -> Self {
        Self {
            decoder: SseDecoder::default(),
            acc: StreamAccumulator::with_hooks(hooks),
            done: false,
            total_bytes: 0,
            current_line_bytes: 0,
        }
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

        self.total_bytes = self.total_bytes.saturating_add(chunk.len());
        if self.total_bytes > MAX_SSE_BODY_BYTES {
            return Err(sse_limit_error(SseBodyError::BodyTooLong {
                length: self.total_bytes,
            }));
        }
        for &byte in chunk {
            if byte == b'\n' || byte == b'\r' {
                if self.current_line_bytes > MAX_SSE_LINE_BYTES {
                    return Err(sse_limit_error(SseBodyError::LineTooLong {
                        length: self.current_line_bytes,
                    }));
                }
                self.current_line_bytes = 0;
            } else {
                self.current_line_bytes = self.current_line_bytes.saturating_add(1);
            }
        }

        self.decoder.push(chunk);
        while let Some(frame) = self.decoder.next_frame().map_err(sse_utf8_error)? {
            if self.process_frame(&frame, ctx, id_alloc, sink).await? {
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
            if self.current_line_bytes > MAX_SSE_LINE_BYTES {
                return Err(sse_limit_error(SseBodyError::LineTooLong {
                    length: self.current_line_bytes,
                }));
            }
            if let Some(frame) = self.decoder.finish().map_err(sse_utf8_error)? {
                self.done = self.process_frame(&frame, ctx, id_alloc, sink).await?;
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

    async fn process_frame(
        &mut self,
        frame: &SseFrame<'_>,
        ctx: &ParseContext,
        id_alloc: &LogicalCallIdAllocator,
        sink: &mut EventSink<'_>,
    ) -> Result<bool, VertexError> {
        let length = frame.data.len();
        if length > MAX_SSE_LINE_BYTES {
            return Err(sse_limit_error(SseBodyError::FrameTooLong { length }));
        }
        process_sse_data(&frame.data, &mut self.acc, ctx, id_alloc, sink).await
    }
}

fn sse_limit_error(error: SseBodyError) -> VertexError {
    VertexError::MalformedResponse(error.describe("Google Vertex AI"))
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
    parse_vertex_chunks_with_hooks(
        chunks,
        ctx,
        id_alloc,
        replay_store,
        VertexStreamHooks::default(),
        event_tx,
    )
    .await
}

/// Parse a Vertex AI Gemini SSE chunk iterator with optional [`VertexStreamHooks`].
pub async fn parse_vertex_chunks_with_hooks<I, B>(
    chunks: I,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    replay_store: Option<&dyn ReplayPayloadStore>,
    hooks: VertexStreamHooks,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<ProviderTurnResult, VertexError>
where
    I: IntoIterator<Item = B>,
    B: AsRef<[u8]>,
{
    let mut parser = VertexSseParser::with_hooks(hooks);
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

/// Parse a complete Vertex AI Gemini SSE payload with optional [`VertexStreamHooks`].
pub async fn parse_vertex_stream_with_hooks(
    sse_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    replay_store: Option<&dyn ReplayPayloadStore>,
    hooks: VertexStreamHooks,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<ProviderTurnResult, VertexError> {
    if sse_bytes.len() > MAX_SSE_BODY_BYTES {
        return Err(sse_limit_error(SseBodyError::BodyTooLong {
            length: sse_bytes.len(),
        }));
    }
    parse_vertex_chunks_with_hooks([sse_bytes], ctx, id_alloc, replay_store, hooks, event_tx).await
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
    let mut sink = EventSink::Direct(event_tx);
    parse_vertex_body_with_sink(json_bytes, ctx, id_alloc, replay_store, hooks, &mut sink).await
}

pub(crate) async fn parse_vertex_body_with_sink(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    replay_store: Option<&dyn ReplayPayloadStore>,
    hooks: VertexStreamHooks,
    sink: &mut EventSink<'_>,
) -> Result<ProviderTurnResult, VertexError> {
    if json_bytes.len() > MAX_SSE_BODY_BYTES {
        return Err(sse_limit_error(SseBodyError::BodyTooLong {
            length: json_bytes.len(),
        }));
    }
    let payload: Value = serde_json::from_slice(json_bytes).map_err(|error| {
        VertexError::MalformedResponse(format!("invalid Vertex JSON response body: {error}"))
    })?;

    let mut acc = StreamAccumulator::with_hooks(hooks);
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
        flush_healer_into_parts(acc, sink).await?;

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
        flush_healer_into_parts(acc, sink).await?;

        let piece = part.get("text").and_then(Value::as_str).unwrap_or("");
        acc.hooks.inspect_thinking(piece)?;
        if !piece.is_empty() {
            sink.emit(ProviderEvent::ReasoningDelta {
                delta: piece.to_owned(),
            })
            .await?;
        }

        append_thought_part(
            &mut acc.parts,
            piece,
            thought_sig,
            ThoughtOrigin::Native,
            allow_coalesce,
        );
        return Ok(());
    }

    if let Some(piece) = part.get("text").and_then(Value::as_str) {
        if acc.hooks.has_healer() {
            return ingest_healed_text_part(acc, piece, thought_sig, allow_coalesce, sink).await;
        }

        if !piece.is_empty() {
            sink.emit(ProviderEvent::TextDelta {
                delta: piece.to_owned(),
            })
            .await?;
        }
        append_text_part(&mut acc.parts, piece, thought_sig, allow_coalesce);
    }

    Ok(())
}

fn append_thought_part(
    parts: &mut Vec<PartState>,
    piece: &str,
    thought_sig: Option<String>,
    origin: ThoughtOrigin,
    allow_coalesce: bool,
) {
    let can_coalesce = allow_coalesce
        && matches!(
            parts.last(),
            Some(PartState::Thought {
                thought_signature: existing_sig,
                origin: existing_origin,
                ..
            }) if *existing_origin == origin
                && (existing_sig.is_none() || existing_sig == &thought_sig)
        );

    if can_coalesce {
        if let Some(PartState::Thought {
            text,
            thought_signature,
            ..
        }) = parts.last_mut()
        {
            text.push_str(piece);
            if let Some(sig) = thought_sig {
                *thought_signature = Some(sig);
            }
        }
    } else {
        parts.push(PartState::Thought {
            text: piece.to_owned(),
            thought_signature: thought_sig,
            origin,
        });
    }
}

fn append_text_part(
    parts: &mut Vec<PartState>,
    piece: &str,
    thought_sig: Option<String>,
    allow_coalesce: bool,
) {
    let can_coalesce = allow_coalesce
        && matches!(
            parts.last(),
            Some(PartState::Text {
                thought_signature: existing_sig,
                ..
            }) if existing_sig.is_none() || existing_sig == &thought_sig
        );

    if can_coalesce {
        if let Some(PartState::Text {
            text,
            thought_signature,
        }) = parts.last_mut()
        {
            text.push_str(piece);
            if let Some(sig) = thought_sig {
                *thought_signature = Some(sig);
            }
        }
    } else if !piece.is_empty() || thought_sig.is_some() {
        parts.push(PartState::Text {
            text: piece.to_owned(),
            thought_signature: thought_sig,
        });
    }
}

async fn finalize_turn(
    mut acc: StreamAccumulator,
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

    // Flush optional StreamMarkupHealer & ThinkingLoopDetector hooks on clean EOF.
    if let Some(tail) = acc.hooks.finish()? {
        emit_healed_flush(&mut acc, tail, sink).await?;
    } else {
        for pending_sig in acc.hooks.drain_pending_text_signatures() {
            append_text_part(
                &mut acc.parts,
                "",
                Some(pending_sig.signature),
                pending_sig.allow_coalesce,
            );
        }
    }

    // A reply that was broken off (e.g. `OTHER`, `LANGUAGE`, `TOO_MANY_TOOL_CALLS`)
    // keeps arrived text and unsigned reasoning, but never proposes or executes tool calls
    // or produces replay attachments.
    if let Some(finish_reason) = aborted_finish_reason(acc.finish_reason.as_deref()) {
        let assistant_content = collect_aborted_assistant_content(acc.parts);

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
        let is_sent_back = match &part {
            PartState::Thought {
                thought_signature, ..
            } => thought_signature.is_some(),
            PartState::Text { .. } | PartState::FunctionCall { .. } => true,
        };
        match part {
            PartState::Thought {
                text,
                thought_signature,
                ..
            } => {
                if let Some(ref sig) = thought_signature {
                    signed_parts.push(VertexSignedPartRecord {
                        part_index,
                        kind: VertexSignedPartKind::Thought,
                        thought_signature: sig.clone(),
                        text: Some(text.clone()),
                        tool_name: None,
                        provider_call_id: None,
                        logical_call_id: None,
                    });
                }
                if !text.is_empty() || thought_signature.is_some() {
                    assistant_content.push(ContentBlock::Reasoning {
                        text,
                        signature: thought_signature,
                    });
                }
            }

            PartState::Text {
                text,
                thought_signature,
            } => {
                if let Some(ref sig) = thought_signature {
                    signed_parts.push(VertexSignedPartRecord {
                        part_index,
                        kind: VertexSignedPartKind::Text,
                        thought_signature: sig.clone(),
                        text: Some(text.clone()),
                        tool_name: None,
                        provider_call_id: None,
                        logical_call_id: None,
                    });
                }
                if !text.is_empty() {
                    assistant_content.push(ContentBlock::Text { text });
                }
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
            }
        }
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
