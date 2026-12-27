//! Incremental UTF-8-safe SSE stream parser for Vertex AI Gemini `streamGenerateContent?alt=sse`.

use oms_contracts::{ProviderEvent, ProviderTurnResult};
use oms_provider_support::{
    EventGate, MAX_SSE_BODY_BYTES, MAX_SSE_LINE_BYTES, SseBodyError, SseDecoder, SseFrame,
    SseUtf8Error,
};
use serde_json::Value;
use tokio::sync::mpsc;

use super::{ParseContext, StreamAccumulator, VertexStreamHooks, finalize_turn, ingest_chunk};
use crate::{config::LogicalCallIdAllocator, error::VertexError, replay::ReplayPayloadStore};

/// Typed stream-finalization error separating premature EOF before `finishReason` (retryable
/// pre-delta) from fatal parse, SSE-limit, or B4 correlation errors.
pub(crate) enum StreamFinishError {
    PrematureEof(VertexError),
    Fatal(VertexError),
}

impl StreamFinishError {
    pub(crate) fn into_error(self) -> VertexError {
        match self {
            Self::PrematureEof(error) | Self::Fatal(error) => error,
        }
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
    previous_byte: Option<u8>,
    last_byte: Option<u8>,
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
            previous_byte: None,
            last_byte: None,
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
        let mut gate = EventGate::passthrough(event_tx);
        self.push_chunk_with_gate(chunk, ctx, id_alloc, &mut gate)
            .await
    }

    pub(crate) async fn push_chunk_with_gate(
        &mut self,
        chunk: &[u8],
        ctx: &ParseContext,
        id_alloc: &LogicalCallIdAllocator,
        gate: &mut EventGate<'_>,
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
            self.previous_byte = self.last_byte;
            self.last_byte = Some(byte);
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
            if self
                .process_frame(&frame, ctx, id_alloc, gate, false)
                .await?
            {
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
        let mut gate = EventGate::passthrough(event_tx);
        self.finish_with_gate(ctx, id_alloc, replay_store, &mut gate)
            .await
            .map_err(StreamFinishError::into_error)
    }

    pub(crate) async fn finish_with_gate(
        mut self,
        ctx: &ParseContext,
        id_alloc: &LogicalCallIdAllocator,
        replay_store: Option<&dyn ReplayPayloadStore>,
        gate: &mut EventGate<'_>,
    ) -> Result<ProviderTurnResult, StreamFinishError> {
        if !self.done {
            if self.current_line_bytes > MAX_SSE_LINE_BYTES {
                return Err(StreamFinishError::Fatal(sse_limit_error(
                    SseBodyError::LineTooLong {
                        length: self.current_line_bytes,
                    },
                )));
            }
            let frame_is_blank_line_terminated =
                self.last_byte == Some(b'\r') && matches!(self.previous_byte, Some(b'\n' | b'\r'));
            if let Some(frame) = self.decoder.finish().map_err(|err| {
                if err.truncated_bytes > 0 && !self.acc.has_end_marker() {
                    return StreamFinishError::PrematureEof(VertexError::IncompleteResponse(
                        "stream ended inside an SSE UTF-8 character".to_owned(),
                    ));
                }

                StreamFinishError::Fatal(sse_utf8_error(err))
            })? {
                self.done = self
                    .process_frame(&frame, ctx, id_alloc, gate, !frame_is_blank_line_terminated)
                    .await
                    .map_err(|err| match err {
                        VertexError::IncompleteResponse(_) => StreamFinishError::PrematureEof(err),
                        _ => StreamFinishError::Fatal(err),
                    })?;
            }
        }

        if !self.acc.has_end_marker() {
            return Err(StreamFinishError::PrematureEof(
                VertexError::IncompleteResponse(
                    "Google Vertex AI SSE stream ended before `finishReason`, so the reply is incomplete"
                        .to_owned(),
                ),
            ));
        }

        finalize_turn(self.acc, ctx, replay_store, gate)
            .await
            .map_err(StreamFinishError::Fatal)
    }

    async fn process_frame(
        &mut self,
        frame: &SseFrame<'_>,
        ctx: &ParseContext,
        id_alloc: &LogicalCallIdAllocator,
        gate: &mut EventGate<'_>,
        trailing: bool,
    ) -> Result<bool, VertexError> {
        let length = frame.data.len();
        if length > MAX_SSE_LINE_BYTES {
            return Err(sse_limit_error(SseBodyError::FrameTooLong { length }));
        }

        let data = frame.data.trim();
        if data.is_empty() {
            return Ok(false);
        }

        if data == "[DONE]" {
            return Ok(true);
        }

        let chunk: Value = serde_json::from_str(data).map_err(|error| {
            if trailing && error.is_eof() && !self.acc.has_end_marker() {
                return VertexError::IncompleteResponse("stream ended inside SSE JSON".to_owned());
            }

            VertexError::MalformedResponse(format!("invalid Vertex SSE JSON chunk: {error}"))
        })?;
        ingest_chunk(&mut self.acc, &chunk, ctx, id_alloc, gate).await?;
        Ok(false)
    }
}

pub(super) fn sse_limit_error(error: SseBodyError) -> VertexError {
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
    parse_vertex_stream_with_hooks(
        sse_bytes,
        ctx,
        id_alloc,
        replay_store,
        VertexStreamHooks::default(),
        event_tx,
    )
    .await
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
