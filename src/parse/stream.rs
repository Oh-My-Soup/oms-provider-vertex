//! Incremental UTF-8-safe SSE stream parser for Vertex AI Gemini `streamGenerateContent?alt=sse`.

use oms_contracts::{ProviderEvent, ProviderTurnResult};
use oms_provider_support::{EventGate, SseDecoder, SseUtf8Error};
use tokio::sync::mpsc;

use super::{ParseContext, StreamAccumulator, finalize_turn, process_sse_data};
use crate::{config::LogicalCallIdAllocator, error::VertexError, replay::ReplayPayloadStore};

/// Typed stream-finalization error separating premature EOF before `finishReason` (retryable
/// pre-delta) from fatal parse or B4 correlation errors.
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

        self.decoder.push(chunk);
        while let Some(frame) = self.decoder.next_frame().map_err(sse_utf8_error)? {
            if process_sse_data(&frame.data, &mut self.acc, ctx, id_alloc, gate).await? {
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
            if let Some(frame) = self
                .decoder
                .finish()
                .map_err(|err| StreamFinishError::Fatal(sse_utf8_error(err)))?
            {
                self.done = process_sse_data(&frame.data, &mut self.acc, ctx, id_alloc, gate)
                    .await
                    .map_err(StreamFinishError::Fatal)?;
            }
        }

        if !self.acc.seen_any_chunk {
            return Err(StreamFinishError::PrematureEof(
                VertexError::MalformedResponse(
                    "Google Vertex AI SSE stream contained zero response chunks".to_owned(),
                ),
            ));
        }

        if !self.done && !self.acc.has_end_marker() {
            return Err(StreamFinishError::PrematureEof(
                VertexError::MalformedResponse(
                    "Google Vertex AI SSE stream ended before `finishReason`, so the reply is incomplete"
                        .to_owned(),
                ),
            ));
        }

        finalize_turn(self.acc, ctx, replay_store, gate)
            .await
            .map_err(StreamFinishError::Fatal)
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
