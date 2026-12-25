//! Optional streaming hooks integrating [`StreamMarkupHealer`] and [`ThinkingLoopDetector`]
//! from `oms-provider-support` into Vertex AI response parsing (Wave 2A `P1-04`).

use std::collections::VecDeque;

use oms_provider_support::{
    StreamHealChunk, StreamHealConfig, StreamMarkupHealer, ThinkingLoopConfig,
    ThinkingLoopDetector, ThinkingLoopKind,
};

use crate::error::VertexError;

/// Upper bound on queued `thoughtSignature` entries held while [`StreamMarkupHealer`] buffers
/// partial markup or thinking-only sections (`CS-37`).
const MAX_PENDING_TEXT_SIGNATURES: usize = 1_024;

/// Optional streaming defense hooks attached to [`crate::VertexGeminiProvider`] or
/// [`crate::VertexSseParser`].
///
/// Both hooks default to `None` to preserve 100% Wave 1 backwards compatibility; callers opt in
/// with [`Self::with_stream_heal`], [`Self::with_thinking_loop`], or [`Self::with_defaults`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VertexStreamHooks {
    /// Optional [`StreamHealConfig`] healing leaked reasoning tags (`<think>`, `<thinking>`,
    /// `<scratchpad>`, fenced thinking), Harmony control tokens, and `DSML` envelopes out of
    /// visible text deltas.
    pub stream_heal: Option<StreamHealConfig>,
    /// Optional [`ThinkingLoopConfig`] detecting runaway reasoning loops in streamed thinking
    /// deltas (both native Vertex `thought: true` parts and reasoning routed out of healed text).
    pub thinking_loop: Option<ThinkingLoopConfig>,
}

impl VertexStreamHooks {
    /// Construct empty hooks (both disabled — Wave 1 default).
    pub const fn new() -> Self {
        Self {
            stream_heal: None,
            thinking_loop: None,
        }
    }

    /// Construct hooks with both [`StreamHealConfig::default`] and [`ThinkingLoopConfig::default`]
    /// enabled.
    pub const fn with_defaults() -> Self {
        Self {
            stream_heal: Some(StreamHealConfig::new()),
            thinking_loop: Some(ThinkingLoopConfig::new()),
        }
    }

    /// Enable or disable [`StreamMarkupHealer`].
    pub const fn with_stream_heal(mut self, config: Option<StreamHealConfig>) -> Self {
        self.stream_heal = config;
        self
    }

    /// Enable or disable [`ThinkingLoopDetector`].
    pub const fn with_thinking_loop(mut self, config: Option<ThinkingLoopConfig>) -> Self {
        self.thinking_loop = config;
        self
    }
}

/// Active per-stream state driving optional [`StreamMarkupHealer`] and [`ThinkingLoopDetector`].
#[derive(Debug, Default)]
pub(super) struct StreamHookState {
    healer: Option<StreamMarkupHealer>,
    loop_detector: Option<ThinkingLoopDetector>,
    pending_text_signatures: VecDeque<String>,
}

impl StreamHookState {
    pub(super) fn from_hooks(hooks: VertexStreamHooks) -> Self {
        Self {
            healer: hooks.stream_heal.map(StreamMarkupHealer::with_config),
            loop_detector: hooks.thinking_loop.map(ThinkingLoopDetector::new),
            pending_text_signatures: VecDeque::new(),
        }
    }

    pub(super) const fn has_healer(&self) -> bool {
        self.healer.is_some()
    }

    /// Returns `true` while [`StreamMarkupHealer`] is holding back partial lookahead bytes or
    /// currently inside an open leaked thinking section.
    pub(super) fn is_healer_buffering(&self) -> bool {
        self.healer
            .as_ref()
            .is_some_and(|healer| healer.buffered_len() > 0 || healer.in_thinking())
    }

    /// Returns `true` when one or more `thoughtSignature` values are queued awaiting visible text
    /// or flush.
    pub(super) fn has_pending_text_signatures(&self) -> bool {
        !self.pending_text_signatures.is_empty()
    }

    /// Inspect a native `thought: true` delta with [`ThinkingLoopDetector`], failing closed on loop.
    pub(super) fn inspect_thinking(&mut self, delta: &str) -> Result<(), VertexError> {
        if delta.is_empty() {
            return Ok(());
        }
        if let Some(ref mut detector) = self.loop_detector {
            if let Some(detection) = detector.push(delta) {
                let kind = detector
                    .detection_kind()
                    .unwrap_or(ThinkingLoopKind::ExactCycle);
                return Err(VertexError::ThinkingLoopDetected { detection, kind });
            }
        }
        Ok(())
    }

    /// Push visible text through [`StreamMarkupHealer`] (if enabled) and inspect any routed
    /// reasoning delta with [`ThinkingLoopDetector`].
    pub(super) fn push_text(
        &mut self,
        piece: &str,
    ) -> Result<Option<StreamHealChunk>, VertexError> {
        let Some(ref mut healer) = self.healer else {
            return Ok(None);
        };
        let chunk = healer.push(piece);
        if !chunk.thinking_delta.is_empty() {
            self.inspect_thinking(&chunk.thinking_delta)?;
        }
        Ok(Some(chunk))
    }

    /// Enqueue a `thoughtSignature` received while [`StreamMarkupHealer`] buffered its text in
    /// FIFO order, returning an evicted oldest signature only if the bounded queue is at capacity.
    pub(super) fn stash_text_signature(&mut self, signature: String) -> Option<String> {
        let evicted = if self.pending_text_signatures.len() >= MAX_PENDING_TEXT_SIGNATURES {
            self.pending_text_signatures.pop_front()
        } else {
            None
        };
        self.pending_text_signatures.push_back(signature);
        evicted
    }

    /// Drain all stashed `thoughtSignature` values in chronological FIFO order.
    pub(super) fn drain_pending_text_signatures(&mut self) -> Vec<String> {
        self.pending_text_signatures.drain(..).collect()
    }

    /// Flush buffered text in [`StreamMarkupHealer`] (e.g. before a `thought`, `functionCall`, or
    /// trailing signature-only part), checking any flushed thinking delta for loops.
    pub(super) fn flush_healer(&mut self) -> Result<Option<StreamHealChunk>, VertexError> {
        let Some(ref mut healer) = self.healer else {
            return Ok(None);
        };
        let tail = healer.flush();
        if !tail.thinking_delta.is_empty() {
            self.inspect_thinking(&tail.thinking_delta)?;
        }
        Ok(Some(tail))
    }

    /// Flush both [`StreamMarkupHealer`] and [`ThinkingLoopDetector`] cleanly at stream EOF.
    pub(super) fn finish(&mut self) -> Result<Option<StreamHealChunk>, VertexError> {
        let tail = self.flush_healer()?;
        if let Some(ref mut detector) = self.loop_detector {
            if let Some(detection) = detector.flush() {
                let kind = detector
                    .detection_kind()
                    .unwrap_or(ThinkingLoopKind::ExactCycle);
                return Err(VertexError::ThinkingLoopDetected { detection, kind });
            }
        }
        Ok(tail)
    }
}
