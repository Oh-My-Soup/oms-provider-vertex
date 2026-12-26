//! Optional streaming hooks integrating [`StreamMarkupHealer`] and [`ThinkingLoopDetector`]
//! from `oms-provider-support` into Vertex AI response parsing.

use std::collections::VecDeque;

use oms_contracts::ProviderEvent;
use oms_provider_support::{
    EventGate, StreamHealChunk, StreamHealConfig, StreamMarkupHealer, ThinkingLoopConfig,
    ThinkingLoopDetector, ThinkingLoopKind,
};

use super::{
    StreamAccumulator, ThoughtOrigin, append_same_chunk_text_tail, append_text_part,
    append_thought_part, send_gate_event,
};
use crate::error::VertexError;

/// Upper bound on queued `thoughtSignature` entries held while [`StreamMarkupHealer`] buffers
/// partial markup or thinking-only sections (`CS-37`).
const MAX_PENDING_TEXT_SIGNATURES: usize = 1_024;

/// Optional streaming defense hooks attached to [`crate::VertexGeminiProvider`] or
/// [`crate::VertexSseParser`].
///
/// Both hooks default to `None` to preserve backwards-compatible raw passthrough by default;
/// callers opt in with [`Self::with_stream_heal`], [`Self::with_thinking_loop`], or
/// [`Self::with_defaults`].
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
    /// Construct empty hooks (both disabled by default).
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

/// A `thoughtSignature` queued while [`StreamMarkupHealer`] buffers partial lookahead bytes or an
/// open leaked-thinking section.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct PendingTextSignature {
    pub(super) signature: String,
    pub(super) allow_coalesce: bool,
    /// `true` only when this signature directly signed the current visible-text holdback buffer
    /// with no subsequent unsigned or differently signed buffered text appended after it.
    pub(super) attaches_to_flushed_tail: bool,
    /// `true` when this signature arrived on an empty (`{"text": ""}`) chunk after visible-text
    /// holdback had already started, so on flush it must replay after the flushed holdback tail
    /// rather than before it or merged onto it.
    pub(super) after_flushed_tail: bool,
}

/// Active per-stream state driving optional [`StreamMarkupHealer`] and [`ThinkingLoopDetector`].
#[derive(Debug, Default)]
pub(super) struct StreamHookState {
    healer: Option<StreamMarkupHealer>,
    loop_detector: Option<ThinkingLoopDetector>,
    pending_text_signatures: VecDeque<PendingTextSignature>,
    /// `true` when the currently buffered/thinking span started on a `part_idx > 0` part so its
    /// eventually emitted text or signature must not coalesce backwards onto `part_0`.
    buffered_text_forbid_coalesce: bool,
    /// `true` once a signed chunk has contributed to the current visible-text holdback buffer.
    holdback_contains_signed_bytes: bool,
    /// Signature already emitted on the visible prefix of the current chunk when that same signed
    /// chunk also left trailing lookahead bytes held back in [`StreamMarkupHealer`].
    holdback_tail_signature: Option<String>,
}

impl StreamHookState {
    pub(super) fn from_hooks(hooks: VertexStreamHooks) -> Self {
        Self {
            healer: hooks.stream_heal.map(StreamMarkupHealer::with_config),
            loop_detector: hooks.thinking_loop.map(ThinkingLoopDetector::new),
            pending_text_signatures: VecDeque::new(),
            buffered_text_forbid_coalesce: false,
            holdback_contains_signed_bytes: false,
            holdback_tail_signature: None,
        }
    }

    pub(super) const fn has_healer(&self) -> bool {
        self.healer.is_some()
    }

    /// Returns `true` while [`StreamMarkupHealer`] holds lookahead bytes or remains in any
    /// non-prose state (leaked thinking block, `DSML` envelope, Harmony tool body, or Harmony
    /// prefix/channel header), including states whose internal lookahead buffer is currently empty.
    pub(super) fn is_healer_buffering(&self) -> bool {
        self.healer.as_ref().is_some_and(healer_is_pending)
    }

    /// Returns `true` only while [`StreamMarkupHealer`] holds buffered bytes outside suppressed
    /// non-prose states that would actually flush as visible `text_delta`.
    pub(super) fn healer_has_holdback(&self) -> bool {
        self.healer
            .as_ref()
            .is_some_and(healer_has_visible_holdback)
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

    fn push_pending_signature(
        &mut self,
        pending: PendingTextSignature,
    ) -> Option<PendingTextSignature> {
        let evicted = if self.pending_text_signatures.len() >= MAX_PENDING_TEXT_SIGNATURES {
            self.pending_text_signatures.pop_front()
        } else {
            None
        };
        self.pending_text_signatures.push_back(pending);
        evicted
    }

    /// Detach all queued signatures from the visible-text holdback buffer so none can attach to a
    /// subsequent unsigned or mixed flushed tail.
    fn detach_pending_signatures_from_holdback(&mut self) {
        for pending in &mut self.pending_text_signatures {
            pending.attaches_to_flushed_tail = false;
            pending.after_flushed_tail = false;
        }
        self.holdback_tail_signature = None;
    }

    /// Begin a new visible-text holdback span.
    fn begin_holdback(&mut self, allow_coalesce: bool) {
        self.holdback_contains_signed_bytes = false;
        self.holdback_tail_signature = None;
        if !allow_coalesce {
            self.buffered_text_forbid_coalesce = true;
        }
    }

    /// Mark that the active buffered/thinking span originated from a `part_idx > 0` part.
    const fn forbid_buffered_coalesce(&mut self) {
        self.buffered_text_forbid_coalesce = true;
    }

    /// Clear visible-text holdback attachment after transitioning into an open thinking section.
    fn clear_holdback_attachment(&mut self) {
        self.detach_pending_signatures_from_holdback();
        self.holdback_contains_signed_bytes = false;
    }

    /// Consume whether the buffered span allows coalescing backwards onto the previous text part.
    const fn take_buffered_text_allow_coalesce(&mut self) -> bool {
        let allow = !self.buffered_text_forbid_coalesce;
        self.buffered_text_forbid_coalesce = false;
        allow
    }

    fn take_holdback_tail_signature(&mut self) -> Option<String> {
        self.holdback_tail_signature.take()
    }

    fn reset_holdback_tracking(&mut self) {
        self.holdback_contains_signed_bytes = false;
        self.buffered_text_forbid_coalesce = false;
        self.holdback_tail_signature = None;
    }

    fn update_holdback_after_visible_emit(&mut self, attached_sig: Option<&str>) {
        let has_holdback = self.healer_has_holdback();
        self.holdback_contains_signed_bytes = has_holdback && attached_sig.is_some();
        self.holdback_tail_signature = if has_holdback {
            attached_sig.map(ToOwned::to_owned)
        } else {
            None
        };
        self.buffered_text_forbid_coalesce = false;
    }

    /// Enqueue a `thoughtSignature` from an empty (`{"text": ""}`) chunk received while the healer
    /// is buffering or already holds queued signatures.
    fn stash_empty_text_signature(
        &mut self,
        signature: String,
        allow_coalesce: bool,
    ) -> Option<PendingTextSignature> {
        let has_holdback = self.healer_has_holdback();
        let effective_allow_coalesce = allow_coalesce
            && !self.buffered_text_forbid_coalesce
            && (has_holdback || !self.is_healer_buffering());
        self.push_pending_signature(PendingTextSignature {
            signature,
            allow_coalesce: effective_allow_coalesce,
            attaches_to_flushed_tail: false,
            after_flushed_tail: has_holdback,
        })
    }

    /// Enqueue a `thoughtSignature` from a non-empty chunk that produced no visible text yet while
    /// the healer remains buffered or inside an open thinking section.
    fn stash_buffered_text_signature(
        &mut self,
        signature: String,
        allow_coalesce: bool,
        has_holdback: bool,
    ) -> Option<PendingTextSignature> {
        let effective_allow_coalesce = allow_coalesce && !self.buffered_text_forbid_coalesce;
        if has_holdback
            && allow_coalesce
            && (self.holdback_tail_signature.as_deref() == Some(signature.as_str())
                || self.pending_text_signatures.back().is_some_and(|pending| {
                    pending.attaches_to_flushed_tail && pending.signature == signature
                }))
        {
            return None;
        }
        if has_holdback {
            self.detach_pending_signatures_from_holdback();
        }
        let attaches = has_holdback && !self.holdback_contains_signed_bytes;
        if has_holdback {
            self.holdback_contains_signed_bytes = true;
        }
        self.push_pending_signature(PendingTextSignature {
            signature,
            allow_coalesce: effective_allow_coalesce,
            attaches_to_flushed_tail: attaches,
            after_flushed_tail: false,
        })
    }

    /// Drain all stashed `thoughtSignature` values in chronological FIFO order.
    pub(super) fn drain_pending_text_signatures(&mut self) -> Vec<PendingTextSignature> {
        self.pending_text_signatures.drain(..).collect()
    }

    /// Flush buffered text in [`StreamMarkupHealer`] and reset it back to initial `VisibleProse`
    /// state (column-0 indent, unescaped, no unclosed code spans) at part boundaries or stream EOF,
    /// checking any flushed thinking delta for loops.
    pub(super) fn flush_healer(&mut self) -> Result<Option<StreamHealChunk>, VertexError> {
        let Some(ref mut healer) = self.healer else {
            return Ok(None);
        };
        let tail = healer.flush();
        healer.reset();
        self.holdback_contains_signed_bytes = false;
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

/// Ingest a Vertex `text` part through [`StreamMarkupHealer`] while preserving exact part
/// boundaries (`allow_coalesce`) and never attaching earlier thinking/buffered signatures onto
/// subsequent unsigned buffered text.
pub(super) async fn ingest_healed_text_part(
    acc: &mut StreamAccumulator,
    piece: &str,
    thought_sig: Option<String>,
    allow_coalesce: bool,
    gate: &mut EventGate<'_>,
) -> Result<(), VertexError> {
    if !allow_coalesce {
        flush_healer_into_parts(acc, gate).await?;
    }

    if piece.is_empty() {
        if let Some(sig) = thought_sig {
            if acc.hooks.has_pending_text_signatures() || acc.hooks.is_healer_buffering() {
                if let Some(evicted) = acc.hooks.stash_empty_text_signature(sig, allow_coalesce) {
                    append_text_part(
                        &mut acc.parts,
                        "",
                        Some(evicted.signature),
                        evicted.allow_coalesce,
                    );
                }
            } else {
                append_text_part(&mut acc.parts, "", Some(sig), allow_coalesce);
            }
        }
        return Ok(());
    }

    let previously_held_back = acc.hooks.healer_has_holdback();
    let Some(healed) = acc.hooks.push_text(piece)? else {
        return Ok(());
    };

    if healed.text_delta.is_empty() {
        if !healed.thinking_delta.is_empty() {
            send_gate_event(
                gate,
                ProviderEvent::ReasoningDelta {
                    delta: healed.thinking_delta.clone(),
                },
            )
            .await?;
            append_thought_part(
                &mut acc.parts,
                &healed.thinking_delta,
                None,
                ThoughtOrigin::Healed,
                true,
            );
        }

        if !acc.hooks.is_healer_buffering() {
            let effective_allow_coalesce =
                allow_coalesce && acc.hooks.take_buffered_text_allow_coalesce();
            acc.hooks.reset_holdback_tracking();
            let pending_sigs = acc.hooks.drain_pending_text_signatures();
            let drained_any_pending = !pending_sigs.is_empty();
            for pending in pending_sigs {
                append_text_part(
                    &mut acc.parts,
                    "",
                    Some(pending.signature),
                    pending.allow_coalesce,
                );
            }
            if let Some(sig) = thought_sig {
                let sig_allow_coalesce = if drained_any_pending {
                    allow_coalesce
                } else {
                    effective_allow_coalesce && healed.stripped_tokens == 0
                };
                append_text_part(&mut acc.parts, "", Some(sig), sig_allow_coalesce);
            }
            return Ok(());
        }

        if !allow_coalesce {
            acc.hooks.forbid_buffered_coalesce();
        }
        let currently_holding_back = acc.hooks.healer_has_holdback();
        if !currently_holding_back {
            acc.hooks.clear_holdback_attachment();
        } else if !previously_held_back {
            acc.hooks.begin_holdback(allow_coalesce);
        }

        if let Some(sig) = thought_sig {
            let sig_allow_coalesce =
                allow_coalesce && currently_holding_back && healed.stripped_tokens == 0;
            if let Some(evicted) = acc.hooks.stash_buffered_text_signature(
                sig,
                sig_allow_coalesce,
                currently_holding_back,
            ) {
                append_text_part(
                    &mut acc.parts,
                    "",
                    Some(evicted.signature),
                    evicted.allow_coalesce,
                );
            }
        } else if currently_holding_back {
            acc.hooks.detach_pending_signatures_from_holdback();
        }
        return Ok(());
    }

    let earlier_pending_sigs = acc.hooks.drain_pending_text_signatures();
    let effective_allow_coalesce = allow_coalesce && acc.hooks.take_buffered_text_allow_coalesce();
    acc.hooks
        .update_holdback_after_visible_emit(thought_sig.as_deref());
    emit_healed_chunk(
        acc,
        healed,
        earlier_pending_sigs,
        thought_sig,
        effective_allow_coalesce,
        gate,
    )
    .await
}

pub(super) async fn emit_healed_chunk(
    acc: &mut StreamAccumulator,
    healed: StreamHealChunk,
    earlier_pending_sigs: Vec<PendingTextSignature>,
    attached_sig: Option<String>,
    allow_coalesce: bool,
    gate: &mut EventGate<'_>,
) -> Result<(), VertexError> {
    if !healed.thinking_delta.is_empty() {
        send_gate_event(
            gate,
            ProviderEvent::ReasoningDelta {
                delta: healed.thinking_delta.clone(),
            },
        )
        .await?;
        append_thought_part(
            &mut acc.parts,
            &healed.thinking_delta,
            None,
            ThoughtOrigin::Healed,
            true,
        );
    }
    for earlier_sig in earlier_pending_sigs {
        append_text_part(
            &mut acc.parts,
            "",
            Some(earlier_sig.signature),
            earlier_sig.allow_coalesce,
        );
    }
    if healed.text_delta.is_empty() {
        if let Some(sig) = attached_sig {
            append_text_part(&mut acc.parts, "", Some(sig), allow_coalesce);
        }
    } else {
        send_gate_event(
            gate,
            ProviderEvent::TextDelta {
                delta: healed.text_delta.clone(),
            },
        )
        .await?;
        append_text_part(
            &mut acc.parts,
            &healed.text_delta,
            attached_sig,
            allow_coalesce,
        );
    }
    Ok(())
}

pub(super) async fn emit_healed_flush(
    acc: &mut StreamAccumulator,
    tail: StreamHealChunk,
    gate: &mut EventGate<'_>,
) -> Result<(), VertexError> {
    let pending_sigs = acc.hooks.drain_pending_text_signatures();
    let (mut before_tail, after_tail): (Vec<_>, Vec<_>) = pending_sigs
        .into_iter()
        .partition(|pending| !pending.after_flushed_tail);
    let buffered_allow_coalesce = acc.hooks.take_buffered_text_allow_coalesce();
    let holdback_tail_sig = acc.hooks.take_holdback_tail_signature();
    let mut emitted_same_chunk = false;
    if !tail.text_delta.is_empty() && tail.thinking_delta.is_empty() && before_tail.is_empty() {
        if let Some(ref same_chunk_sig) = holdback_tail_sig {
            if append_same_chunk_text_tail(&mut acc.parts, &tail.text_delta, same_chunk_sig) {
                send_gate_event(
                    gate,
                    ProviderEvent::TextDelta {
                        delta: tail.text_delta.clone(),
                    },
                )
                .await?;
                emitted_same_chunk = true;
            }
        }
    }
    if !emitted_same_chunk {
        let (attached_sig, tail_allow_coalesce) = if tail.text_delta.is_empty() {
            (None, buffered_allow_coalesce)
        } else if before_tail
            .last()
            .is_some_and(|pending| pending.attaches_to_flushed_tail)
        {
            let attached = before_tail.pop();
            let allow = buffered_allow_coalesce
                && attached
                    .as_ref()
                    .is_none_or(|pending| pending.allow_coalesce);
            (attached.map(|pending| pending.signature), allow)
        } else if let Some(same_chunk_sig) = holdback_tail_sig {
            (Some(same_chunk_sig), true)
        } else {
            (None, buffered_allow_coalesce)
        };
        emit_healed_chunk(
            acc,
            tail,
            before_tail,
            attached_sig,
            tail_allow_coalesce,
            gate,
        )
        .await?;
    }
    for trailing_sig in after_tail {
        append_text_part(
            &mut acc.parts,
            "",
            Some(trailing_sig.signature),
            trailing_sig.allow_coalesce,
        );
    }
    Ok(())
}

pub(super) async fn flush_healer_into_parts(
    acc: &mut StreamAccumulator,
    gate: &mut EventGate<'_>,
) -> Result<(), VertexError> {
    if let Some(tail) = acc.hooks.flush_healer()? {
        emit_healed_flush(acc, tail, gate).await?;
    }
    Ok(())
}

fn healer_is_pending(healer: &StreamMarkupHealer) -> bool {
    if healer.buffered_len() > 0 || healer.in_thinking() {
        return true;
    }
    // `StreamMarkupHealer` can remain in non-prose suppression/prefix states (`InDsmlEnvelope`,
    // `HarmonyToolBody`, `HarmonyAfterStart`, `HarmonyAfterAssistant`, `HarmonyChannelHeader`)
    // with an empty lookahead buffer. Probing a clone with an ordinary visible byte (`"x"`)
    // distinguishes every visible prose/code state (which passes `"x"` through verbatim with zero
    // stripped tokens and zero holdback) from all pending non-prose states.
    let mut probe = healer.clone();
    let probed = probe.push("x");
    probed.text_delta != "x"
        || probed.stripped_tokens > 0
        || !probed.thinking_delta.is_empty()
        || probe.buffered_len() > 0
}

fn healer_has_visible_holdback(healer: &StreamMarkupHealer) -> bool {
    if healer.in_thinking() {
        return false;
    }
    if healer.buffered_len() == 0 && !healer_is_pending(healer) {
        return false;
    }
    let mut probe = healer.clone();
    !probe.flush().text_delta.is_empty()
}
