//! Pre-delta event gate ensuring observable assistant output deltas stream live while
//! non-output lifecycle events remain uncommitted until either the first delta arrives or
//! the attempt is accepted without empty-completion retry (`R9`, `R13`).

use oms_contracts::ProviderEvent;
use tokio::sync::mpsc;

use crate::error::VertexError;

/// Returns `true` when `event` delivers observable assistant output or refusal diagnostics
/// downstream; once emitted, pre-delta retry is strictly forbidden (`R9`, `R13`).
pub(crate) const fn is_observable_output_event(event: &ProviderEvent) -> bool {
    matches!(
        event,
        ProviderEvent::TextDelta { .. }
            | ProviderEvent::ReasoningDelta { .. }
            | ProviderEvent::ToolCallArgumentsDelta { .. }
            | ProviderEvent::ToolCallProposed(_)
            | ProviderEvent::RefusalDiagnostic { .. }
    )
}

/// Sink for [`ProviderEvent`]s produced during Vertex response parsing.
pub(crate) enum EventSink<'a> {
    /// Forward every event directly to `event_tx` (used by standalone public parse helpers).
    Direct(&'a mpsc::Sender<ProviderEvent>),
    /// Buffer pre-delta lifecycle events so pre-delta or empty-completion retries never emit
    /// duplicate `RequestAcknowledged` or `Completed` events downstream.
    PreDeltaGated(PreDeltaEventGate<'a>),
}

impl EventSink<'_> {
    pub(crate) async fn emit(&mut self, event: ProviderEvent) -> Result<(), VertexError> {
        match self {
            Self::Direct(event_tx) => send_direct(event_tx, event).await,
            Self::PreDeltaGated(gate) => gate.emit(event).await,
        }
    }

    pub(crate) const fn emitted_any_delta(&self) -> bool {
        match self {
            Self::Direct(_) => false,
            Self::PreDeltaGated(gate) => gate.emitted_any_delta(),
        }
    }

    pub(crate) fn into_deferred(self) -> Vec<ProviderEvent> {
        match self {
            Self::Direct(_) => Vec::new(),
            Self::PreDeltaGated(gate) => gate.into_deferred(),
        }
    }
}

/// Pre-delta event gate tracking whether any observable output event has crossed downstream.
///
/// At most a handful of non-output lifecycle events (`RequestAcknowledged`, `UsageUpdate`,
/// up to two `ReplayAttachmentProduced`, and `Completed`) can be buffered for a single turn.
pub(crate) struct PreDeltaEventGate<'a> {
    event_tx: &'a mpsc::Sender<ProviderEvent>,
    emitted_any_delta: bool,
    deferred: Vec<ProviderEvent>,
}

impl<'a> PreDeltaEventGate<'a> {
    pub(crate) const fn new(event_tx: &'a mpsc::Sender<ProviderEvent>) -> Self {
        Self {
            event_tx,
            emitted_any_delta: false,
            deferred: Vec::new(),
        }
    }

    pub(crate) const fn emitted_any_delta(&self) -> bool {
        self.emitted_any_delta
    }

    pub(crate) async fn emit(&mut self, event: ProviderEvent) -> Result<(), VertexError> {
        if self.event_tx.is_closed() {
            return Err(VertexError::StreamReceiverClosed);
        }
        if self.emitted_any_delta {
            return send_direct(self.event_tx, event).await;
        }
        if is_observable_output_event(&event) {
            self.flush_deferred().await?;
            self.emitted_any_delta = true;
            return send_direct(self.event_tx, event).await;
        }
        self.deferred.push(event);
        Ok(())
    }

    async fn flush_deferred(&mut self) -> Result<(), VertexError> {
        for buffered in self.deferred.drain(..) {
            send_direct(self.event_tx, buffered).await?;
        }
        Ok(())
    }

    pub(crate) fn into_deferred(self) -> Vec<ProviderEvent> {
        self.deferred
    }
}

pub(crate) async fn send_direct(
    event_tx: &mpsc::Sender<ProviderEvent>,
    event: ProviderEvent,
) -> Result<(), VertexError> {
    event_tx
        .send(event)
        .await
        .map_err(|_| VertexError::StreamReceiverClosed)
}
