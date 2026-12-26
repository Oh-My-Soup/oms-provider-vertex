//! [`VertexGeminiProvider`] implementing [`oms_sdk::Provider`] (OMS v2 Slot 1)
//! strictly over the brokered [`oms_sdk::HttpCredentialBroker`] boundary
//! (RFC-0001 v5 §4.3, §4.4 Slot 1, R9–R11, R13, R19, B4, B5).

use std::{collections::BTreeMap, fmt, sync::Arc, time::Duration};

use async_trait::async_trait;
use oms_contracts::{
    CredentialScope, HttpBrokerRequest, LogicalCallId, ModelRequestOptions, ProjectionConstraints,
    ProviderEvent, ProviderRequestEnvelope, ProviderRequestPlan, ProviderTurnResult, ReplayMode,
    TurnId,
};
use oms_provider_support::{
    EventGate, ImagePayloadResolver, PendingTurnCommit, PreDeltaAttemptOutcome, PreDeltaRetryError,
    ProjectionOutline, ResponseBody, RetryPolicy, RetryableHttpOutcome, StreamHealConfig,
    ThinkingLoopConfig, TokioRetrySleeper, TurnAckTracker, classify_http_response,
    classify_turn_completion, estimate_plan_tokens, is_retryable_http_status,
    is_retryable_sdk_error, parse_error_json, run_pre_delta_turn,
};
use oms_sdk::{CancelSignal, HttpCredentialBroker, Provider, SdkError};
use tokio::sync::mpsc;

use crate::{
    config::{
        Clock, EpochProvider, EpochSnapshot, LogicalCallIdAllocator, PROVIDER_ID,
        PROVIDER_MODULE_ID, StaticEpochProvider, SystemClock, VertexGeminiConfig,
    },
    encode::{
        ContributionResolver, EncodeOptions, EncodedVertexRequest, effective_model,
        encode_vertex_request_with_options,
    },
    error::{ERROR_FORMAT, VertexError, is_vertex_context_overflow},
    parse::{
        ParseContext, StreamFinishError, VertexSseParser, VertexStreamHooks,
        parse_vertex_body_with_gate,
    },
    replay::{InMemoryReplayPayloadStore, ReplayPayloadStore},
    thinking::map_vertex_service_tier_header_for_request,
};

/// Maximum serialized HTTP request body size (20 MB) allowed by Vertex AI Flex pay-as-you-go.
pub const MAX_VERTEX_FLEX_REQUEST_BYTES: usize = 20_000_000;

/// Google Vertex AI Gemini streaming provider (OMS v2 Slot 1).
///
/// # Security Boundaries (RFC-0001 R19, B5)
/// - Holds ONLY an [`Arc<dyn HttpCredentialBroker>`] and an opaque [`oms_contracts::SecretHandleId`].
/// - NEVER holds, stores, inspects, or logs raw `OAuth2` access tokens or API keys, and NEVER
///   places credentials in `?key=...` query strings.
/// - Delegates `Authorization: Bearer <token>` injection strictly to the host broker with
///   explicit [`oms_contracts::RedirectPolicy`] enforcement (default `DenyAll`).
/// - Pre-delta retries (`R9`, `R13`) preserve `ScopedHttpCredentialBroker` credential bounds and
///   `RedirectPolicy` on every attempt and strictly halt once any assistant delta is emitted.
pub struct VertexGeminiProvider {
    config: VertexGeminiConfig,
    http_broker: Arc<dyn HttpCredentialBroker>,
    epoch_provider: Arc<dyn EpochProvider>,
    clock: Arc<dyn Clock>,
    contribution_resolver: Option<Arc<dyn ContributionResolver>>,
    image_resolver: Option<Arc<dyn ImagePayloadResolver>>,
    replay_store: Arc<dyn ReplayPayloadStore>,
    logical_call_ids: LogicalCallIdAllocator,
    stream_hooks: VertexStreamHooks,
}

#[expect(
    clippy::missing_fields_in_debug,
    reason = "Debug exposes only the provider id, config, and stream hooks; host handles and runtime state stay out"
)]
impl fmt::Debug for VertexGeminiProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VertexGeminiProvider")
            .field("provider_id", &PROVIDER_ID)
            .field("config", &self.config)
            .field("stream_hooks", &self.stream_hooks)
            .finish()
    }
}

impl VertexGeminiProvider {
    /// Construct a validated [`VertexGeminiProvider`] bound to the host
    /// [`HttpCredentialBroker`].
    pub fn new(
        config: VertexGeminiConfig,
        http_broker: Arc<dyn HttpCredentialBroker>,
    ) -> Result<Self, VertexError> {
        config.validate()?;
        Ok(Self {
            config,
            http_broker,
            epoch_provider: Arc::new(StaticEpochProvider::default()),
            clock: Arc::new(SystemClock),
            contribution_resolver: None,
            image_resolver: None,
            replay_store: Arc::new(InMemoryReplayPayloadStore::new()),
            logical_call_ids: LogicalCallIdAllocator::default(),
            stream_hooks: VertexStreamHooks::default(),
        })
    }

    /// Supply a live runtime [`EpochProvider`] stamped on every [`HttpBrokerRequest`].
    pub fn with_epoch_provider(mut self, epoch_provider: Arc<dyn EpochProvider>) -> Self {
        self.epoch_provider = epoch_provider;
        self
    }

    /// Supply a deterministic [`Clock`] (e.g., [`crate::FixedClock`] for tests).
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    /// Supply an optional [`ContributionResolver`] for frozen [`oms_contracts::InjectionReceipt`]s.
    pub fn with_contribution_resolver(mut self, resolver: Arc<dyn ContributionResolver>) -> Self {
        self.contribution_resolver = Some(resolver);
        self
    }

    /// Supply an optional [`ImagePayloadResolver`] for native Vertex `inlineData` encoding of
    /// [`oms_contracts::ContentBlock::ImageRef`] blocks.
    pub fn with_image_resolver(mut self, resolver: Arc<dyn ImagePayloadResolver>) -> Self {
        self.image_resolver = Some(resolver);
        self
    }

    /// Supply an explicit [`ReplayPayloadStore`] for verbatim `thoughtSignature` and correlation blobs.
    pub fn with_replay_store(mut self, store: Arc<dyn ReplayPayloadStore>) -> Self {
        self.replay_store = store;
        self
    }

    /// Start internal [`LogicalCallId`] allocation from a specific checked ID (e.g., on resume).
    pub fn with_initial_logical_call_id(mut self, first_id: LogicalCallId) -> Self {
        self.logical_call_ids = LogicalCallIdAllocator::new(first_id);
        self
    }

    /// Configure optional streaming hooks ([`oms_provider_support::StreamMarkupHealer`] and/or
    /// [`oms_provider_support::ThinkingLoopDetector`]).
    pub const fn with_stream_hooks(mut self, hooks: VertexStreamHooks) -> Self {
        self.stream_hooks = hooks;
        self
    }

    /// Enable [`oms_provider_support::StreamMarkupHealer`] with `config` on streamed responses.
    pub const fn with_stream_heal_config(mut self, config: StreamHealConfig) -> Self {
        self.stream_hooks.stream_heal = Some(config);
        self
    }

    /// Enable [`oms_provider_support::ThinkingLoopDetector`] with `config` on streamed responses.
    pub const fn with_thinking_loop_config(mut self, config: ThinkingLoopConfig) -> Self {
        self.stream_hooks.thinking_loop = Some(config);
        self
    }

    /// Borrow the provider's immutable configuration.
    pub fn config(&self) -> &VertexGeminiConfig {
        &self.config
    }

    /// Return the active optional [`VertexStreamHooks`].
    pub const fn stream_hooks(&self) -> VertexStreamHooks {
        self.stream_hooks
    }

    /// Return the active bounded pre-delta [`RetryPolicy`].
    pub const fn retry_policy(&self) -> RetryPolicy {
        self.config.retry_policy
    }

    /// Access the configured [`ImagePayloadResolver`], if any.
    pub fn image_resolver(&self) -> Option<&Arc<dyn ImagePayloadResolver>> {
        self.image_resolver.as_ref()
    }

    /// Access the provider's [`ReplayPayloadStore`] backing immutable `ReplayAttachment`s.
    pub fn replay_store(&self) -> &Arc<dyn ReplayPayloadStore> {
        &self.replay_store
    }

    /// Build the brokered [`HttpBrokerRequest`] for an encoded Vertex AI Gemini request.
    ///
    /// Strictly passes [`VertexGeminiConfig::secret_handle`] to the host broker using
    /// `authorization: Bearer ` (plus optional `x-goog-user-project` and service tier headers)
    /// with zero raw tokens in headers or URL.
    pub fn build_http_request(
        &self,
        encoded: &EncodedVertexRequest,
    ) -> Result<HttpBrokerRequest, VertexError> {
        self.build_http_request_with_options(encoded, &ModelRequestOptions::new())
    }

    /// Build the brokered [`HttpBrokerRequest`] applying additive [`ModelRequestOptions`]
    /// (such as [`oms_contracts::ServiceTier`] mapped onto `x-vertex-ai-llm-shared-request-type`).
    ///
    /// - Vertex Flex pay-as-you-go (`"flex"`) is emitted only when
    ///   [`VertexGeminiConfig::location`] is `global`, the effective model supports Flex
    ///   ([`crate::model_supports_flex_tier`]), and `encoded.body_bytes.len()` does not exceed
    ///   [`MAX_VERTEX_FLEX_REQUEST_BYTES`] (20 MB).
    /// - Vertex Priority pay-as-you-go (`"priority"`) is emitted only when
    ///   [`VertexGeminiConfig::location`] is `global`, `us`, or `eu`.
    ///
    /// Note on [`oms_contracts::CacheRetention`]: Vertex AI `generateContent` uses caller-owned
    /// `cachedContent` resource names (via [`VertexGeminiConfig::cached_content`]) plus automatic
    /// implicit caching, and rejects unknown request fields fail-closed; `CacheRetention` is
    /// validated without emitting unsupported wire headers or JSON fields.
    pub fn build_http_request_with_options(
        &self,
        encoded: &EncodedVertexRequest,
        options: &ModelRequestOptions,
    ) -> Result<HttpBrokerRequest, VertexError> {
        self.build_http_request_with_epochs(encoded, options, self.epoch_provider.current_epochs())
    }

    fn build_http_request_with_epochs(
        &self,
        encoded: &EncodedVertexRequest,
        options: &ModelRequestOptions,
        epochs: EpochSnapshot,
    ) -> Result<HttpBrokerRequest, VertexError> {
        options.validate()?;

        let mut headers = BTreeMap::new();
        headers.insert("content-type".to_owned(), "application/json".to_owned());
        headers.insert(
            "accept".to_owned(),
            if self.config.stream {
                "text/event-stream, application/json".to_owned()
            } else {
                "application/json".to_owned()
            },
        );
        if let Some(ref quota_project) = self.config.quota_project_id {
            headers.insert(
                "x-goog-user-project".to_owned(),
                quota_project.trim().to_owned(),
            );
        }

        let target_model =
            model_from_endpoint_url(&encoded.endpoint_url).unwrap_or(self.config.model.as_str());
        if let Some(tier_header) = map_vertex_service_tier_header_for_request(
            options.service_tier,
            self.config.service_tier,
            &self.config.location,
            target_model,
            encoded.body_bytes.len(),
        ) {
            headers.insert(
                "x-vertex-ai-llm-shared-request-type".to_owned(),
                tier_header.to_owned(),
            );
        }

        Ok(HttpBrokerRequest {
            method: "POST".to_owned(),
            url: encoded.endpoint_url.clone(),
            headers,
            body: encoded.body_bytes.clone(),
            secret_handle: Some(self.config.secret_handle.clone()),
            credential_header: Some("authorization".to_owned()),
            credential_prefix: Some("Bearer ".to_owned()),
            credential_scope: Some(CredentialScope {
                provider_instance: PROVIDER_MODULE_ID.to_owned(),
                account: self.config.account_affinity.clone(),
            }),
            redirect_policy: self.config.redirect_policy.clone(),
            timeout_ms: self.config.timeout_ms,
            lease_epoch: epochs.lease_epoch,
            policy_epoch: epochs.policy_epoch,
            capability_epoch: epochs.capability_epoch,
        })
    }

    /// Compute provider-specific [`ProjectionConstraints`] preserving atomic
    /// `(functionCall, functionResponse)` exchange groups, protected `thoughtSignature` spans,
    /// and warm prefix boundaries.
    pub fn compute_projection_constraints(
        &self,
        plan: &ProviderRequestPlan,
    ) -> ProjectionConstraints {
        let compat_key = self
            .config
            .compatibility_key_for_model(effective_model(&self.config, plan));
        let mut outline = ProjectionOutline::with_positional_results(&plan.messages);
        outline.protect_attachments(plan.replay_attachments.iter().filter(|att| {
            att.compatibility_key == compat_key && att.replay_mode == ReplayMode::SignedBlock
        }));
        outline.protect_signed_reasoning();
        outline.mark_exchange_ends();
        outline.into_constraints(
            &[
                "preserve_atomic_function_call_response_pairs",
                "preserve_canonical_function_response_order",
                "preserve_verbatim_thought_signatures",
                "reject_empty_function_names_and_colliding_explicit_ids",
                "isolate_safety_recitation_prohibited_blocks_from_replay",
            ],
            estimate_plan_tokens(
                plan,
                self.config.system_instruction_override.as_deref(),
                true,
            ),
        )
    }

    /// Execute a streaming provider turn returning the strongly typed [`VertexError`].
    pub async fn stream_turn_typed(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, VertexError> {
        self.stream_turn_with_options_typed(plan, ModelRequestOptions::new(), event_tx)
            .await
    }

    /// Execute a streaming provider turn with per-request [`ModelRequestOptions`] and bounded
    /// pre-delta transient HTTP & empty-completion retries, returning [`VertexError`].
    pub async fn stream_turn_with_options_typed(
        &self,
        plan: ProviderRequestPlan,
        options: ModelRequestOptions,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, VertexError> {
        options.validate()?;

        let mut encode_opts = EncodeOptions::new()
            .with_replay_store(self.replay_store.as_ref())
            .with_request_options(&options);
        if let Some(ref resolver) = self.contribution_resolver {
            encode_opts = encode_opts.with_contribution_resolver(resolver.as_ref());
        }
        if let Some(ref resolver) = self.image_resolver {
            encode_opts = encode_opts.with_image_resolver(resolver.as_ref());
        }

        let encoded = encode_vertex_request_with_options(&self.config, &plan, &encode_opts)?;
        // A retry must not run under an authorization that is newer than the turn.
        let epochs = self.epoch_provider.current_epochs();
        let retry_policy = self.config.retry_policy;
        let cancel = CancelSignal::never();
        let sleeper = TokioRetrySleeper;
        let turn_id = plan.turn_id;

        run_pre_delta_turn(
            &retry_policy,
            &cancel,
            self.clock.as_ref(),
            &sleeper,
            &event_tx,
            |retry_err| match retry_err {
                PreDeltaRetryError::Cancelled => {
                    if event_tx.is_closed() {
                        VertexError::StreamReceiverClosed
                    } else {
                        VertexError::Broker(SdkError::Cancelled(
                            "Vertex provider turn cancelled during pre-delta retry".to_owned(),
                        ))
                    }
                }
                PreDeltaRetryError::Attempt(err) => err,
            },
            |_| VertexError::StreamReceiverClosed,
            |_attempt, ack_tracker| {
                self.execute_single_attempt(
                    turn_id,
                    &encoded,
                    &options,
                    epochs,
                    &event_tx,
                    ack_tracker,
                )
            },
        )
        .await
    }

    async fn execute_single_attempt(
        &self,
        turn_id: TurnId,
        encoded: &EncodedVertexRequest,
        options: &ModelRequestOptions,
        epochs: EpochSnapshot,
        event_tx: &mpsc::Sender<ProviderEvent>,
        ack_tracker: TurnAckTracker,
    ) -> PreDeltaAttemptOutcome<PendingTurnCommit, VertexError> {
        if event_tx.is_closed() {
            return PreDeltaAttemptOutcome::FatalError(VertexError::StreamReceiverClosed);
        }

        let http_req = match self.build_http_request_with_epochs(encoded, options, epochs) {
            Ok(req) => req,
            Err(err) => return PreDeltaAttemptOutcome::FatalError(err),
        };

        let response = match self.http_broker.execute_http_stream(http_req).await {
            Ok(resp) => resp,
            Err(sdk_err) => return classify_transport_error(sdk_err, false),
        };

        let status = response.status;
        if !(200..300).contains(&status) {
            let classification =
                classify_http_response(status, &response.headers, self.clock.now_unix_ms());
            let body = ResponseBody::new(response);
            let error_body = body.read_error_body().await;
            let (provider_code, body_excerpt) = ERROR_FORMAT.read_http_error(&error_body);
            // `x-should-retry` can mark any status as retryable, but the same prompt is too long
            // again.
            let context_overflow = is_vertex_context_overflow(status, &body_excerpt);
            return match classification {
                RetryableHttpOutcome::Retryable { retry_after, .. } if !context_overflow => {
                    let effective_retry_after =
                        retry_after.or_else(|| parse_google_retry_delay(&error_body));
                    let err = VertexError::HttpStatus {
                        status,
                        provider_code,
                        body_excerpt,
                        retryable: true,
                        retry_after: effective_retry_after,
                    };
                    PreDeltaAttemptOutcome::RetryableError {
                        error: err,
                        emitted_any_delta: false,
                        retry_after: effective_retry_after,
                    }
                }
                RetryableHttpOutcome::Retryable { .. }
                | RetryableHttpOutcome::NonRetryable { .. }
                | RetryableHttpOutcome::Success => {
                    let err = VertexError::HttpStatus {
                        status,
                        provider_code,
                        body_excerpt,
                        retryable: false,
                        retry_after: None,
                    };
                    PreDeltaAttemptOutcome::FatalError(err)
                }
            };
        }

        let mut body = ResponseBody::new(response);
        let parse_ctx = ParseContext {
            turn_id,
            covered_entries: encoded.covered_entries.clone(),
            base_projection_digest: encoded.next_projection_digest.clone(),
            compatibility_key: encoded.compatibility_key.clone(),
            now_unix_ms: self.clock.now_unix_ms(),
        };

        let mut gate = EventGate::pre_delta_with_ack(event_tx, ack_tracker);
        let replay_store = Some(self.replay_store.as_ref());

        let is_sse = match body.is_sse().await {
            Ok(flag) => flag,
            Err(sdk_err) => return classify_transport_error(sdk_err, false),
        };

        let result = if is_sse {
            let mut parser = VertexSseParser::with_hooks(self.stream_hooks);
            loop {
                match body.next_chunk().await {
                    Ok(Some(chunk)) => {
                        match parser
                            .push_chunk_with_gate(
                                &chunk,
                                &parse_ctx,
                                &self.logical_call_ids,
                                &mut gate,
                            )
                            .await
                        {
                            Ok(true) => break,
                            Ok(false) => {}
                            Err(err) => {
                                return classify_parse_error(err, gate.emitted_any_delta());
                            }
                        }
                    }
                    Ok(None) => break,
                    Err(sdk_err) => {
                        return classify_transport_error(sdk_err, gate.emitted_any_delta());
                    }
                }
            }
            match parser
                .finish_with_gate(&parse_ctx, &self.logical_call_ids, replay_store, &mut gate)
                .await
            {
                Ok(res) => res,
                Err(StreamFinishError::PrematureEof(err)) => {
                    return PreDeltaAttemptOutcome::RetryableError {
                        error: err,
                        emitted_any_delta: gate.emitted_any_delta(),
                        retry_after: None,
                    };
                }
                Err(StreamFinishError::Fatal(err)) => {
                    return classify_parse_error(err, gate.emitted_any_delta());
                }
            }
        } else {
            let json = match body.read_to_end().await {
                Ok(json) => json,
                Err(sdk_err) => return classify_transport_error(sdk_err, false),
            };
            match parse_vertex_body_with_gate(
                &json,
                &parse_ctx,
                &self.logical_call_ids,
                replay_store,
                self.stream_hooks,
                &mut gate,
            )
            .await
            {
                Ok(res) => res,
                Err(err) => return classify_parse_error(err, gate.emitted_any_delta()),
            }
        };

        classify_turn_completion(result, gate)
    }
}

fn model_from_endpoint_url(endpoint_url: &str) -> Option<&str> {
    let (_, tail) = endpoint_url.rsplit_once("/models/")?;
    let (model, _) = tail.split_once(':')?;
    let trimmed = model.trim();
    (!trimmed.is_empty()).then_some(trimmed)
}

fn classify_transport_error(
    sdk_err: SdkError,
    emitted_any_delta: bool,
) -> PreDeltaAttemptOutcome<PendingTurnCommit, VertexError> {
    if is_retryable_sdk_error(&sdk_err) {
        let retry_after = match &sdk_err {
            SdkError::ProviderRejected { retry_after, .. } => *retry_after,
            _ => None,
        };
        PreDeltaAttemptOutcome::RetryableError {
            error: VertexError::Broker(sdk_err),
            emitted_any_delta,
            retry_after,
        }
    } else {
        PreDeltaAttemptOutcome::FatalError(VertexError::Broker(sdk_err))
    }
}

fn classify_parse_error(
    err: VertexError,
    emitted_any_delta: bool,
) -> PreDeltaAttemptOutcome<PendingTurnCommit, VertexError> {
    if !emitted_any_delta {
        if let VertexError::ProviderResponseFailed {
            ref code,
            retry_after,
            ..
        } = err
        {
            if is_retryable_vertex_error_code(code.as_deref()) {
                return PreDeltaAttemptOutcome::RetryableError {
                    error: err,
                    emitted_any_delta: false,
                    retry_after,
                };
            }
        }
    }
    PreDeltaAttemptOutcome::FatalError(err)
}

pub(crate) fn is_retryable_vertex_error_code(code: Option<&str>) -> bool {
    let Some(raw) = code.map(str::trim).filter(|text| !text.is_empty()) else {
        return false;
    };
    if let Ok(status) = raw.parse::<u16>() {
        return is_retryable_http_status(status);
    }
    matches!(
        raw.to_ascii_uppercase().as_str(),
        "UNAVAILABLE" | "RESOURCE_EXHAUSTED" | "INTERNAL" | "DEADLINE_EXCEEDED" | "OVERLOADED"
    )
}

fn parse_google_retry_delay(body_bytes: &[u8]) -> Option<Duration> {
    parse_google_retry_delay_value(&parse_error_json(body_bytes)?)
}

pub(crate) fn parse_google_retry_delay_value(parsed: &serde_json::Value) -> Option<Duration> {
    let details = parsed.pointer("/error/details")?.as_array()?;
    for detail in details {
        let is_retry_info = detail
            .get("@type")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|ty| ty.ends_with("google.rpc.RetryInfo"));
        if !is_retry_info {
            continue;
        }
        if let Some(delay_str) = detail.get("retryDelay").and_then(serde_json::Value::as_str) {
            if let Some(delay) = parse_protobuf_duration_seconds(delay_str) {
                return Some(delay);
            }
        }
    }
    None
}

fn parse_protobuf_duration_seconds(raw: &str) -> Option<Duration> {
    let trimmed = raw.trim();
    let numeric = trimmed.strip_suffix('s')?;
    if numeric.is_empty() || numeric.starts_with('-') || numeric.starts_with('+') {
        return None;
    }
    let (secs_str, frac_str) = match numeric.split_once('.') {
        Some((secs, frac)) => (secs, Some(frac)),
        None => (numeric, None),
    };
    if secs_str.is_empty() && frac_str.is_none_or(str::is_empty) {
        return None;
    }
    let secs = if secs_str.is_empty() {
        0u64
    } else {
        if !secs_str.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        secs_str.parse::<u64>().ok()?
    };
    let nanos = if let Some(frac) = frac_str {
        if frac.is_empty() || !frac.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        let mut padded = [b'0'; 9];
        for (dst, src) in padded.iter_mut().zip(frac.bytes()) {
            *dst = src;
        }
        std::str::from_utf8(&padded).ok()?.parse::<u32>().ok()?
    } else {
        0u32
    };
    Some(Duration::new(secs, nanos))
}

#[async_trait]
impl Provider for VertexGeminiProvider {
    fn provider_id(&self) -> &str {
        PROVIDER_ID
    }

    async fn projection_constraints(
        &self,
        plan: &ProviderRequestPlan,
    ) -> Result<ProjectionConstraints, SdkError> {
        Ok(self.compute_projection_constraints(plan))
    }

    async fn stream_turn(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        self.stream_turn_typed(plan, event_tx)
            .await
            .map_err(SdkError::from)
    }

    async fn stream_turn_with_options(
        &self,
        envelope: ProviderRequestEnvelope,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        self.stream_turn_with_options_typed(envelope.plan, envelope.options, event_tx)
            .await
            .map_err(SdkError::from)
    }
}
