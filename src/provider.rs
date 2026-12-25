//! [`VertexGeminiProvider`] implementing [`oms_sdk::Provider`] (OMS v2 Slot 1)
//! strictly over the brokered [`oms_sdk::HttpCredentialBroker`] boundary
//! (RFC-0001 v5 §4.3, §4.4 Slot 1, R9–R11, R13, R19, B4, B5).

use std::{collections::BTreeMap, fmt, sync::Arc, time::Duration};

use async_trait::async_trait;
use oms_contracts::{
    CredentialScope, HttpBrokerRequest, LogicalCallId, ModelRequestOptions, ProjectionConstraints,
    ProviderEvent, ProviderRequestPlan, ProviderTurnResult, ReplayMode, TurnId,
};
use oms_provider_support::{
    ImagePayloadResolver, PreDeltaAttemptOutcome, PreDeltaRetryError, ProjectionOutline,
    ResponseBody, RetryPolicy, RetryableHttpOutcome, StreamHealConfig, ThinkingLoopConfig,
    classify_http_response, estimate_plan_tokens, evaluate_empty_completion_retry,
    execute_pre_delta_with_retry,
};
use oms_sdk::{CancelSignal, HttpCredentialBroker, Provider, SdkError};
use tokio::sync::mpsc;

use crate::{
    config::{
        Clock, EpochProvider, LogicalCallIdAllocator, PROVIDER_ID, PROVIDER_MODULE_ID,
        StaticEpochProvider, SystemClock, VertexGeminiConfig,
    },
    encode::{
        ContributionResolver, EncodeOptions, EncodedVertexRequest, effective_model,
        encode_vertex_request_with_options,
    },
    error::{ERROR_FORMAT, VertexError},
    parse::{
        EventSink, ParseContext, PreDeltaEventGate, VertexSseParser, VertexStreamHooks,
        parse_vertex_body_with_sink, send_direct,
    },
    replay::{InMemoryReplayPayloadStore, ReplayPayloadStore},
    thinking::map_vertex_service_tier_header,
};

struct AttemptCommit {
    result: ProviderTurnResult,
    deferred_events: Vec<ProviderEvent>,
}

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

    /// Override the bounded pre-delta transient HTTP and empty-completion [`RetryPolicy`].
    pub fn with_retry_policy(mut self, retry_policy: RetryPolicy) -> Self {
        self.config.retry_policy = retry_policy;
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
    /// `authorization: Bearer ` (plus optional `x-goog-user-project` and priority headers)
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
    /// Note on [`oms_contracts::CacheRetention`]: Vertex AI `generateContent` uses caller-owned
    /// `cachedContent` resource names (via [`VertexGeminiConfig::cached_content`]) plus automatic
    /// implicit caching, and rejects unknown request fields fail-closed; `CacheRetention` is
    /// validated without emitting unsupported wire headers or JSON fields.
    pub fn build_http_request_with_options(
        &self,
        encoded: &EncodedVertexRequest,
        options: &ModelRequestOptions,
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

        if let Some(tier_header) =
            map_vertex_service_tier_header(options.service_tier, self.config.service_tier)
        {
            headers.insert(
                "x-vertex-ai-llm-shared-request-type".to_owned(),
                tier_header.to_owned(),
            );
        }

        let epochs = self.epoch_provider.current_epochs();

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
        self.stream_turn_typed_with_options(plan, ModelRequestOptions::new(), event_tx)
            .await
    }

    /// Execute a streaming provider turn with Wave 0 [`ModelRequestOptions`] and bounded
    /// pre-delta transient HTTP & empty-completion retries, returning [`VertexError`].
    pub async fn stream_turn_typed_with_options(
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
        let retry_policy = self.config.retry_policy;
        let cancel = CancelSignal::never();
        let turn_id = plan.turn_id;

        let committed = execute_pre_delta_with_retry(
            &retry_policy,
            &cancel,
            self.clock.as_ref(),
            tokio::time::sleep,
            |_attempt| {
                let encoded_ref = &encoded;
                let options_ref = &options;
                let event_tx_ref = &event_tx;
                async move {
                    self.execute_single_attempt(
                        turn_id,
                        encoded_ref,
                        options_ref,
                        &retry_policy,
                        event_tx_ref,
                    )
                    .await
                }
            },
        )
        .await
        .map_err(|retry_err| match retry_err {
            PreDeltaRetryError::Cancelled => VertexError::Broker(SdkError::Cancelled(
                "Vertex provider turn cancelled during pre-delta retry".to_owned(),
            )),
            PreDeltaRetryError::Attempt(err) => err,
        })?;

        for buffered in committed.deferred_events {
            send_direct(&event_tx, buffered).await?;
        }

        Ok(committed.result)
    }

    async fn execute_single_attempt(
        &self,
        turn_id: TurnId,
        encoded: &EncodedVertexRequest,
        options: &ModelRequestOptions,
        retry_policy: &RetryPolicy,
        event_tx: &mpsc::Sender<ProviderEvent>,
    ) -> PreDeltaAttemptOutcome<AttemptCommit, VertexError> {
        if event_tx.is_closed() {
            return PreDeltaAttemptOutcome::FatalError(VertexError::StreamReceiverClosed);
        }

        let http_req = match self.build_http_request_with_options(encoded, options) {
            Ok(req) => req,
            Err(err) => return PreDeltaAttemptOutcome::FatalError(err),
        };

        let response = match self.http_broker.execute_http_stream(http_req).await {
            Ok(resp) => resp,
            Err(sdk_err) => return classify_transport_error(sdk_err, false),
        };

        let status = response.status;
        if !(200..300).contains(&status) {
            let classification = classify_http_response(
                status,
                &response.headers,
                self.clock.now_unix_ms(),
                retry_policy,
            );
            let body = ResponseBody::new(response);
            let (provider_code, body_excerpt) =
                ERROR_FORMAT.read_http_error(&body.read_error_body().await);
            let err = VertexError::HttpStatus {
                status,
                provider_code,
                body_excerpt,
            };
            return match classification {
                RetryableHttpOutcome::Retryable { retry_after, .. } => {
                    PreDeltaAttemptOutcome::RetryableError {
                        error: err,
                        emitted_any_delta: false,
                        retry_after,
                    }
                }
                RetryableHttpOutcome::NonRetryable { .. } | RetryableHttpOutcome::Success => {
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

        let mut sink = EventSink::PreDeltaGated(PreDeltaEventGate::new(event_tx));
        let replay_store = Some(self.replay_store.as_ref());

        let is_sse = match body.is_sse().await {
            Ok(flag) => flag,
            Err(sdk_err) => return classify_transport_error(sdk_err, false),
        };

        let parse_result = if is_sse {
            let mut parser = VertexSseParser::with_hooks(self.stream_hooks);
            let mut stream_err: Option<VertexError> = None;
            loop {
                match body.next_chunk().await {
                    Ok(Some(chunk)) => {
                        match parser
                            .push_chunk_with_sink(
                                &chunk,
                                &parse_ctx,
                                &self.logical_call_ids,
                                &mut sink,
                            )
                            .await
                        {
                            Ok(true) => break,
                            Ok(false) => {}
                            Err(err) => {
                                stream_err = Some(err);
                                break;
                            }
                        }
                    }
                    Ok(None) => break,
                    Err(sdk_err) => {
                        let emitted = sink.emitted_any_delta();
                        return classify_transport_error(sdk_err, emitted);
                    }
                }
            }
            if let Some(err) = stream_err {
                Err(err)
            } else {
                parser
                    .finish_with_sink(&parse_ctx, &self.logical_call_ids, replay_store, &mut sink)
                    .await
            }
        } else {
            match body.read_to_end().await {
                Ok(json) => {
                    parse_vertex_body_with_sink(
                        &json,
                        &parse_ctx,
                        &self.logical_call_ids,
                        replay_store,
                        self.stream_hooks,
                        &mut sink,
                    )
                    .await
                }
                Err(sdk_err) => return classify_transport_error(sdk_err, false),
            }
        };

        let emitted_any_delta = sink.emitted_any_delta();
        let result = match parse_result {
            Ok(res) => res,
            Err(err) => return PreDeltaAttemptOutcome::FatalError(err),
        };
        let deferred_events = sink.into_deferred();

        if evaluate_empty_completion_retry(
            &result,
            emitted_any_delta,
            0,
            Duration::ZERO,
            retry_policy,
            0.0,
        )
        .should_retry()
        {
            return PreDeltaAttemptOutcome::EmptyCompletion {
                result: AttemptCommit {
                    result,
                    deferred_events,
                },
                emitted_any_delta,
            };
        }

        PreDeltaAttemptOutcome::Completed(AttemptCommit {
            result,
            deferred_events,
        })
    }
}

fn classify_transport_error(
    sdk_err: SdkError,
    emitted_any_delta: bool,
) -> PreDeltaAttemptOutcome<AttemptCommit, VertexError> {
    match &sdk_err {
        SdkError::TimedOut(_) | SdkError::ConnectionLost(_) => {
            PreDeltaAttemptOutcome::RetryableError {
                error: VertexError::Broker(sdk_err),
                emitted_any_delta,
                retry_after: None,
            }
        }
        _ => PreDeltaAttemptOutcome::FatalError(VertexError::Broker(sdk_err)),
    }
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
        plan: ProviderRequestPlan,
        options: ModelRequestOptions,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        self.stream_turn_typed_with_options(plan, options, event_tx)
            .await
            .map_err(SdkError::from)
    }
}
