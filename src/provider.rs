//! [`VertexGeminiProvider`] implementing [`oms_sdk::Provider`] (OMS v2 Slot 1)
//! strictly over the brokered [`oms_sdk::HttpCredentialBroker`] boundary
//! (RFC-0001 v5 §4.3, §4.4 Slot 1, R9–R11, R19, B4, B5).

use std::{collections::BTreeMap, fmt, sync::Arc};

use async_trait::async_trait;
use oms_contracts::{
    CredentialScope, HttpBrokerRequest, LogicalCallId, ProjectionConstraints, ProviderEvent,
    ProviderRequestPlan, ProviderTurnResult, ReplayMode,
};
use oms_provider_support::{ProjectionOutline, ResponseBody, estimate_plan_tokens};
use oms_sdk::{HttpCredentialBroker, Provider, SdkError};
use tokio::sync::mpsc;

use crate::{
    config::{
        Clock, EpochProvider, LogicalCallIdAllocator, PROVIDER_ID, PROVIDER_MODULE_ID,
        StaticEpochProvider, SystemClock, VertexGeminiConfig, VertexServiceTier,
    },
    encode::{
        ContributionResolver, EncodeOptions, EncodedVertexRequest, effective_model,
        encode_vertex_request_with_options,
    },
    error::{ERROR_FORMAT, VertexError},
    parse::{ParseContext, VertexSseParser, parse_vertex_body},
    replay::{InMemoryReplayPayloadStore, ReplayPayloadStore},
};

/// Google Vertex AI Gemini streaming provider (OMS v2 Slot 1).
///
/// # Security Boundaries (RFC-0001 R19, B5)
/// - Holds ONLY an [`Arc<dyn HttpCredentialBroker>`] and an opaque [`oms_contracts::SecretHandleId`].
/// - NEVER holds, stores, inspects, or logs raw `OAuth2` access tokens or API keys, and NEVER
///   places credentials in `?key=...` query strings.
/// - Delegates `Authorization: Bearer <token>` injection strictly to the host broker with
///   explicit [`oms_contracts::RedirectPolicy`] enforcement (default `DenyAll`).
pub struct VertexGeminiProvider {
    config: VertexGeminiConfig,
    http_broker: Arc<dyn HttpCredentialBroker>,
    epoch_provider: Arc<dyn EpochProvider>,
    clock: Arc<dyn Clock>,
    contribution_resolver: Option<Arc<dyn ContributionResolver>>,
    replay_store: Arc<dyn ReplayPayloadStore>,
    logical_call_ids: LogicalCallIdAllocator,
}

#[expect(
    clippy::missing_fields_in_debug,
    reason = "Debug exposes only the provider id and config; host handles and runtime state stay out"
)]
impl fmt::Debug for VertexGeminiProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VertexGeminiProvider")
            .field("provider_id", &PROVIDER_ID)
            .field("config", &self.config)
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
            replay_store: Arc::new(InMemoryReplayPayloadStore::new()),
            logical_call_ids: LogicalCallIdAllocator::default(),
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

    /// Borrow the provider's immutable configuration.
    pub fn config(&self) -> &VertexGeminiConfig {
        &self.config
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
        if self.config.service_tier == Some(VertexServiceTier::Priority) {
            headers.insert(
                "x-vertex-ai-llm-shared-request-type".to_owned(),
                "priority".to_owned(),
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
        let mut encode_opts = EncodeOptions::new().with_replay_store(self.replay_store.as_ref());
        if let Some(ref resolver) = self.contribution_resolver {
            encode_opts = encode_opts.with_contribution_resolver(resolver.as_ref());
        }

        let encoded = encode_vertex_request_with_options(&self.config, &plan, &encode_opts)?;
        let http_req = self.build_http_request(&encoded)?;

        let response = self
            .http_broker
            .execute_http_stream(http_req)
            .await
            .map_err(VertexError::Broker)?;
        let mut body = ResponseBody::new(response);
        let status = body.status();

        if !(200..300).contains(&status) {
            let (provider_code, body_excerpt) =
                ERROR_FORMAT.read_http_error(&body.read_error_body().await);
            return Err(VertexError::HttpStatus {
                status,
                provider_code,
                body_excerpt,
            });
        }

        let parse_ctx = ParseContext {
            turn_id: plan.turn_id,
            covered_entries: encoded.covered_entries,
            base_projection_digest: encoded.next_projection_digest,
            compatibility_key: encoded.compatibility_key,
            now_unix_ms: self.clock.now_unix_ms(),
        };

        let replay_store = Some(self.replay_store.as_ref());
        if !body.is_sse().await.map_err(VertexError::Broker)? {
            let json = body.read_to_end().await.map_err(VertexError::Broker)?;
            return parse_vertex_body(
                &json,
                &parse_ctx,
                &self.logical_call_ids,
                replay_store,
                &event_tx,
            )
            .await;
        }

        let mut parser = VertexSseParser::default();
        while let Some(chunk) = body.next_chunk().await.map_err(VertexError::Broker)? {
            if parser
                .push_chunk(&chunk, &parse_ctx, &self.logical_call_ids, &event_tx)
                .await?
            {
                break;
            }
        }
        parser
            .finish(&parse_ctx, &self.logical_call_ids, replay_store, &event_tx)
            .await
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
}
