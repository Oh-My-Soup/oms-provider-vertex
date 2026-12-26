//! `oms-provider-vertex` — Google Vertex AI Gemini Streaming Provider for OMS v2
//! (Slot 1, RFC-0001 v5 §§4.3, 4.4 Slot 1, R9–R11, R19, B4, B5).
//!
//! # Key Guarantees
//! - `#![forbid(unsafe_code)]`
//! - **Regional / Global Vertex Routing & Strict Input Validation (`R19`)**: Supports
//!   `VertexLocation::Global` (`https://aiplatform.googleapis.com/v1/...`), regional
//!   endpoints (`https://{location}-aiplatform.googleapis.com/v1/...`), multi-region REP
//!   (`us`/`eu`), and validated Private Service Connect / VPC `endpoint_override` URLs.
//!   Rejects path traversal (`..`, `/`, `?`, `#`, whitespace) and `?key=` query parameters
//!   fail-closed.
//! - **Brokered `OAuth2` HTTP & Credential Isolation (`R19`, `B5`)**: Injects `OAuth2`
//!   `Authorization: Bearer <token>` exclusively at the [`oms_sdk::HttpCredentialBroker`]
//!   boundary via opaque [`oms_contracts::SecretHandleId`], supports optional
//!   `x-goog-user-project` quota project headers, and enforces `RedirectPolicy::DenyAll`.
//! - **Verbatim `thoughtSignature` Replay (`replay.rs`, `encode.rs`, `parse.rs`)**:
//!   Captures and replays byte-exact `thoughtSignature` values via SHA-256 verified durable
//!   `ReplayMode::SignedBlock` attachments, stripping foreign or mismatched attachments safely.
//! - **Explicit & Positional Function Correlation (`B4`)**: Handles both explicit
//!   `functionCall.id` (rejecting empty or duplicate non-empty explicit IDs fail-closed BEFORE
//!   execution) and positional id-less correlation via `ReplayMode::CorrelationMetadata`.
//! - **Safety / Recitation / Prohibited Content Isolation**: Isolates `SAFETY`, `RECITATION`,
//!   `PROHIBITED_CONTENT`, `MALFORMED_FUNCTION_CALL`, and `promptFeedback.blockReason` into
//!   `ProviderEvent::RefusalDiagnostic` rather than canonical replay.
//! - **Bounded Pre-Delta Transient HTTP & Empty-Completion Retry (`R9`, `R13`)**: Wraps pre-delta
//!   HTTP dispatch in [`oms_provider_support::retry::run_pre_delta_turn`] with a
//!   configurable [`RetryPolicy`] (honoring `408`/`424`/`429`/`500`/`502`/`503`/`504`/`529`,
//!   `Retry-After`, and `google.rpc.RetryInfo` delays plus benign empty-completion retries via
//!   [`oms_provider_support::retry::is_benign_empty_completion`]), strictly forbidding retries
//!   once any assistant output delta has crossed downstream while preserving
//!   `ScopedHttpCredentialBroker` and `RedirectPolicy::DenyAll` (`R19`).
//! - **Native Multimodal `ImageRef` Wire Encoding**: Resolves [`oms_contracts::ContentBlock::ImageRef`]
//!   via [`ImagePayloadResolver`] into Vertex Gemini `{"inlineData": {"mimeType": ..., "data": ...}}`
//!   parts within a 16 MiB per-request base64 byte budget and at most 3,000 images (newest first),
//!   degrading unavailable, oversized, empty, unsupported-MIME (including `image/gif`),
//!   non-content-addressed, or unconfigured-resolver references cleanly to `[image_ref: ...]`
//!   placeholder text while failing closed on SHA-256 digest mismatches.
//! - **Per-Request [`oms_contracts::ModelRequestOptions`] Support**: Implements
//!   [`oms_sdk::Provider::stream_turn_with_options`] mapping [`oms_contracts::SamplingParams`] into
//!   `generationConfig` (`temperature`, `topP`, `topK`, `maxOutputTokens`, `stopSequences` up to 5)
//!   and [`oms_contracts::ServiceTier`] onto `x-vertex-ai-llm-shared-request-type` (`priority` on
//!   `global`/`us`/`eu` locations; `flex` on `VertexLocation::Global` for Flex-supported models
//!   with request bodies up to 20 MB).
//! - **Zero-SDK Native GCP Auth Chain (`auth.rs`)**: Resolves GCP `OAuth2`
//!   bearer tokens across a 5-tier precedence chain (`GOOGLE_OAUTH_ACCESS_TOKEN`,
//!   `GOOGLE_APPLICATION_CREDENTIALS` pure-Rust RS256 JWT exchange with `rsa`/`pkcs8`/`sha2`,
//!   user ADC refresh-token exchange, opt-in bounded `gcloud` CLI fallback, and opt-in bounded
//!   GCE metadata server) and registers tokens strictly via
//!   [`oms_security_runtime::ScopedHttpCredentialBroker`] with `RedirectPolicy::DenyAll`,
//!   redacted `Debug`/`Display`, and automatic zeroization on drop (`R19`).
//! - **Gemini 2.5 `thinkingBudget`, Service Tiers & Optional Stream Hooks (`thinking.rs`,
//!   `parse.rs`)**: Maps effort-clamped Gemini 2.5 integer `thinkingBudget` (`off: 0`), Gemini 3+
//!   `thinkingLevel`, `ServiceTier`, `CacheRetention`, and optional `ThinkingLoopDetector` +
//!   `StreamMarkupHealer` stream hooks.
//! - **UTF-8-Safe Chunked SSE Parsing**: Incrementally buffers raw bytes across network
//!   chunk boundaries so multi-byte UTF-8 characters split across frames decode losslessly.

#![forbid(unsafe_code)]

pub mod auth;
pub mod config;
pub mod encode;
pub mod error;
pub mod model_rules;
pub mod parse;
pub mod provider;
pub mod replay;
pub mod thinking;

pub use auth::{
    AdcCredentials, AuthorizedUserCredentials, DEFAULT_AUTH_EXPIRY_SKEW_MS,
    DEFAULT_CLOUD_PLATFORM_SCOPE, DEFAULT_GCE_METADATA_TIMEOUT_MS, DEFAULT_GCE_METADATA_TOKEN_URL,
    DEFAULT_GCLOUD_TIMEOUT_MS, DEFAULT_GCLOUD_TOKEN_TTL_MS, DEFAULT_OAUTH_TIMEOUT_MS,
    DEFAULT_OAUTH_TOKEN_URL, HARD_MAX_EXPIRY_SKEW_MS, HARD_MAX_GCE_METADATA_TIMEOUT_MS,
    HARD_MAX_GCLOUD_TIMEOUT_MS, HARD_MAX_OAUTH_TIMEOUT_MS, MAX_ADC_FILE_BYTES,
    MAX_AUTH_RESPONSE_BYTES, MAX_BEARER_TOKEN_BYTES, MAX_COMMAND_OUTPUT_BYTES,
    MAX_JWT_LIFETIME_SECS, MIN_RSA_KEY_BITS, MapVertexEnv, ProcessCommandRunner, ProcessVertexEnv,
    ReqwestVertexAuthTransport, ServiceAccountCredentials, SignedJwtAssertion, VertexAccessToken,
    VertexAuthBroker, VertexAuthChain, VertexAuthChainOptions, VertexAuthHttpRequest,
    VertexAuthHttpResponse, VertexAuthSource, VertexAuthTransport, VertexBrokerRegistration,
    VertexCommandOutput, VertexCommandRunner, VertexEnv, VertexTokenMetadata,
    default_adc_credentials_path, parse_adc_credentials_json, sign_service_account_jwt,
};
pub use config::{
    AtomicEpochProvider, Clock, DEFAULT_COMPAT_CLASS, DEFAULT_ENCODING_REV, DEFAULT_TIMEOUT_MS,
    DEFAULT_VERTEX_API_VERSION, DEFAULT_VERTEX_PUBLISHER, EpochProvider, EpochSnapshot, FixedClock,
    GOOGLE_VERTEX_API_FAMILY, LogicalCallIdAllocator, PROVIDER_ID, PROVIDER_MODULE_ID,
    PROVIDER_VERSION, RetryPolicy, StaticEpochProvider, SystemClock, VertexGeminiConfig,
    VertexLocation, VertexSafetySetting, VertexServiceTier, VertexThinkingConfig,
    VertexThinkingLevel, model_family, resolve_vertex_endpoint, validate_location_str,
    validate_model_id, validate_project_id, validate_publisher,
};
pub use encode::{
    ALLOWED_IMAGE_MIME_TYPES, AllowedImageMime, ContributionResolver, EncodeOptions,
    EncodedImageBlock, EncodedVertexRequest, ImageDetail, ImageEncodeError, ImagePayloadLookup,
    ImagePayloadResolver, InMemoryContributionResolver, InMemoryImagePayloadResolver,
    MAX_INLINE_IMAGE_BYTES, MAX_TOTAL_INLINE_IMAGE_BYTES, MAX_VERTEX_REQUEST_IMAGES,
    MAX_VERTEX_STOP_SEQUENCES, compute_projection_digest, effective_model,
    encode_function_declaration, encode_tool_outcome, encode_vertex_request,
    encode_vertex_request_with_options,
};
pub use error::{MalformedCorrelationKind, VertexError};
pub use model_rules::{
    MODEL_RULES, VertexModelCapabilities, model_capabilities, model_supports_flex_tier,
    model_supports_function_response_parts,
};
pub use oms_contracts::{EffortPolicy, ProviderEvent as ProviderStreamEvent, ThinkingEffort};
pub use oms_provider_support::{
    DsmlHealMode, StreamHealConfig, ThinkingLoopConfig, ThinkingLoopDetection, ThinkingLoopKind,
};
pub use oms_sdk::Provider as ModelProvider;
pub use parse::{
    ParseContext, VertexSseParser, VertexStreamHooks, is_sse_response, parse_vertex_body,
    parse_vertex_body_with_hooks, parse_vertex_chunks, parse_vertex_chunks_with_hooks,
    parse_vertex_stream, parse_vertex_stream_with_hooks,
};
pub use provider::{MAX_VERTEX_FLEX_REQUEST_BYTES, VertexGeminiProvider};
pub use replay::{
    InMemoryReplayPayloadStore, ReplayPayloadStore, VertexCallCorrelation,
    VertexCorrelationPayload, VertexSignedBlocksPayload, VertexSignedPartKind,
    VertexSignedPartRecord, VertexSignedSegment, load_verified_payload, store_verified_payload,
};
pub use thinking::{
    GEMINI_25_BUDGET_HIGH, GEMINI_25_BUDGET_LOW, GEMINI_25_BUDGET_MAX, GEMINI_25_BUDGET_MEDIUM,
    GEMINI_25_BUDGET_MINIMAL, GEMINI_25_BUDGET_OFF, VertexCacheRetentionPlan, clamp_vertex_effort,
    default_vertex_effort, gemini_25_thinking_budget_for_effort, is_gemini_3_or_newer_model,
    is_gemini_25_flash_lite_model, is_gemini_25_model, map_vertex_service_tier_header,
    map_vertex_service_tier_header_for_location, resolve_gemini_25_thinking_budget,
    resolve_vertex_cache_retention, resolve_vertex_thinking_config, supported_vertex_efforts,
};
