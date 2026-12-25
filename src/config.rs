//! Google Vertex AI regional/global endpoint resolution, strict input validation and
//! `OAuth2` brokered auth config, and the shared epoch, clock and `LogicalCallId` sources
//! the provider uses (RFC-0001 v5 §2.2, §4.3, §4.4 Slot 1, R19, B5).

use std::collections::BTreeMap;

use oms_contracts::{
    CacheRetention, EffortPolicy, ProviderAccountAffinity, RedirectPolicy, ReplayCompatibilityKey,
    SecretHandleId, ThinkingEffort,
};
pub use oms_provider_support::{LogicalCallIdAllocator, RetryPolicy};
pub use oms_sdk::{
    AtomicEpochProvider, Clock, EpochProvider, EpochSnapshot, FixedClock, StaticEpochProvider,
    SystemClock,
};
use serde::{Deserialize, Serialize};
use url::Url;

use crate::error::VertexError;

/// Canonical OMS module identifier advertised in `oms-module.toml`.
pub const PROVIDER_MODULE_ID: &str = "oms/provider-vertex";

/// Stable provider identifier returned by [`oms_sdk::Provider::provider_id`].
pub const PROVIDER_ID: &str = "google-vertex";

/// Package version of `oms-provider-vertex`.
pub const PROVIDER_VERSION: &str = "0.1.0";

/// API family tag embedded in [`ReplayCompatibilityKey`].
pub const GOOGLE_VERTEX_API_FAMILY: &str = "google_vertex";

/// Default Vertex AI publisher segment (`publishers/google`).
pub const DEFAULT_VERTEX_PUBLISHER: &str = "google";

/// Default Vertex AI REST API version path segment (`v1`).
pub const DEFAULT_VERTEX_API_VERSION: &str = "v1";

/// Default model compatibility class for [`ReplayCompatibilityKey`].
pub const DEFAULT_COMPAT_CLASS: &str = "google-vertex-gemini-v1";

/// Default request/response encoding revision for [`ReplayCompatibilityKey`].
pub const DEFAULT_ENCODING_REV: &str = "vertex-gemini-v1";

/// Default for [`VertexGeminiConfig::timeout_ms`].
pub const DEFAULT_TIMEOUT_MS: u64 = 120_000;

/// Target Vertex AI location controlling endpoint host selection.
///
/// - [`VertexLocation::Global`] -> `https://aiplatform.googleapis.com/{api_version}/...` (`locations/global`)
/// - [`VertexLocation::Regional`] e.g. `"us-central1"` / `"europe-west4"` ->
///   `https://{location}-aiplatform.googleapis.com/{api_version}/...`
/// - Multi-region REP codes `"us"` / `"eu"` -> `https://aiplatform.{location}.rep.googleapis.com/{api_version}/...`
///   (matching upstream `resolveVertexEndpointHost`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VertexLocation {
    Global,
    Regional(String),
}

impl VertexLocation {
    /// Parse and strictly validate a Vertex location string (`"global"` or regional identifier
    /// such as `"us-central1"` / `"europe-west4"`).
    pub fn parse(raw: &str) -> Result<Self, VertexError> {
        let valid = validate_location_str(raw)?;
        if valid == "global" {
            Ok(Self::Global)
        } else {
            Ok(Self::Regional(valid.to_owned()))
        }
    }

    /// Return the location path segment (`"global"` or region identifier).
    pub fn as_str(&self) -> &str {
        match self {
            Self::Global => "global",
            Self::Regional(region) => region.as_str(),
        }
    }

    /// Resolve the official Vertex AI API hostname for this location, failing closed if invalid.
    pub fn endpoint_host(&self) -> Result<String, VertexError> {
        let loc = validate_location_str(self.as_str())?;
        if loc == "global" {
            Ok("aiplatform.googleapis.com".to_owned())
        } else if loc == "eu" || loc == "us" {
            Ok(format!("aiplatform.{loc}.rep.googleapis.com"))
        } else {
            Ok(format!("{loc}-aiplatform.googleapis.com"))
        }
    }

    /// Returns `true` when this location supports Vertex AI Flex pay-as-you-go (`global` only).
    pub const fn supports_flex_tier(&self) -> bool {
        matches!(self, Self::Global)
    }

    /// Returns `true` when this location supports Vertex AI Priority pay-as-you-go
    /// (`global`, `us`, or `eu` endpoints only).
    pub fn supports_priority_tier(&self) -> bool {
        matches!(self.as_str(), "global" | "us" | "eu")
    }
}

/// Thinking effort level for Vertex Gemini 2.5+/3+ `generationConfig.thinkingConfig.thinkingLevel`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VertexThinkingLevel {
    #[serde(rename = "MINIMAL")]
    Minimal,
    #[serde(rename = "LOW")]
    Low,
    #[serde(rename = "MEDIUM")]
    Medium,
    #[serde(rename = "HIGH")]
    High,
}

impl VertexThinkingLevel {
    pub const fn as_wire_str(self) -> &'static str {
        match self {
            Self::Minimal => "MINIMAL",
            Self::Low => "LOW",
            Self::Medium => "MEDIUM",
            Self::High => "HIGH",
        }
    }
}

/// Vertex Gemini thinking configuration serialized inside `generationConfig.thinkingConfig`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VertexThinkingConfig {
    /// Whether to request thought summary parts (`thought: true`).
    #[serde(default = "default_true")]
    pub include_thoughts: bool,
    /// Optional explicit token budget (`thinkingBudget`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_budget: Option<u32>,
    /// Optional discrete thinking level (`thinkingLevel`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_level: Option<VertexThinkingLevel>,
}

impl VertexThinkingConfig {
    /// Construct a thinking config that explicitly disables Gemini 2.5 thinking
    /// (`thinkingBudget: 0`, `includeThoughts: false`).
    pub const fn off() -> Self {
        Self {
            include_thoughts: false,
            thinking_budget: Some(0),
            thinking_level: None,
        }
    }

    /// Construct a thinking config requesting thought summaries with an explicit token budget.
    pub const fn with_budget(budget: u32) -> Self {
        Self {
            include_thoughts: true,
            thinking_budget: Some(budget),
            thinking_level: None,
        }
    }

    /// Construct a thinking config requesting thought summaries with a discrete thinking level.
    pub const fn with_level(level: VertexThinkingLevel) -> Self {
        Self {
            include_thoughts: true,
            thinking_budget: None,
            thinking_level: Some(level),
        }
    }

    /// Override whether thought summary parts (`thought: true`) are included in responses.
    pub const fn with_include_thoughts(mut self, include_thoughts: bool) -> Self {
        self.include_thoughts = include_thoughts;
        self
    }
}

/// Vertex AI safety filter setting serialized in `safetySettings`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VertexSafetySetting {
    pub category: String,
    pub threshold: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<String>,
}

impl VertexSafetySetting {
    pub fn new(category: impl Into<String>, threshold: impl Into<String>) -> Self {
        Self {
            category: category.into(),
            threshold: threshold.into(),
            method: None,
        }
    }

    /// Permissive Vertex AI defaults matching upstream `google-vertex.ts`.
    pub fn permissive_defaults() -> Vec<Self> {
        vec![
            Self::new("HARM_CATEGORY_HATE_SPEECH", "OFF"),
            Self::new("HARM_CATEGORY_DANGEROUS_CONTENT", "OFF"),
            Self::new("HARM_CATEGORY_SEXUALLY_EXPLICIT", "OFF"),
            Self::new("HARM_CATEGORY_HARASSMENT", "OFF"),
        ]
    }
}

/// Vertex AI shared-request service tier header control (`x-vertex-ai-llm-shared-request-type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VertexServiceTier {
    Standard,
    Priority,
    Flex,
}

impl VertexServiceTier {
    /// Wire value for `x-vertex-ai-llm-shared-request-type`, or `None` for standard pay-as-you-go.
    pub const fn as_wire_str(self) -> Option<&'static str> {
        match self {
            Self::Standard => None,
            Self::Priority => Some("priority"),
            Self::Flex => Some("flex"),
        }
    }
}

/// Configuration for [`crate::VertexGeminiProvider`].
///
/// Strictly stores an opaque [`SecretHandleId`] for `OAuth2` Bearer injection at the
/// [`oms_sdk::HttpCredentialBroker`] boundary (NEVER raw OAuth access tokens or API keys!).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VertexGeminiConfig {
    /// Google Cloud project identifier (validated fail-closed against traversal/injection).
    pub project_id: String,
    /// Vertex AI location (`Global` or regional e.g. `"us-central1"` / `"europe-west4"`).
    pub location: VertexLocation,
    /// Publisher segment in the Vertex resource path (defaults to `"google"`).
    #[serde(default = "default_publisher")]
    pub publisher: String,
    /// REST API version segment (defaults to `"v1"`; may be set to `"v1beta1"` when needed).
    #[serde(default = "default_api_version")]
    pub api_version: String,
    /// Optional validated custom endpoint base URL for Private Service Connect / VPC gateways.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint_override: Option<String>,
    /// Default Gemini model identifier (e.g. `"gemini-2.5-pro"`).
    pub model: String,
    /// Account affinity tag scoped into [`ReplayCompatibilityKey`].
    pub account_affinity: ProviderAccountAffinity,
    /// Opaque host-brokered `OAuth2` Bearer secret handle (NEVER raw token bytes!).
    pub secret_handle: SecretHandleId,
    /// Optional GCP billing/quota project sent via `x-goog-user-project` header.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quota_project_id: Option<String>,
    /// Compatibility class scoped into [`ReplayCompatibilityKey`] together with the model family.
    pub compat_class: String,
    /// Encoding revision scoped into [`ReplayCompatibilityKey`].
    pub encoding_rev: String,
    /// Optional system instruction override serialized into `systemInstruction`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_instruction_override: Option<String>,
    /// Optional `generationConfig.maxOutputTokens`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    /// Optional `generationConfig.thinkingConfig` override (takes precedence over `thinking_effort`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<VertexThinkingConfig>,
    /// Optional model-aware [`EffortPolicy`] resolved dynamically into Gemini 2.5 integer
    /// `thinkingBudget` (`off: 0`, effort-clamped budgets) or Gemini 3+ `thinkingLevel`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_effort: Option<EffortPolicy>,
    /// Optional upper ceiling clamping [`Self::thinking_effort`] (e.g. for subagent effort caps).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_effort_ceiling: Option<ThinkingEffort>,
    /// Optional Vertex AI `safetySettings` entries.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub safety_settings: Vec<VertexSafetySetting>,
    /// Optional Vertex AI billing/audit `labels` map.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub labels: BTreeMap<String, String>,
    /// Optional caller-owned Vertex context-cache resource name (`cachedContent`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_content: Option<String>,
    /// Default prompt-cache retention hint when per-request `ModelRequestOptions::cache_retention`
    /// is [`CacheRetention::Default`].
    #[serde(default)]
    pub cache_retention: CacheRetention,
    /// Optional Vertex request service tier header control (`x-vertex-ai-llm-shared-request-type`).
    /// `Flex` is sent only on [`VertexLocation::Global`] for Flex-supported models with request
    /// bodies up to 20 MB; `Priority` is sent only on `global`, `us`, or `eu` locations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<VertexServiceTier>,
    /// Redirect reauthorization policy passed to [`oms_sdk::HttpCredentialBroker`].
    /// Defaults to [`RedirectPolicy::DenyAll`] (fail closed per B5).
    #[serde(default)]
    pub redirect_policy: RedirectPolicy,
    /// Longest wait for the response headers and for each next part of the body, in milliseconds.
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    /// Whether to target `:streamGenerateContent?alt=sse` (`true`) or `:generateContent` (`false`).
    #[serde(default = "default_true")]
    pub stream: bool,
    /// Bounded pre-delta transient HTTP and empty-completion retry policy (`R9`, `R13`).
    #[serde(default)]
    pub retry_policy: RetryPolicy,
}

fn default_publisher() -> String {
    DEFAULT_VERTEX_PUBLISHER.to_owned()
}

fn default_api_version() -> String {
    DEFAULT_VERTEX_API_VERSION.to_owned()
}

const fn default_timeout_ms() -> u64 {
    DEFAULT_TIMEOUT_MS
}

const fn default_true() -> bool {
    true
}

impl VertexGeminiConfig {
    /// Create a new Vertex AI Gemini configuration with secure defaults
    /// (`RedirectPolicy::DenyAll`, publisher `"google"`, API version `"v1"`, SSE streaming enabled).
    pub fn new(
        project_id: impl Into<String>,
        location: VertexLocation,
        model: impl Into<String>,
        account_affinity: ProviderAccountAffinity,
        secret_handle: SecretHandleId,
    ) -> Self {
        Self {
            project_id: project_id.into(),
            location,
            publisher: DEFAULT_VERTEX_PUBLISHER.to_owned(),
            api_version: DEFAULT_VERTEX_API_VERSION.to_owned(),
            endpoint_override: None,
            model: model.into(),
            account_affinity,
            secret_handle,
            quota_project_id: None,
            compat_class: DEFAULT_COMPAT_CLASS.to_owned(),
            encoding_rev: DEFAULT_ENCODING_REV.to_owned(),
            system_instruction_override: None,
            max_output_tokens: None,
            thinking: None,
            thinking_effort: None,
            thinking_effort_ceiling: None,
            safety_settings: Vec::new(),
            labels: BTreeMap::new(),
            cached_content: None,
            cache_retention: CacheRetention::Default,
            service_tier: None,
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            stream: true,
            retry_policy: RetryPolicy::default(),
        }
    }

    pub fn with_publisher(mut self, publisher: impl Into<String>) -> Self {
        self.publisher = publisher.into();
        self
    }

    pub fn with_api_version(mut self, api_version: impl Into<String>) -> Self {
        self.api_version = api_version.into();
        self
    }

    pub fn with_endpoint_override(mut self, endpoint_override: impl Into<String>) -> Self {
        self.endpoint_override = Some(endpoint_override.into());
        self
    }

    pub fn with_quota_project_id(mut self, quota_project_id: impl Into<String>) -> Self {
        self.quota_project_id = Some(quota_project_id.into());
        self
    }

    pub fn with_compat_class(mut self, compat_class: impl Into<String>) -> Self {
        self.compat_class = compat_class.into();
        self
    }

    pub fn with_encoding_rev(mut self, encoding_rev: impl Into<String>) -> Self {
        self.encoding_rev = encoding_rev.into();
        self
    }

    pub fn with_system_instruction_override(mut self, instruction: impl Into<String>) -> Self {
        self.system_instruction_override = Some(instruction.into());
        self
    }

    pub fn with_max_output_tokens(mut self, max_output_tokens: u32) -> Self {
        self.max_output_tokens = Some(max_output_tokens);
        self
    }

    pub fn with_thinking(mut self, thinking: VertexThinkingConfig) -> Self {
        self.thinking = Some(thinking);
        self
    }

    /// Configure a model-aware persistent [`ThinkingEffort`] resolved into Gemini 2.5
    /// `thinkingBudget` or Gemini 3+ `thinkingLevel` at encode time.
    pub const fn with_thinking_effort(mut self, effort: ThinkingEffort) -> Self {
        self.thinking_effort = Some(EffortPolicy::Persistent(effort));
        self
    }

    /// Configure a model-aware [`EffortPolicy`] resolved into Gemini 2.5 `thinkingBudget` or
    /// Gemini 3+ `thinkingLevel` at encode time.
    pub const fn with_effort_policy(mut self, policy: EffortPolicy) -> Self {
        self.thinking_effort = Some(policy);
        self
    }

    /// Cap model-aware [`Self::thinking_effort`] resolution at `ceiling`.
    pub const fn with_thinking_effort_ceiling(mut self, ceiling: ThinkingEffort) -> Self {
        self.thinking_effort_ceiling = Some(ceiling);
        self
    }

    pub fn with_safety_settings(mut self, safety_settings: Vec<VertexSafetySetting>) -> Self {
        self.safety_settings = safety_settings;
        self
    }

    pub fn with_labels(mut self, labels: BTreeMap<String, String>) -> Self {
        self.labels = labels;
        self
    }

    pub fn with_label(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.labels.insert(key.into(), value.into());
        self
    }

    pub fn with_cached_content(mut self, cached_content: impl Into<String>) -> Self {
        self.cached_content = Some(cached_content.into());
        self
    }

    /// Set the default [`CacheRetention`] hint used when per-request options leave retention at
    /// [`CacheRetention::Default`].
    pub const fn with_cache_retention(mut self, cache_retention: CacheRetention) -> Self {
        self.cache_retention = cache_retention;
        self
    }

    pub fn with_service_tier(mut self, service_tier: VertexServiceTier) -> Self {
        self.service_tier = Some(service_tier);
        self
    }

    pub fn with_redirect_policy(mut self, redirect_policy: RedirectPolicy) -> Self {
        self.redirect_policy = redirect_policy;
        self
    }

    pub fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = timeout_ms;
        self
    }

    pub fn with_stream(mut self, stream: bool) -> Self {
        self.stream = stream;
        self
    }

    /// Override the bounded pre-delta transient HTTP and empty-completion [`RetryPolicy`].
    pub const fn with_retry_policy(mut self, retry_policy: RetryPolicy) -> Self {
        self.retry_policy = retry_policy;
        self
    }

    /// Build and strictly validate the exact Vertex AI Gemini endpoint URL for `model`.
    pub fn endpoint_url_for_model(&self, model: &str) -> Result<Url, VertexError> {
        resolve_vertex_endpoint(self, Some(model))
    }

    /// Validate structural and security invariants of this configuration fail-closed.
    pub fn validate(&self) -> Result<(), VertexError> {
        let _ = resolve_vertex_endpoint(self, None)?;

        if let Some(ref quota_proj) = self.quota_project_id {
            let _ = validate_project_id(quota_proj)?;
        }
        if let Some(ref thinking) = self.thinking {
            if thinking.thinking_budget.is_some() && thinking.thinking_level.is_some() {
                return Err(VertexError::InvalidConfig(
                    "thinkingConfig must not set both `thinking_budget` and `thinking_level`"
                        .to_owned(),
                ));
            }
        }
        if let Some(ref cached) = self.cached_content {
            if cached.trim().is_empty() || cached.bytes().any(|byte| byte < 0x20 || byte == 0x7F) {
                return Err(VertexError::InvalidConfig(
                    "cached_content must be non-empty without control characters".to_owned(),
                ));
            }
        }
        for (key, value) in &self.labels {
            if key.trim().is_empty() || key.contains('\r') || key.contains('\n') {
                return Err(VertexError::InvalidConfig(format!(
                    "invalid Vertex label key `{key}`"
                )));
            }
            if value.contains('\r') || value.contains('\n') {
                return Err(VertexError::InvalidConfig(format!(
                    "invalid Vertex label value for key `{key}`"
                )));
            }
        }
        if self.compat_class.trim().is_empty() {
            return Err(VertexError::InvalidConfig(
                "compat_class must not be empty".to_owned(),
            ));
        }
        if self.encoding_rev.trim().is_empty() {
            return Err(VertexError::InvalidConfig(
                "encoding_rev must not be empty".to_owned(),
            ));
        }
        if self.timeout_ms == 0 {
            return Err(VertexError::InvalidConfig(
                "timeout_ms must be greater than zero".to_owned(),
            ));
        }
        // RFC-0001 R19 / B5: Provider enforces strict redirect policies (DenyAll or SameOriginOnly).
        match &self.redirect_policy {
            RedirectPolicy::DenyAll | RedirectPolicy::SameOriginOnly => {}
            RedirectPolicy::AllowListedOrigins { .. } => {
                return Err(VertexError::InvalidConfig(
                    "Google Vertex AI provider only permits RedirectPolicy::DenyAll or SameOriginOnly"
                        .to_owned(),
                ));
            }
        }
        Ok(())
    }

    /// Derive the full [`ReplayCompatibilityKey`] scoping durable `ReplayAttachment`s
    /// (`thoughtSignature` blocks and function-call correlation metadata).
    ///
    /// The key is for the configured model.
    pub fn compatibility_key(&self) -> ReplayCompatibilityKey {
        self.compatibility_key_for_model(&self.model)
    }

    /// Derive the [`ReplayCompatibilityKey`] for `model`, which a request plan can choose.
    pub fn compatibility_key_for_model(&self, model: &str) -> ReplayCompatibilityKey {
        let endpoint = resolve_vertex_base_url(self).unwrap_or_else(|_| {
            format!(
                "vertex://{}/{}",
                self.project_id.trim(),
                self.location.as_str()
            )
        });
        ReplayCompatibilityKey {
            provider_impl: PROVIDER_MODULE_ID.to_owned(),
            api_family: GOOGLE_VERTEX_API_FAMILY.to_owned(),
            endpoint,
            account_scope: self.account_affinity.clone(),
            model_compat_class: format!("{}:{}", self.compat_class, model_family(model)),
            encoding_rev: self.encoding_rev.clone(),
        }
    }
}

/// Model family of `model`: its name without `-latest` or a version such as `-001` or `@001`.
///
/// Thought signatures are only replayed to the family that produced them.
pub fn model_family(model: &str) -> String {
    let name = model.trim().to_ascii_lowercase();
    let name = name.split('@').next().unwrap_or(&name);
    let is_version =
        |suffix: &str| suffix.len() == 3 && suffix.bytes().all(|byte| byte.is_ascii_digit());
    name.rsplit_once('-')
        .filter(|(_, suffix)| *suffix == "latest" || is_version(suffix))
        .map_or(name, |(family, _)| family)
        .to_owned()
}

// The errors of these checks name the field but not its value, because the value can contain a key.

/// Strictly validate a Vertex `project_id` path segment fail-closed (RFC-0001 R19).
///
/// Rejects empty values, path traversal (`..`), `/`, `\`, `?`, `#`, `&`, `%`, `@`,
/// whitespace, NUL bytes, and embedded `key=` query patterns.
pub fn validate_project_id(raw: &str) -> Result<&str, VertexError> {
    if raw.is_empty() || raw.len() > 128 {
        return Err(VertexError::InvalidConfig(
            "project_id must be 1..=128 characters".to_owned(),
        ));
    }
    if raw.chars().any(char::is_whitespace) {
        return Err(VertexError::InvalidConfig(
            "project_id must not contain whitespace".to_owned(),
        ));
    }
    reject_forbidden_segment_patterns("project_id", raw)?;
    if !raw
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b':'))
    {
        return Err(VertexError::InvalidConfig(
            "project_id contains invalid characters".to_owned(),
        ));
    }
    if raw.starts_with('.') || raw.ends_with('.') {
        return Err(VertexError::InvalidConfig(
            "project_id must not start or end with '.'".to_owned(),
        ));
    }
    Ok(raw)
}

/// Strictly validate a Vertex `location` segment (`"global"` or GCP region such as `"us-central1"`).
pub fn validate_location_str(raw: &str) -> Result<&str, VertexError> {
    if raw.is_empty() || raw.len() > 64 {
        return Err(VertexError::InvalidConfig(
            "location must be 1..=64 characters".to_owned(),
        ));
    }
    if raw.chars().any(char::is_whitespace) {
        return Err(VertexError::InvalidConfig(
            "location must not contain whitespace".to_owned(),
        ));
    }
    reject_forbidden_segment_patterns("location", raw)?;
    if !raw
        .bytes()
        .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
    {
        return Err(VertexError::InvalidConfig(
            "location may only contain lowercase ASCII letters, digits, and '-'".to_owned(),
        ));
    }
    if raw.starts_with('-') || raw.ends_with('-') {
        return Err(VertexError::InvalidConfig(
            "location must not start or end with '-'".to_owned(),
        ));
    }
    Ok(raw)
}

/// Strictly validate a Vertex `publisher` segment (default `"google"`).
pub fn validate_publisher(raw: &str) -> Result<&str, VertexError> {
    if raw.is_empty() || raw.len() > 64 {
        return Err(VertexError::InvalidConfig(
            "publisher must be 1..=64 characters".to_owned(),
        ));
    }
    if raw.chars().any(char::is_whitespace) {
        return Err(VertexError::InvalidConfig(
            "publisher must not contain whitespace".to_owned(),
        ));
    }
    reject_forbidden_segment_patterns("publisher", raw)?;
    if !raw
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
    {
        return Err(VertexError::InvalidConfig(
            "publisher contains invalid characters".to_owned(),
        ));
    }
    Ok(raw)
}

/// Strictly validate a Vertex `model_id` segment fail-closed (RFC-0001 R19).
///
/// Rejects empty values, path traversal (`..`), `/`, `\`, `?`, `#`, `&`, `%`,
/// whitespace, NUL bytes, and embedded `key=` patterns.
pub fn validate_model_id(raw: &str) -> Result<&str, VertexError> {
    if raw.is_empty() || raw.len() > 128 {
        return Err(VertexError::InvalidConfig(
            "model_id must be 1..=128 characters".to_owned(),
        ));
    }
    if raw.chars().any(char::is_whitespace) {
        return Err(VertexError::InvalidConfig(
            "model_id must not contain whitespace".to_owned(),
        ));
    }
    reject_forbidden_segment_patterns("model_id", raw)?;
    if raw.starts_with('.') || raw.ends_with('.') {
        return Err(VertexError::InvalidConfig(
            "model_id must not start or end with '.'".to_owned(),
        ));
    }
    if !raw
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'@'))
    {
        return Err(VertexError::InvalidConfig(
            "model_id contains invalid characters".to_owned(),
        ));
    }
    Ok(raw)
}

fn validate_api_version(raw: &str) -> Result<&str, VertexError> {
    if raw.is_empty() || raw.len() > 32 {
        return Err(VertexError::InvalidConfig(
            "api_version must be 1..=32 characters".to_owned(),
        ));
    }
    if !raw.bytes().all(|byte| byte.is_ascii_alphanumeric()) {
        return Err(VertexError::InvalidConfig(
            "api_version must be alphanumeric (e.g. `v1` or `v1beta1`)".to_owned(),
        ));
    }
    Ok(raw)
}

fn reject_forbidden_segment_patterns(field: &str, raw: &str) -> Result<(), VertexError> {
    let lower = raw.to_ascii_lowercase();
    if raw.contains("..")
        || raw.contains('/')
        || raw.contains('\\')
        || raw.contains('?')
        || raw.contains('#')
        || raw.contains('&')
        || raw.contains('%')
        || raw.bytes().any(|byte| byte == 0)
        || lower.contains("key=")
    {
        return Err(VertexError::InvalidConfig(format!(
            "{field} contains forbidden path/query/traversal characters"
        )));
    }
    Ok(())
}

fn has_url_path_traversal(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    path.split('/').any(|seg| seg == ".." || seg == ".")
        || path.contains('\\')
        || lower.contains("%2e")
        || lower.contains("%2f")
        || lower.contains("%5c")
        || lower.contains("%00")
}

fn resolve_vertex_base_url(config: &VertexGeminiConfig) -> Result<String, VertexError> {
    let api_version = validate_api_version(&config.api_version)?;

    if let Some(ref raw_override) = config.endpoint_override {
        // The URL is not shown in errors, because it can contain a password or a key.
        if raw_override.bytes().any(|byte| byte.is_ascii_control()) {
            return Err(VertexError::InvalidConfig(
                "endpoint_override must not contain ASCII control characters".to_owned(),
            ));
        }
        let trimmed = raw_override.trim();
        if trimmed.is_empty() {
            return Err(VertexError::InvalidConfig(
                "endpoint_override must not be empty when set".to_owned(),
            ));
        }
        if trimmed.chars().any(char::is_whitespace) {
            return Err(VertexError::InvalidConfig(
                "endpoint_override must not contain whitespace".to_owned(),
            ));
        }
        let Some((raw_scheme, after_scheme)) = trimmed.split_once("://") else {
            return Err(VertexError::InvalidConfig(
                "endpoint_override must begin with https:// or http://".to_owned(),
            ));
        };
        if !(raw_scheme.eq_ignore_ascii_case("https") || raw_scheme.eq_ignore_ascii_case("http")) {
            return Err(VertexError::InvalidConfig(format!(
                "unsupported endpoint_override scheme `{raw_scheme}`; only https and http are permitted"
            )));
        }
        let before_query_or_frag = after_scheme.split(['?', '#']).next().unwrap_or("");
        if before_query_or_frag.contains('\\') {
            return Err(VertexError::InvalidConfig(
                "endpoint_override must not contain backslashes".to_owned(),
            ));
        }
        let (raw_authority, raw_path) = before_query_or_frag
            .split_once('/')
            .map_or((before_query_or_frag, ""), |(authority, path)| {
                (authority, path)
            });
        if raw_authority.contains('@') {
            return Err(VertexError::InvalidConfig(
                "endpoint_override must not contain embedded userinfo (user:pass@host)".to_owned(),
            ));
        }
        if has_url_path_traversal(raw_path) {
            return Err(VertexError::InvalidConfig(
                "endpoint_override path must not contain traversal segments".to_owned(),
            ));
        }

        let parsed = Url::parse(trimmed).map_err(|err| {
            VertexError::InvalidConfig(format!("invalid endpoint_override: {err}"))
        })?;
        match parsed.scheme() {
            "https" | "http" => {}
            other => {
                return Err(VertexError::InvalidConfig(format!(
                    "unsupported endpoint_override scheme `{other}`; only https and http are permitted"
                )));
            }
        }
        if parsed.host_str().is_none() {
            return Err(VertexError::InvalidConfig(
                "endpoint_override must include a valid host".to_owned(),
            ));
        }
        if !parsed.username().is_empty() || parsed.password().is_some() {
            return Err(VertexError::InvalidConfig(
                "endpoint_override must not contain embedded userinfo (user:pass@host)".to_owned(),
            ));
        }
        if parsed.fragment().is_some() {
            return Err(VertexError::InvalidConfig(
                "endpoint_override must not contain a fragment".to_owned(),
            ));
        }
        // RFC-0001 R19: Reject any query string (including `?key=...` API key params!) fail-closed.
        if parsed.query().is_some() {
            return Err(VertexError::InvalidConfig(
                "endpoint_override must NOT contain query parameters (such as ?key=...); use opaque SecretHandleId"
                    .to_owned(),
            ));
        }
        if has_url_path_traversal(parsed.path()) {
            return Err(VertexError::InvalidConfig(
                "endpoint_override path must not contain traversal segments".to_owned(),
            ));
        }

        let trimmed_no_slash = trimmed.trim_end_matches('/');
        if parsed.path().is_empty() || parsed.path() == "/" {
            Ok(format!("{trimmed_no_slash}/{api_version}"))
        } else {
            Ok(trimmed_no_slash.to_owned())
        }
    } else {
        let host = config.location.endpoint_host()?;
        Ok(format!("https://{host}/{api_version}"))
    }
}

/// Resolve and strictly validate the exact Vertex AI Gemini streaming or unary URL:
/// `{base}/projects/{project}/locations/{location}/publishers/{publisher}/models/{model}:streamGenerateContent?alt=sse`
/// (or `:generateContent` when `config.stream == false`).
pub fn resolve_vertex_endpoint(
    config: &VertexGeminiConfig,
    model_override: Option<&str>,
) -> Result<Url, VertexError> {
    let base = resolve_vertex_base_url(config)?;
    let project = validate_project_id(&config.project_id)?;
    let location = validate_location_str(config.location.as_str())?;
    let publisher = validate_publisher(&config.publisher)?;

    let chosen_model = match model_override {
        Some(name) if !name.is_empty() => name,
        _ => config.model.as_str(),
    };
    let model = validate_model_id(chosen_model)?;

    let suffix = if config.stream {
        ":streamGenerateContent?alt=sse"
    } else {
        ":generateContent"
    };

    let full = format!(
        "{base}/projects/{project}/locations/{location}/publishers/{publisher}/models/{model}{suffix}"
    );
    let url = Url::parse(&full).map_err(|err| {
        VertexError::InvalidConfig(format!("failed to build Vertex endpoint URL: {err}"))
    })?;

    // Final fail-closed sanity check on assembled URL.
    if !url.username().is_empty() || url.password().is_some() {
        return Err(VertexError::InvalidConfig(
            "resolved Vertex endpoint URL must not contain userinfo".to_owned(),
        ));
    }
    for (name, _) in url.query_pairs() {
        let lower = name.to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "key" | "api_key" | "api-key" | "apikey" | "access_token" | "token"
        ) {
            return Err(VertexError::InvalidConfig(format!(
                "resolved Vertex endpoint URL must not carry credential query param `{name}`"
            )));
        }
    }

    Ok(url)
}
