//! Gemini 2.5 `thinkingBudget` mapping, model-aware effort clamping, `ServiceTier` header
//! routing, and `CacheRetention` resolution for Google Vertex AI.
//!
//! Aligns Vertex Gemini 2.5 integer `thinkingBudget` token counts (`off: 0`, clamped effort
//! budgets) with `oms-model-catalog` and maps Gemini 3+ models onto discrete `thinkingLevel`
//! wire values without breaking explicit [`VertexThinkingConfig`] overrides.

use oms_contracts::{
    CacheRetention, EffortPolicy, ModelRequestOptions, ServiceTier, ThinkingEffort,
};

use crate::{
    config::{
        VertexGeminiConfig, VertexLocation, VertexServiceTier, VertexThinkingConfig,
        VertexThinkingLevel,
    },
    model_rules::model_supports_flex_tier,
    provider::MAX_VERTEX_FLEX_REQUEST_BYTES,
};

/// Gemini 2.5 `thinkingBudget` token count disabling thinking (`0`).
pub const GEMINI_25_BUDGET_OFF: u32 = 0;

/// Gemini 2.5 `thinkingBudget` token count for [`ThinkingEffort::Minimal`].
pub const GEMINI_25_BUDGET_MINIMAL: u32 = 1_024;

/// Gemini 2.5 `thinkingBudget` token count for [`ThinkingEffort::Low`].
pub const GEMINI_25_BUDGET_LOW: u32 = 2_048;

/// Gemini 2.5 `thinkingBudget` token count for [`ThinkingEffort::Medium`].
pub const GEMINI_25_BUDGET_MEDIUM: u32 = 8_192;

/// Gemini 2.5 `thinkingBudget` token count for [`ThinkingEffort::High`].
pub const GEMINI_25_BUDGET_HIGH: u32 = 16_384;

/// Gemini 2.5 `thinkingBudget` token count for [`ThinkingEffort::Xhigh`] and
/// [`ThinkingEffort::Max`].
pub const GEMINI_25_BUDGET_MAX: u32 = 24_576;

const GEMINI_25_PRO_EFFORTS: &[ThinkingEffort] = &[
    ThinkingEffort::Low,
    ThinkingEffort::Medium,
    ThinkingEffort::High,
];

const GEMINI_25_FLASH_EFFORTS: &[ThinkingEffort] = &[
    ThinkingEffort::Off,
    ThinkingEffort::Minimal,
    ThinkingEffort::Low,
    ThinkingEffort::Medium,
    ThinkingEffort::High,
];

const GEMINI_3_PLUS_EFFORTS: &[ThinkingEffort] = &[
    ThinkingEffort::Minimal,
    ThinkingEffort::Low,
    ThinkingEffort::Medium,
    ThinkingEffort::High,
];

const NON_REASONING_EFFORTS: &[ThinkingEffort] = &[ThinkingEffort::Off];

/// Result of resolving a [`CacheRetention`] hint against Vertex AI's caching model.
///
/// Vertex AI `generateContent` uses caller-owned `cachedContent` resource names alongside
/// automatic implicit prefix caching and rejects unknown JSON fields fail-closed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VertexCacheRetentionPlan {
    /// Caller configured a Vertex context-cache resource name (`cachedContent`).
    ExplicitCachedContent {
        resource_name: String,
        retention: CacheRetention,
    },
    /// No explicit `cachedContent` resource is configured; Vertex relies on implicit prefix
    /// caching while honoring `retention` without emitting unsupported wire fields.
    ImplicitPrefixCaching { retention: CacheRetention },
}

impl VertexCacheRetentionPlan {
    /// Return the effective [`CacheRetention`] hint governing this request.
    pub const fn retention(&self) -> CacheRetention {
        match self {
            Self::ExplicitCachedContent { retention, .. }
            | Self::ImplicitPrefixCaching { retention } => *retention,
        }
    }

    /// Return the `cachedContent` resource name to emit on the wire JSON body, if any.
    pub fn cached_content_resource(&self) -> Option<&str> {
        match self {
            Self::ExplicitCachedContent { resource_name, .. } => Some(resource_name.as_str()),
            Self::ImplicitPrefixCaching { .. } => None,
        }
    }
}

/// Returns `true` when `model` targets a Gemini 2.5 model family (`gemini-2.5-*`).
pub fn is_gemini_25_model(model: &str) -> bool {
    model.trim().to_ascii_lowercase().contains("gemini-2.5")
}

/// Returns `true` when `model` targets a Gemini 2.5 Flash-Lite variant (non-reasoning by default).
pub fn is_gemini_25_flash_lite_model(model: &str) -> bool {
    model
        .trim()
        .to_ascii_lowercase()
        .contains("gemini-2.5-flash-lite")
}

/// Returns `true` when `model` targets Gemini 3+ (`gemini-3*` or `gemini-4*`), which uses
/// discrete `thinkingLevel` rather than integer `thinkingBudget`.
pub fn is_gemini_3_or_newer_model(model: &str) -> bool {
    let lower = model.trim().to_ascii_lowercase();
    lower.contains("gemini-3") || lower.contains("gemini-4")
}

/// Return the canonical ascending [`ThinkingEffort`] ladder supported by a Vertex Gemini model.
pub fn supported_vertex_efforts(model: &str) -> &'static [ThinkingEffort] {
    let lower = model.trim().to_ascii_lowercase();
    if lower.contains("gemini-2.5-flash-lite") {
        return NON_REASONING_EFFORTS;
    }
    if lower.contains("gemini-2.5-pro") {
        return GEMINI_25_PRO_EFFORTS;
    }
    if lower.contains("gemini-2.5") {
        return GEMINI_25_FLASH_EFFORTS;
    }
    if is_gemini_3_or_newer_model(&lower) {
        return GEMINI_3_PLUS_EFFORTS;
    }
    NON_REASONING_EFFORTS
}

/// Return the default [`ThinkingEffort`] used when [`EffortPolicy::Auto`] is requested for `model`.
pub fn default_vertex_effort(model: &str) -> ThinkingEffort {
    let lower = model.trim().to_ascii_lowercase();
    if lower.contains("gemini-2.5-flash-lite") {
        return ThinkingEffort::Off;
    }
    if lower.contains("gemini-2.5-pro") || is_gemini_3_or_newer_model(&lower) {
        return ThinkingEffort::High;
    }
    if lower.contains("gemini-2.5") {
        return ThinkingEffort::Medium;
    }
    ThinkingEffort::Off
}

/// Map a [`ThinkingEffort`] directly to its canonical Gemini 2.5 integer `thinkingBudget` token
/// count (`Off => 0`, `Minimal => 1024`, `Low => 2048`, `Medium => 8192`, `High => 16384`,
/// `Xhigh | Max => 24576`).
pub const fn gemini_25_thinking_budget_for_effort(effort: ThinkingEffort) -> u32 {
    match effort {
        ThinkingEffort::Off => GEMINI_25_BUDGET_OFF,
        ThinkingEffort::Minimal => GEMINI_25_BUDGET_MINIMAL,
        ThinkingEffort::Low => GEMINI_25_BUDGET_LOW,
        ThinkingEffort::Medium => GEMINI_25_BUDGET_MEDIUM,
        ThinkingEffort::High => GEMINI_25_BUDGET_HIGH,
        ThinkingEffort::Xhigh | ThinkingEffort::Max => GEMINI_25_BUDGET_MAX,
    }
}

/// Clamp `requested` onto `model`'s supported effort ladder, honoring an optional `parent_effort`
/// (for [`EffortPolicy::Inherit`]) and `ceiling` (for subagent or policy effort caps).
pub fn clamp_vertex_effort(
    model: &str,
    requested: EffortPolicy,
    parent_effort: Option<ThinkingEffort>,
    ceiling: Option<ThinkingEffort>,
) -> ThinkingEffort {
    let supported = supported_vertex_efforts(model);
    let model_default = default_vertex_effort(model);

    let desired = match requested {
        EffortPolicy::Auto => model_default,
        EffortPolicy::Persistent(effort) => effort,
        EffortPolicy::Inherit => parent_effort.unwrap_or(model_default),
    };

    let capped = match ceiling {
        Some(limit) if desired > limit => limit,
        _ => desired,
    };

    if supported.is_empty() {
        return ThinkingEffort::Off;
    }
    if supported.contains(&capped) {
        return capped;
    }
    if let Some(lower_or_eq) = supported
        .iter()
        .copied()
        .rev()
        .find(|&candidate| candidate <= capped)
    {
        return lower_or_eq;
    }
    let min_supported = supported.first().copied().unwrap_or(ThinkingEffort::Off);
    match ceiling {
        Some(limit) if min_supported > limit => ThinkingEffort::Off,
        _ => min_supported,
    }
}

/// Resolve the clamped Gemini 2.5 integer `thinkingBudget` token count for `model`, returning
/// `None` for non-Gemini-2.5 models or non-reasoning models such as `gemini-2.5-flash-lite`.
pub fn resolve_gemini_25_thinking_budget(
    model: &str,
    requested: EffortPolicy,
    parent_effort: Option<ThinkingEffort>,
    ceiling: Option<ThinkingEffort>,
) -> Option<u32> {
    if !is_gemini_25_model(model) || is_gemini_25_flash_lite_model(model) {
        return None;
    }
    let effective = clamp_vertex_effort(model, requested, parent_effort, ceiling);
    Some(gemini_25_thinking_budget_for_effort(effective))
}

/// Resolve a full [`VertexThinkingConfig`] from `model`, `requested` [`EffortPolicy`], optional
/// `parent_effort`, and optional `ceiling`.
///
/// - Gemini 2.5 reasoning models emit integer `thinkingBudget` (`0` with `includeThoughts: false`
///   when clamped to [`ThinkingEffort::Off`], and effort-clamped budgets with
///   `includeThoughts: true` otherwise).
/// - Gemini 3+ models emit discrete `thinkingLevel` (`MINIMAL` / `LOW` / `MEDIUM` / `HIGH`).
/// - Non-reasoning models (e.g. `gemini-2.5-flash-lite` or legacy Gemini 2.0) return `None`.
pub fn resolve_vertex_thinking_config(
    model: &str,
    requested: EffortPolicy,
    parent_effort: Option<ThinkingEffort>,
    ceiling: Option<ThinkingEffort>,
) -> Option<VertexThinkingConfig> {
    if is_gemini_25_model(model) {
        if is_gemini_25_flash_lite_model(model) {
            return None;
        }
        let effective = clamp_vertex_effort(model, requested, parent_effort, ceiling);
        let budget = gemini_25_thinking_budget_for_effort(effective);
        return Some(if budget == GEMINI_25_BUDGET_OFF {
            VertexThinkingConfig::off()
        } else {
            VertexThinkingConfig::with_budget(budget)
        });
    }

    if is_gemini_3_or_newer_model(model) {
        let effective = clamp_vertex_effort(model, requested, parent_effort, ceiling);
        let (include_thoughts, level) = match effective {
            ThinkingEffort::Off => (false, VertexThinkingLevel::Minimal),
            ThinkingEffort::Minimal => (true, VertexThinkingLevel::Minimal),
            ThinkingEffort::Low => (true, VertexThinkingLevel::Low),
            ThinkingEffort::Medium => (true, VertexThinkingLevel::Medium),
            ThinkingEffort::High | ThinkingEffort::Xhigh | ThinkingEffort::Max => {
                (true, VertexThinkingLevel::High)
            }
        };
        return Some(
            VertexThinkingConfig::with_level(level).with_include_thoughts(include_thoughts),
        );
    }

    None
}

const fn effective_vertex_service_tier(
    options_tier: ServiceTier,
    config_tier: Option<VertexServiceTier>,
) -> Option<VertexServiceTier> {
    match options_tier {
        ServiceTier::Fast | ServiceTier::UltraFast => Some(VertexServiceTier::Priority),
        ServiceTier::Slow => Some(VertexServiceTier::Flex),
        ServiceTier::Default => config_tier,
    }
}

/// Map per-request [`ServiceTier`] and fallback [`VertexServiceTier`] onto Vertex AI's
/// `x-vertex-ai-llm-shared-request-type` HTTP header value.
///
/// - [`ServiceTier::Fast`] / [`ServiceTier::UltraFast`] -> `Some("priority")`
/// - [`ServiceTier::Slow`] -> `Some("flex")`
/// - [`ServiceTier::Default`] -> honors `config_tier` (`Priority` -> `Some("priority")`,
///   `Flex` -> `Some("flex")`, `Standard` / `None` -> `None`)
pub const fn map_vertex_service_tier_header(
    options_tier: ServiceTier,
    config_tier: Option<VertexServiceTier>,
) -> Option<&'static str> {
    match effective_vertex_service_tier(options_tier, config_tier) {
        Some(tier) => tier.as_wire_str(),
        None => None,
    }
}

/// Map per-request [`ServiceTier`] and fallback [`VertexServiceTier`] onto Vertex AI's
/// `x-vertex-ai-llm-shared-request-type` HTTP header value for `location`.
///
/// - Vertex Flex pay-as-you-go (`"flex"`) is only supported on [`VertexLocation::Global`].
/// - Vertex Priority pay-as-you-go (`"priority"`) is only supported on `global`, `us`, or `eu`.
pub fn map_vertex_service_tier_header_for_location(
    options_tier: ServiceTier,
    config_tier: Option<VertexServiceTier>,
    location: &VertexLocation,
) -> Option<&'static str> {
    match effective_vertex_service_tier(options_tier, config_tier) {
        Some(VertexServiceTier::Flex) if !location.supports_flex_tier() => None,
        Some(VertexServiceTier::Priority) if !location.supports_priority_tier() => None,
        Some(tier) => tier.as_wire_str(),
        None => None,
    }
}

/// Map per-request [`ServiceTier`] and fallback [`VertexServiceTier`] onto Vertex AI's
/// `x-vertex-ai-llm-shared-request-type` HTTP header value, enforcing location, model, and
/// 20 MB Flex body limits (`CS-85`).
pub(crate) fn map_vertex_service_tier_header_for_request(
    options_tier: ServiceTier,
    config_tier: Option<VertexServiceTier>,
    location: &VertexLocation,
    model: &str,
    body_bytes_len: usize,
) -> Option<&'static str> {
    match map_vertex_service_tier_header_for_location(options_tier, config_tier, location) {
        Some("flex")
            if !model_supports_flex_tier(model)
                || body_bytes_len > MAX_VERTEX_FLEX_REQUEST_BYTES =>
        {
            None
        }
        other => other,
    }
}

/// Resolve the effective [`VertexCacheRetentionPlan`] combining `config` defaults with per-request
/// [`ModelRequestOptions::cache_retention`].
pub fn resolve_vertex_cache_retention(
    config: &VertexGeminiConfig,
    options: Option<&ModelRequestOptions>,
) -> VertexCacheRetentionPlan {
    let requested = options.map_or(CacheRetention::Default, |opts| opts.cache_retention);
    let effective_retention = match requested {
        CacheRetention::Default => config.cache_retention,
        explicit => explicit,
    };

    if let Some(resource_name) = config
        .cached_content
        .as_deref()
        .map(str::trim)
        .filter(|name| !name.is_empty())
    {
        VertexCacheRetentionPlan::ExplicitCachedContent {
            resource_name: resource_name.to_owned(),
            retention: effective_retention,
        }
    } else {
        VertexCacheRetentionPlan::ImplicitPrefixCaching {
            retention: effective_retention,
        }
    }
}
