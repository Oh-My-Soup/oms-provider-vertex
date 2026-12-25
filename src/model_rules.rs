//! Capability rules for Google Vertex AI Gemini models (`CS-85`).

use oms_provider_support::{ModelRule, find_model_rule};

/// Per-model request capabilities for Vertex AI Gemini `GenerateContent`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VertexModelCapabilities {
    /// Whether the model accepts nested `functionResponse.parts` for multimodal tool outputs.
    pub supports_function_response_parts: bool,
    /// Whether Vertex AI Flex pay-as-you-go (`x-vertex-ai-llm-shared-request-type: flex`) is
    /// documented as supported for this model on the `global` endpoint.
    pub supports_flex_tier: bool,
}

const GEMINI_3_PLUS_DEFAULT: VertexModelCapabilities = VertexModelCapabilities {
    supports_function_response_parts: true,
    supports_flex_tier: false,
};

const GEMINI_3_FLEX: VertexModelCapabilities = VertexModelCapabilities {
    supports_function_response_parts: true,
    supports_flex_tier: true,
};

const GEMINI_LEGACY: VertexModelCapabilities = VertexModelCapabilities {
    supports_function_response_parts: false,
    supports_flex_tier: false,
};

/// Ordered capability rules matched against normalized Vertex Gemini model identifiers.
///
/// Newer and unrecognized models (such as `gemini-helium` or `gemini-4*`) default to
/// `supports_function_response_parts = true` and `supports_flex_tier = false`, so only legacy
/// Gemini 1/2 patterns and Flex-supported Gemini 3 patterns need explicit entries.
pub const MODEL_RULES: &[ModelRule<VertexModelCapabilities>] = &[
    ModelRule {
        pattern: "gemini-3*",
        capabilities: GEMINI_3_FLEX,
    },
    ModelRule {
        pattern: "gemini-2*",
        capabilities: GEMINI_LEGACY,
    },
    ModelRule {
        pattern: "gemini-1*",
        capabilities: GEMINI_LEGACY,
    },
];

/// Resolve [`VertexModelCapabilities`] for `model` (stripping any optional `@version` suffix).
pub fn model_capabilities(model: &str) -> VertexModelCapabilities {
    let trimmed = model.trim();
    let bare = trimmed.split('@').next().unwrap_or(trimmed);
    find_model_rule(MODEL_RULES, bare)
        .copied()
        .unwrap_or(GEMINI_3_PLUS_DEFAULT)
}

/// Returns `true` when `model` supports nested `functionResponse.parts` for tool-result images.
pub fn model_supports_function_response_parts(model: &str) -> bool {
    model_capabilities(model).supports_function_response_parts
}

/// Returns `true` when `model` supports Vertex AI Flex pay-as-you-go on the `global` endpoint.
pub fn model_supports_flex_tier(model: &str) -> bool {
    model_capabilities(model).supports_flex_tier
}
