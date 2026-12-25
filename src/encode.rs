//! Google Vertex AI Gemini `GenerateContent` request encoder
//! (RFC-0001 v5 §4.4 Slot 1, R9–R11, B4).
//!
//! Guarantees:
//! - Encodes `systemInstruction`, `contents` (`user` / `model` roles), native multimodal
//!   `inlineData` image parts resolved via [`ImagePayloadResolver`],
//!   `tools: [{ functionDeclarations }]`, `generationConfig` (`temperature`, `topP`, `topK`,
//!   `maxOutputTokens`, `stopSequences`, and `thinkingConfig` with `thinkingBudget` /
//!   `thinkingLevel` + `includeThoughts`), `safetySettings`, `labels`, and `cachedContent`.
//! - Preserves verbatim `thoughtSignature` values from compatible `ReplayMode::SignedBlock`
//!   attachments on `thought`, `text`, and `functionCall` parts without moving, reformatting,
//!   or downgrading them; cleanly strips foreign or compatibility-mismatched attachments.
//! - Merges contiguous `MessageRole::Tool` results into a single `user` turn with
//!   `functionResponse` parts ordered strictly in canonical `functionCall` order (supporting
//!   both explicit `functionCall.id` and positional id-less Gemini correlation!).

mod request_parts;

use std::collections::{HashMap, HashSet};

use oms_contracts::{
    CanonicalMessage, ContentBlock, ContentDigest, ExecutionOwner, LogicalCallId, MessageRole,
    ModelRequestOptions, ProviderCallId, ProviderRequestPlan, ReplayCompatibilityKey, ReplayMode,
    ToolCallSpec, ToolDescriptor, ToolOutcome, ToolResultBlock, TurnId,
};
pub use oms_provider_support::{
    ALLOWED_IMAGE_MIME_TYPES, AllowedImageMime, EncodedImageBlock, ImageDetail, ImageEncodeError,
    ImagePayloadLookup, ImagePayloadResolver, InMemoryImagePayloadResolver, MAX_INLINE_IMAGE_BYTES,
};
use oms_provider_support::{
    plain_text, projection_digest, resolve_request_contributions, scrub_error_label,
    turn_local_position, wire_call_ids::native_call_id,
};
pub use oms_sdk::{ContributionResolver, InMemoryContributionResolver};
use serde_json::{Map, Value, json};

use self::request_parts::{
    build_generation_config, encode_image_ref_part, encode_tool_outcome_with_images,
};
use crate::{
    config::{PROVIDER_MODULE_ID, VertexGeminiConfig, resolve_vertex_endpoint},
    error::{MalformedCorrelationKind, VertexError},
    replay::{
        ReplayPayloadStore, VertexCallCorrelation, VertexCorrelationPayload,
        VertexSignedBlocksPayload, VertexSignedPartKind, VertexSignedPartRecord,
        VertexSignedSegment, load_verified_payload,
    },
    thinking::resolve_vertex_cache_retention,
};

/// Options controlling Vertex request encoding (contribution lookup, verbatim replay store,
/// multimodal image payload resolution, and [`ModelRequestOptions`]).
#[derive(Default)]
pub struct EncodeOptions<'a> {
    pub contribution_resolver: Option<&'a dyn ContributionResolver>,
    pub replay_store: Option<&'a dyn ReplayPayloadStore>,
    pub image_resolver: Option<&'a dyn ImagePayloadResolver>,
    pub request_options: Option<&'a ModelRequestOptions>,
}

impl<'a> EncodeOptions<'a> {
    pub const fn new() -> Self {
        Self {
            contribution_resolver: None,
            replay_store: None,
            image_resolver: None,
            request_options: None,
        }
    }

    pub const fn with_contribution_resolver(
        mut self,
        resolver: &'a dyn ContributionResolver,
    ) -> Self {
        self.contribution_resolver = Some(resolver);
        self
    }

    pub const fn with_replay_store(mut self, store: &'a dyn ReplayPayloadStore) -> Self {
        self.replay_store = Some(store);
        self
    }

    pub const fn with_image_resolver(mut self, resolver: &'a dyn ImagePayloadResolver) -> Self {
        self.image_resolver = Some(resolver);
        self
    }

    pub const fn with_request_options(mut self, request_options: &'a ModelRequestOptions) -> Self {
        self.request_options = Some(request_options);
        self
    }
}

/// Output of [`encode_vertex_request`] / [`encode_vertex_request_with_options`].
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedVertexRequest {
    /// Validated Vertex Gemini REST URL (`:streamGenerateContent?alt=sse` or `:generateContent`).
    pub endpoint_url: String,
    /// Serialized Vertex Gemini JSON request body.
    pub body: Value,
    /// Serialized UTF-8 JSON bytes ready for `HttpBrokerRequest.body`.
    pub body_bytes: Vec<u8>,
    /// Projection digest covering all messages in `plan.messages`.
    pub next_projection_digest: ContentDigest,
    /// Ordered canonical entry IDs covered by `plan.messages`.
    pub covered_entries: Vec<u64>,
    /// Compatibility key scoping this projection and replay attachments.
    pub compatibility_key: ReplayCompatibilityKey,
    /// Count of foreign or compatibility-mismatched `ReplayAttachment`s safely stripped.
    pub stripped_foreign_attachments: usize,
}

/// Resolve effective model identifier (`plan.model` falls back to `config.model`).
pub fn effective_model<'a>(
    config: &'a VertexGeminiConfig,
    plan: &'a ProviderRequestPlan,
) -> &'a str {
    let plan_model = plan.model.trim();
    if plan_model.is_empty() {
        config.model.trim()
    } else {
        plan_model
    }
}

/// Deterministically compute the projection digest for `covered_entries` under `config`.
pub fn compute_projection_digest(
    config: &VertexGeminiConfig,
    plan: &ProviderRequestPlan,
    covered_entries: &[u64],
) -> ContentDigest {
    projection_digest::compute_projection_digest(
        plan,
        covered_entries,
        &config.compatibility_key_for_model(effective_model(config, plan)),
        [
            ("project_id", json!(config.project_id)),
            ("location", json!(config.location.as_str())),
            ("publisher", json!(config.publisher)),
            ("model", json!(effective_model(config, plan))),
            (
                "system_instruction_override",
                json!(config.system_instruction_override),
            ),
        ],
    )
}

/// Map a canonical [`ToolDescriptor`] to a Vertex Gemini `functionDeclaration` JSON object.
pub fn encode_function_declaration(desc: &ToolDescriptor) -> Value {
    json!({
        "name": desc.tool_id,
        "description": desc.description,
        "parameters": desc.input_schema_json,
    })
}

/// Encode a canonical [`ToolOutcome`] into Vertex Gemini's `functionResponse.response` object
/// (`{"output": ...}` on success, `{"error": "<non-empty>"}` on failure/denial/cancel/unknown).
pub fn encode_tool_outcome(outcome: &ToolOutcome) -> Value {
    match outcome {
        ToolOutcome::Completed { output } => {
            let mut text_segments: Vec<String> = Vec::new();
            for block in &output.content_blocks {
                match block {
                    ContentBlock::Text { text } => text_segments.push(text.clone()),
                    ContentBlock::Redacted { reason, .. } => {
                        text_segments.push(format!("[redacted: {reason}]"));
                    }
                    ContentBlock::ArtifactRef {
                        blob_ref,
                        media_type,
                        label,
                    } => {
                        let display = label.as_deref().unwrap_or(blob_ref.as_str());
                        text_segments.push(format!("[artifact: {display} ({media_type})]"));
                    }
                    ContentBlock::ImageRef {
                        blob_ref,
                        media_type,
                    } => {
                        text_segments.push(format!("[image_ref: {media_type} {blob_ref}]"));
                    }
                    ContentBlock::Reasoning { .. }
                    | ContentBlock::ToolCall(_)
                    | ContentBlock::ToolResult(_) => {}
                }
            }
            let joined = text_segments.join("\n");
            let text_value = if !joined.trim().is_empty() {
                joined
            } else if !output.details_json.is_null() {
                serde_json::to_string(&output.details_json).unwrap_or_else(|_| "{}".to_owned())
            } else if output.is_error {
                "tool execution failed".to_owned()
            } else {
                String::new()
            };
            if output.is_error {
                let non_empty = if text_value.trim().is_empty() {
                    "tool execution failed".to_owned()
                } else {
                    text_value
                };
                json!({ "error": non_empty })
            } else {
                json!({ "output": text_value })
            }
        }
        ToolOutcome::Failed {
            error_code,
            message,
            retryable,
        } => {
            let non_empty = if message.trim().is_empty() {
                "tool execution failed"
            } else {
                message.as_str()
            };
            let code = if error_code.trim().is_empty() {
                "tool_failed"
            } else {
                error_code.as_str()
            };
            json!({
                "error": non_empty,
                "status": "failed",
                "error_code": code,
                "retryable": retryable,
            })
        }
        ToolOutcome::Denied {
            reason,
            hard_denial,
        } => {
            let non_empty = if reason.trim().is_empty() {
                "tool execution denied"
            } else {
                reason.as_str()
            };
            json!({
                "error": non_empty,
                "status": "denied",
                "hard_denial": hard_denial,
            })
        }
        ToolOutcome::Cancelled {
            reason,
            non_execution_proven,
        } => {
            let non_empty = if reason.trim().is_empty() {
                "tool execution cancelled"
            } else {
                reason.as_str()
            };
            json!({
                "error": non_empty,
                "status": "cancelled",
                "non_execution_proven": non_execution_proven,
            })
        }
        ToolOutcome::OutcomeUnknown {
            reason,
            last_observed_state,
        } => {
            let non_empty = if reason.trim().is_empty() {
                "tool execution outcome unknown"
            } else {
                reason.as_str()
            };
            json!({
                "error": non_empty,
                "status": "outcome_unknown",
                "last_observed_state": last_observed_state,
            })
        }
    }
}

/// Convenience wrapper around [`encode_vertex_request_with_options`].
pub fn encode_vertex_request(
    config: &VertexGeminiConfig,
    plan: &ProviderRequestPlan,
) -> Result<EncodedVertexRequest, VertexError> {
    encode_vertex_request_with_options(config, plan, &EncodeOptions::new())
}

struct ResolvedReplay {
    signed_parts_by_msg_idx: HashMap<usize, Vec<VertexSignedPartRecord>>,
    correlations_by_logical: HashMap<LogicalCallId, VertexCallCorrelation>,
    stripped_foreign_attachments: usize,
}

/// Encode a frozen [`ProviderRequestPlan`] into a Google Vertex AI Gemini request.
pub fn encode_vertex_request_with_options(
    config: &VertexGeminiConfig,
    plan: &ProviderRequestPlan,
    options: &EncodeOptions<'_>,
) -> Result<EncodedVertexRequest, VertexError> {
    config.validate()?;
    if let Some(request_options) = options.request_options {
        request_options.validate()?;
    }

    let model = effective_model(config, plan);
    let endpoint_url = resolve_vertex_endpoint(config, Some(model))?.to_string();
    let compat_key = config.compatibility_key_for_model(model);
    let covered_entries: Vec<u64> = plan.messages.iter().map(|msg| msg.entry_id).collect();
    let next_projection_digest = compute_projection_digest(config, plan, &covered_entries);

    let resolved_replay = resolve_replay_attachments(plan, &compat_key, options.replay_store)?;

    let mut call_meta_by_logical: HashMap<LogicalCallId, (String, Option<ProviderCallId>)> =
        HashMap::new();
    for msg in &plan.messages {
        for block in &msg.content {
            if let ContentBlock::ToolCall(spec) = block {
                if spec.execution_owner == ExecutionOwner::Host {
                    call_meta_by_logical.insert(
                        spec.logical_call_id,
                        (
                            spec.tool_name.clone(),
                            native_call_id(spec.provider_call_id.as_ref()).cloned(),
                        ),
                    );
                }
            }
        }
    }

    let mut embedded_injection_ids: HashSet<&str> = HashSet::new();
    for msg in &plan.messages {
        for receipt in &msg.injection_receipts {
            embedded_injection_ids.insert(receipt.injection_id.as_str());
        }
    }
    let contributions = resolve_request_contributions(
        plan,
        &embedded_injection_ids,
        options.contribution_resolver,
        None,
    )?;

    let mut system_parts: Vec<Value> = Vec::new();
    if let Some(sys) = config
        .system_instruction_override
        .as_deref()
        .map(str::trim)
        .filter(|text| !text.is_empty())
    {
        system_parts.push(json!({ "text": sys }));
    }

    let mut msg_start_idx = 0usize;
    while let Some(system_msg) = plan
        .messages
        .get(msg_start_idx)
        .filter(|next| next.role == MessageRole::System)
    {
        let sys_text = plain_text(system_msg);
        if !sys_text.trim().is_empty() {
            system_parts.push(json!({ "text": sys_text }));
        }
        msg_start_idx += 1;
    }

    for contrib in contributions.system {
        if !contrib.trim().is_empty() {
            system_parts.push(json!({ "text": contrib }));
        }
    }

    let mut contents: Vec<Value> = Vec::new();

    contents.extend(contributions.prefix.iter().map(|text| user_text(text)));

    let mut expected_call_order: Vec<(LogicalCallId, Option<ProviderCallId>, String)> = Vec::new();
    let mut idx = msg_start_idx;

    // Recall for the current run follows the older history, so that the history stays the same.
    let turn_local_idx = turn_local_position(&plan.messages);

    while let Some(msg) = plan.messages.get(idx) {
        if idx == turn_local_idx {
            contents.extend(contributions.turn_local.iter().map(|text| user_text(text)));
        }
        match msg.role {
            MessageRole::System | MessageRole::Developer | MessageRole::User => {
                let mut parts: Vec<Value> = Vec::new();
                let mut inline_results: Vec<&ToolResultBlock> = Vec::new();

                for block in &msg.content {
                    match block {
                        ContentBlock::Text { text } => {
                            if !text.is_empty() {
                                parts.push(json!({ "text": text }));
                            }
                        }
                        ContentBlock::ImageRef {
                            blob_ref,
                            media_type,
                        } => {
                            parts.push(encode_image_ref_part(
                                blob_ref,
                                media_type,
                                options.image_resolver,
                            )?);
                        }
                        ContentBlock::ArtifactRef {
                            blob_ref,
                            media_type,
                            label,
                        } => {
                            let display = label.as_deref().unwrap_or(blob_ref.as_str());
                            parts.push(json!({
                                "text": format!("[artifact: {display} ({media_type})]"),
                            }));
                        }
                        ContentBlock::Redacted { reason, .. } => {
                            parts.push(json!({
                                "text": format!("[redacted: {reason}]"),
                            }));
                        }
                        ContentBlock::ToolResult(res) => {
                            inline_results.push(res);
                        }
                        ContentBlock::Reasoning { .. } | ContentBlock::ToolCall(_) => {}
                    }
                }

                if !inline_results.is_empty() {
                    let mut resp_parts = encode_ordered_function_responses(
                        &inline_results,
                        &call_meta_by_logical,
                        &resolved_replay.correlations_by_logical,
                        &expected_call_order,
                        options.image_resolver,
                    )?;
                    resp_parts.extend(parts);
                    contents.push(json!({
                        "role": "user",
                        "parts": resp_parts,
                    }));
                    expected_call_order.clear();
                } else if !parts.is_empty() {
                    contents.push(json!({
                        "role": "user",
                        "parts": parts,
                    }));
                }

                idx += 1;
            }

            MessageRole::Assistant => {
                expected_call_order = extract_host_call_order(msg);
                let signed_records = resolved_replay
                    .signed_parts_by_msg_idx
                    .get(&idx)
                    .map_or(&[][..], Vec::as_slice);

                let parts = encode_model_parts(msg, signed_records)?;
                if !parts.is_empty() {
                    contents.push(json!({
                        "role": "model",
                        "parts": parts,
                    }));
                }

                idx += 1;
            }

            MessageRole::Tool => {
                let mut grouped_results: Vec<&ToolResultBlock> = Vec::new();
                while let Some(tool_msg) = plan
                    .messages
                    .get(idx)
                    .filter(|next| next.role == MessageRole::Tool)
                {
                    for block in &tool_msg.content {
                        if let ContentBlock::ToolResult(res) = block {
                            grouped_results.push(res);
                        }
                    }
                    idx += 1;
                }

                let resp_parts = encode_ordered_function_responses(
                    &grouped_results,
                    &call_meta_by_logical,
                    &resolved_replay.correlations_by_logical,
                    &expected_call_order,
                    options.image_resolver,
                )?;
                if !resp_parts.is_empty() {
                    contents.push(json!({
                        "role": "user",
                        "parts": resp_parts,
                    }));
                }
                expected_call_order.clear();
            }
        }
    }

    if turn_local_idx >= plan.messages.len() {
        contents.extend(contributions.turn_local.iter().map(|text| user_text(text)));
    }

    let mut body = Map::new();
    body.insert("contents".to_owned(), Value::Array(contents));

    if !system_parts.is_empty() {
        body.insert(
            "systemInstruction".to_owned(),
            json!({ "parts": system_parts }),
        );
    }

    if !plan.tools.is_empty() {
        let decls: Vec<Value> = plan.tools.iter().map(encode_function_declaration).collect();
        body.insert(
            "tools".to_owned(),
            json!([{ "functionDeclarations": decls }]),
        );
    }

    if let Some(gen_cfg) = build_generation_config(config, model, options.request_options) {
        body.insert("generationConfig".to_owned(), gen_cfg);
    }

    if !config.safety_settings.is_empty() {
        let safety_arr: Vec<Value> = config
            .safety_settings
            .iter()
            .map(|setting| {
                let mut obj = Map::new();
                obj.insert(
                    "category".to_owned(),
                    Value::String(setting.category.clone()),
                );
                obj.insert(
                    "threshold".to_owned(),
                    Value::String(setting.threshold.clone()),
                );
                if let Some(ref method) = setting.method {
                    obj.insert("method".to_owned(), Value::String(method.clone()));
                }
                Value::Object(obj)
            })
            .collect();
        body.insert("safetySettings".to_owned(), Value::Array(safety_arr));
    }

    if !config.labels.is_empty() {
        let mut labels_obj = Map::new();
        for (key, value) in &config.labels {
            labels_obj.insert(key.clone(), Value::String(value.clone()));
        }
        body.insert("labels".to_owned(), Value::Object(labels_obj));
    }

    let cache_plan = resolve_vertex_cache_retention(config, options.request_options);
    if let Some(cached) = cache_plan.cached_content_resource() {
        body.insert("cachedContent".to_owned(), Value::String(cached.to_owned()));
    }

    let body_val = Value::Object(body);
    let body_bytes =
        serde_json::to_vec(&body_val).map_err(|error| VertexError::Json(error.to_string()))?;

    Ok(EncodedVertexRequest {
        endpoint_url,
        body: body_val,
        body_bytes,
        next_projection_digest,
        covered_entries,
        compatibility_key: compat_key,
        stripped_foreign_attachments: resolved_replay.stripped_foreign_attachments,
    })
}

fn user_text(text: &str) -> Value {
    json!({ "role": "user", "parts": [{ "text": text }] })
}

/// Parts of a model turn in the order in which the model wrote them.
///
/// The position in a signed record counts the logical items that are sent back: all signed items,
/// and text and calls without a signature. Segmented records expand back into their verbatim wire
/// pieces while advancing the logical index by one.
fn encode_model_parts(
    msg: &CanonicalMessage,
    signed_records: &[VertexSignedPartRecord],
) -> Result<Vec<Value>, VertexError> {
    let mut signed: Vec<&VertexSignedPartRecord> = signed_records.iter().collect();
    signed.sort_by_key(|record| record.part_index);
    let mut signed = signed.into_iter().peekable();

    let mut parts: Vec<Value> = Vec::new();
    let mut logical_index = 0usize;
    for block in &msg.content {
        let mut part = match block {
            ContentBlock::Text { text } if !text.is_empty() => json!({ "text": text }),
            ContentBlock::ToolCall(spec) if spec.execution_owner == ExecutionOwner::Host => {
                encode_function_call_part(spec)?
            }
            ContentBlock::ArtifactRef {
                blob_ref,
                media_type,
                label,
            } => {
                let display = label.as_deref().unwrap_or(blob_ref.as_str());
                json!({ "text": format!("[artifact: {display} ({media_type})]") })
            }
            ContentBlock::Redacted { reason, .. } => {
                json!({ "text": format!("[redacted: {reason}]") })
            }
            // Signed thoughts come from the verified attachment. Foreign or unsigned reasoning
            // is never sent as a thought or as plain text.
            ContentBlock::Reasoning { .. }
            | ContentBlock::Text { .. }
            | ContentBlock::ToolCall(_)
            | ContentBlock::ImageRef { .. }
            | ContentBlock::ToolResult(_) => continue,
        };

        while let Some(record) =
            signed.next_if(|record| record.part_index <= logical_index && is_whole_part(record))
        {
            push_signed_parts(&mut parts, record);
            logical_index += 1;
        }
        let mut expanded = false;
        if let Some(record) = signed.next_if(|record| record.part_index == logical_index) {
            if signs_block(record, block) {
                if !record.segments.is_empty() {
                    push_signed_parts(&mut parts, record);
                    expanded = true;
                } else if let Some(fields) = part.as_object_mut() {
                    fields.insert(
                        "thoughtSignature".to_owned(),
                        Value::String(record.thought_signature.clone()),
                    );
                }
            }
        }
        if !expanded {
            parts.push(part);
        }
        logical_index += 1;
    }
    for record in signed.filter(|record| is_whole_part(record)) {
        push_signed_parts(&mut parts, record);
    }
    Ok(parts)
}

/// Whether the record holds all of its part, so that the history has no block for it.
fn is_whole_part(record: &VertexSignedPartRecord) -> bool {
    match record.kind {
        VertexSignedPartKind::Thought => true,
        VertexSignedPartKind::Text => {
            if record.segments.is_empty() {
                record.text.as_deref().is_none_or(str::is_empty)
            } else {
                record
                    .segments
                    .iter()
                    .all(|segment| segment.text.is_empty())
            }
        }
        VertexSignedPartKind::FunctionCall => false,
    }
}

fn push_signed_parts(parts: &mut Vec<Value>, record: &VertexSignedPartRecord) {
    if record.segments.is_empty() {
        let text = record.text.as_deref().unwrap_or_default();
        parts.push(wire_part(
            record.kind,
            text,
            Some(&record.thought_signature),
        ));
    } else {
        for segment in &record.segments {
            parts.push(wire_part(
                record.kind,
                &segment.text,
                segment.thought_signature.as_deref(),
            ));
        }
    }
}

fn wire_part(kind: VertexSignedPartKind, text: &str, signature: Option<&str>) -> Value {
    let mut part = Map::new();
    if kind == VertexSignedPartKind::Thought {
        part.insert("thought".to_owned(), Value::Bool(true));
    }
    part.insert("text".to_owned(), Value::String(text.to_owned()));
    if let Some(sig) = signature {
        part.insert("thoughtSignature".to_owned(), Value::String(sig.to_owned()));
    }
    Value::Object(part)
}

fn segments_match_text(segments: &[VertexSignedSegment], expected: &str) -> bool {
    let mut rest = expected;
    for segment in segments {
        let Some(next) = rest.strip_prefix(segment.text.as_str()) else {
            return false;
        };
        rest = next;
    }
    rest.is_empty()
}

/// Whether the signature record was made for `block`.
fn signs_block(record: &VertexSignedPartRecord, block: &ContentBlock) -> bool {
    match block {
        ContentBlock::Text { text } => {
            record.kind == VertexSignedPartKind::Text
                && if record.segments.is_empty() {
                    record.text.as_deref() == Some(text)
                } else {
                    record.text.as_deref().is_none_or(|full| full == text)
                        && segments_match_text(&record.segments, text)
                }
        }
        ContentBlock::ToolCall(_) => record.kind == VertexSignedPartKind::FunctionCall,
        _ => false,
    }
}

fn encode_function_call_part(spec: &ToolCallSpec) -> Result<Value, VertexError> {
    if spec.tool_name.trim().is_empty() {
        return Err(VertexError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::MissingOrEmptyFunctionName,
            logical_call_ids: vec![spec.logical_call_id],
            native_call_id: spec
                .provider_call_id
                .as_ref()
                .map(|id| scrub_error_label(id.as_str())),
            detail: format!(
                "cannot replay host functionCall ({}) with empty tool_name",
                spec.logical_call_id
            ),
        });
    }

    let mut fc = Map::new();
    fc.insert("name".to_owned(), Value::String(spec.tool_name.clone()));
    fc.insert("args".to_owned(), spec.arguments_json.clone());
    if let Some(native_id) = native_call_id(spec.provider_call_id.as_ref()) {
        let trimmed = native_id.as_str().trim();
        if !trimmed.is_empty() {
            fc.insert("id".to_owned(), Value::String(trimmed.to_owned()));
        }
    }

    Ok(json!({ "functionCall": fc }))
}

fn resolve_replay_attachments(
    plan: &ProviderRequestPlan,
    compat_key: &ReplayCompatibilityKey,
    replay_store: Option<&dyn ReplayPayloadStore>,
) -> Result<ResolvedReplay, VertexError> {
    let mut signed_parts_by_msg_idx: HashMap<usize, Vec<VertexSignedPartRecord>> = HashMap::new();
    let mut correlations_by_logical: HashMap<LogicalCallId, VertexCallCorrelation> = HashMap::new();
    let mut stripped_foreign_attachments = 0usize;

    for att in &plan.replay_attachments {
        if att.owner.as_str() != PROVIDER_MODULE_ID || &att.compatibility_key != compat_key {
            stripped_foreign_attachments += 1;
            continue;
        }
        let Some(store) = replay_store else {
            continue;
        };

        match att.replay_mode {
            ReplayMode::SignedBlock => {
                let Some(raw_bytes) = load_verified_payload(store, &att.payload_ref)? else {
                    continue;
                };
                let payload: VertexSignedBlocksPayload = serde_json::from_slice(&raw_bytes)
                    .map_err(|error| {
                        VertexError::ReplayIntegrityError(format!(
                            "failed to decode SignedBlock payload {}: {error}",
                            att.payload_ref
                        ))
                    })?;
                if payload.parts.is_empty() {
                    continue;
                }
                if let Some(target_idx) =
                    find_reply_index(&plan.messages, &att.covered_entries, payload.turn_id)
                {
                    signed_parts_by_msg_idx
                        .entry(target_idx)
                        .or_default()
                        .extend(payload.parts);
                }
            }

            ReplayMode::CorrelationMetadata => {
                let Some(raw_bytes) = load_verified_payload(store, &att.payload_ref)? else {
                    continue;
                };
                let payload: VertexCorrelationPayload = serde_json::from_slice(&raw_bytes)
                    .map_err(|error| {
                        VertexError::ReplayIntegrityError(format!(
                            "failed to decode CorrelationMetadata payload {}: {error}",
                            att.payload_ref
                        ))
                    })?;
                for corr in payload.correlations {
                    correlations_by_logical.insert(corr.logical_call_id, corr);
                }
            }

            ReplayMode::AppendDelta | ReplayMode::ReplacePrefix | ReplayMode::NativeCompaction => {}
        }
    }

    Ok(ResolvedReplay {
        signed_parts_by_msg_idx,
        correlations_by_logical,
        stripped_foreign_attachments,
    })
}

/// Index of the reply that a payload came with.
///
/// `covered_entries` are the entries of the request, so the reply is never one of them. It has
/// the turn ID of the request, or else directly follows the last covered entry.
fn find_reply_index(
    messages: &[CanonicalMessage],
    covered_entries: &[u64],
    turn_id: TurnId,
) -> Option<usize> {
    let same_turn = messages
        .iter()
        .rposition(|msg| msg.role == MessageRole::Assistant && msg.turn_id == turn_id);
    if same_turn.is_some() {
        return same_turn;
    }

    let last_covered = *covered_entries.last()?;
    let next_index = messages
        .iter()
        .position(|msg| msg.entry_id == last_covered)?
        .checked_add(1)?;
    // After a compaction the next message can be a later reply, which has another parent.
    let is_reply = messages.get(next_index).is_some_and(|msg| {
        msg.role == MessageRole::Assistant
            && msg
                .parent_entry_id
                .is_none_or(|parent| parent == last_covered)
    });
    is_reply.then_some(next_index)
}

fn extract_host_call_order(
    msg: &CanonicalMessage,
) -> Vec<(LogicalCallId, Option<ProviderCallId>, String)> {
    msg.content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::ToolCall(spec) if spec.execution_owner == ExecutionOwner::Host => Some((
                spec.logical_call_id,
                spec.provider_call_id.clone(),
                spec.tool_name.clone(),
            )),
            _ => None,
        })
        .collect()
}

fn encode_ordered_function_responses(
    results: &[&ToolResultBlock],
    call_meta_by_logical: &HashMap<LogicalCallId, (String, Option<ProviderCallId>)>,
    correlations_by_logical: &HashMap<LogicalCallId, VertexCallCorrelation>,
    expected_call_order: &[(LogicalCallId, Option<ProviderCallId>, String)],
    image_resolver: Option<&dyn ImagePayloadResolver>,
) -> Result<Vec<Value>, VertexError> {
    let mut resolved: Vec<(usize, usize, &ToolResultBlock, String, Option<String>)> =
        Vec::with_capacity(results.len());

    for (orig_idx, result) in results.iter().enumerate() {
        let corr_meta = correlations_by_logical.get(&result.logical_call_id);
        let call_meta = call_meta_by_logical.get(&result.logical_call_id);

        let tool_name = if !result.tool_name.trim().is_empty() {
            result.tool_name.clone()
        } else if let Some((name, _)) = call_meta {
            name.clone()
        } else if let Some(corr) = corr_meta {
            corr.tool_name.clone()
        } else {
            return Err(VertexError::MalformedNativeCorrelation {
                kind: MalformedCorrelationKind::MissingOrEmptyFunctionName,
                logical_call_ids: vec![result.logical_call_id],
                native_call_id: result
                    .provider_call_id
                    .as_ref()
                    .map(|id| scrub_error_label(id.as_str())),
                detail: format!(
                    "cannot encode Vertex functionResponse ({}) without tool_name",
                    result.logical_call_id
                ),
            });
        };

        let native_id = native_call_id(result.provider_call_id.as_ref())
            .or_else(|| match call_meta {
                Some((_, id)) => id.as_ref(),
                None => corr_meta.and_then(|corr| corr.provider_call_id.as_ref()),
            })
            .map(|id| id.as_str().trim().to_owned())
            .filter(|id| !id.is_empty());

        let canonical_pos = expected_call_order
            .iter()
            .position(|(exp_logical, exp_native, _)| {
                *exp_logical == result.logical_call_id
                    || (native_id.is_some()
                        && exp_native.as_ref().map(ProviderCallId::as_str) == native_id.as_deref())
            })
            .or_else(|| corr_meta.map(|corr| corr.call_ordinal))
            .unwrap_or(usize::MAX);

        resolved.push((canonical_pos, orig_idx, result, tool_name, native_id));
    }

    resolved.sort_by_key(|(canonical_pos, orig_idx, _, _, _)| (*canonical_pos, *orig_idx));

    let mut emitted_logical: HashSet<LogicalCallId> = HashSet::new();
    let mut parts: Vec<Value> = Vec::with_capacity(resolved.len());
    let mut trailing_image_parts: Vec<Value> = Vec::new();

    for (_pos, _orig_idx, result, tool_name, native_id) in resolved {
        if !emitted_logical.insert(result.logical_call_id) {
            continue;
        }
        let (response_obj, inline_images) =
            encode_tool_outcome_with_images(&result.outcome, image_resolver)?;
        let mut fr = Map::new();
        fr.insert("name".to_owned(), Value::String(tool_name));
        fr.insert("response".to_owned(), response_obj);
        if let Some(id) = native_id {
            fr.insert("id".to_owned(), Value::String(id));
        }
        parts.push(json!({ "functionResponse": Value::Object(fr) }));
        trailing_image_parts.extend(inline_images);
    }

    parts.extend(trailing_image_parts);
    Ok(parts)
}
