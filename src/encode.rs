//! Google Vertex AI Gemini `GenerateContent` request encoder
//! (RFC-0001 v5 §4.4 Slot 1, R9–R11, B4).
//!
//! Guarantees:
//! - Encodes `systemInstruction`, `contents` (`user` / `model` roles),
//!   `tools: [{ functionDeclarations }]`, `generationConfig` (`maxOutputTokens`,
//!   `thinkingConfig` with `thinkingBudget` / `thinkingLevel` + `includeThoughts`),
//!   `safetySettings`, `labels`, and `cachedContent`.
//! - Preserves verbatim `thoughtSignature` values from compatible `ReplayMode::SignedBlock`
//!   attachments on `thought`, `text`, and `functionCall` parts without moving, reformatting,
//!   or downgrading them; cleanly strips foreign or compatibility-mismatched attachments.
//! - Merges contiguous `MessageRole::Tool` results into a single `user` turn with
//!   `functionResponse` parts ordered strictly in canonical `functionCall` order (supporting
//!   both explicit `functionCall.id` and positional id-less Gemini correlation!).

use std::collections::{BTreeMap, HashMap, HashSet};

use oms_contracts::{
    BlobRef, CanonicalMessage, ContentBlock, ContentDigest, ExecutionOwner, InjectionReceipt,
    LogicalCallId, MessageRole, PromptRegion, ProviderCallId, ProviderRequestPlan,
    ReplayCompatibilityKey, ReplayMode, ToolCallSpec, ToolDescriptor, ToolOutcome, ToolResultBlock,
    TurnId,
};
use serde_json::{Map, Value, json};

use crate::{
    config::{PROVIDER_MODULE_ID, VertexGeminiConfig, resolve_vertex_endpoint},
    error::{MalformedCorrelationKind, VertexError},
    replay::{
        ReplayPayloadStore, VertexCallCorrelation, VertexCorrelationPayload,
        VertexSignedBlocksPayload, VertexSignedPartKind, VertexSignedPartRecord,
        load_verified_payload,
    },
};

/// Optional resolver for frozen [`InjectionReceipt`] payload bytes not already inlined
/// inside [`ProviderRequestPlan::messages`].
pub trait ContributionResolver: Send + Sync {
    fn resolve_contribution(&self, receipt: &InjectionReceipt) -> Option<String>;
}

/// Simple in-memory [`ContributionResolver`] keyed by [`BlobRef`].
#[derive(Debug, Default, Clone)]
pub struct InMemoryContributionResolver {
    blobs: BTreeMap<BlobRef, String>,
}

impl InMemoryContributionResolver {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, blob_ref: BlobRef, rendered_text: impl Into<String>) {
        self.blobs.insert(blob_ref, rendered_text.into());
    }
}

impl ContributionResolver for InMemoryContributionResolver {
    fn resolve_contribution(&self, receipt: &InjectionReceipt) -> Option<String> {
        self.blobs.get(&receipt.rendered_content_ref).cloned()
    }
}

/// Options controlling Vertex request encoding (contribution lookup & verbatim replay store).
#[derive(Default)]
pub struct EncodeOptions<'a> {
    pub contribution_resolver: Option<&'a dyn ContributionResolver>,
    pub replay_store: Option<&'a dyn ReplayPayloadStore>,
}

impl<'a> EncodeOptions<'a> {
    pub const fn new() -> Self {
        Self {
            contribution_resolver: None,
            replay_store: None,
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
    let compat_key = config.compatibility_key();
    let model = effective_model(config, plan);

    let msg_by_id: HashMap<u64, &CanonicalMessage> = plan
        .messages
        .iter()
        .map(|msg| (msg.entry_id, msg))
        .collect();

    let covered_msgs: Vec<Value> = covered_entries
        .iter()
        .filter_map(|id| msg_by_id.get(id))
        .map(|msg| {
            let receipt_fingerprints: Vec<Value> = msg
                .injection_receipts
                .iter()
                .map(receipt_immutable_fingerprint)
                .collect();
            json!({
                "entry_id": msg.entry_id,
                "parent_entry_id": msg.parent_entry_id,
                "role": msg.role,
                "content": msg.content,
                "receipts": receipt_fingerprints,
            })
        })
        .collect();

    let tools_fingerprint: Vec<Value> = plan
        .tools
        .iter()
        .map(|tool| {
            json!({
                "tool_id": tool.tool_id,
                "description": tool.description,
                "input_schema_json": tool.input_schema_json,
            })
        })
        .collect();

    let mut prefix_receipts: Vec<&InjectionReceipt> = plan
        .rendered_contributions
        .iter()
        .filter(|receipt| {
            matches!(
                receipt.placement,
                PromptRegion::SystemInstructions
                    | PromptRegion::ToolDefs
                    | PromptRegion::SessionStartMemory
                    | PromptRegion::CompactionEpoch
            )
        })
        .collect();
    prefix_receipts.sort_by(|left, right| {
        (
            left.placement,
            left.ordering_key.as_str(),
            left.injection_id.as_str(),
        )
            .cmp(&(
                right.placement,
                right.ordering_key.as_str(),
                right.injection_id.as_str(),
            ))
    });
    let receipts_fingerprint: Vec<Value> = prefix_receipts
        .into_iter()
        .map(receipt_immutable_fingerprint)
        .collect();

    let canonical_payload = json!({
        "compatibility_key": compat_key,
        "project_id": config.project_id,
        "location": config.location.as_str(),
        "publisher": config.publisher,
        "model": model,
        "system_instruction_override": config.system_instruction_override,
        "tools": tools_fingerprint,
        "prefix_contributions": receipts_fingerprint,
        "messages": covered_msgs,
    });

    let bytes = serde_json::to_vec(&canonical_payload).unwrap_or_default();
    ContentDigest::sha256_of(&bytes)
}

fn receipt_immutable_fingerprint(receipt: &InjectionReceipt) -> Value {
    json!({
        "injection_id": receipt.injection_id,
        "module_digest": receipt.module_digest,
        "config_digest": receipt.config_digest,
        "renderer_version": receipt.renderer_version,
        "placement": receipt.placement,
        "ordering_key": receipt.ordering_key,
        "rendered_content_digest": receipt.rendered_content_digest,
        "visibility_scope": receipt.visibility_scope,
    })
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

    let model = effective_model(config, plan);
    let endpoint_url = resolve_vertex_endpoint(config, Some(model))?.to_string();
    let compat_key = config.compatibility_key();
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
                        (spec.tool_name.clone(), spec.provider_call_id.clone()),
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
    let (system_contributions, developer_contributions) =
        collect_extra_contributions(plan, &embedded_injection_ids, options.contribution_resolver);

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
        let sys_text = extract_plain_text(system_msg);
        if !sys_text.trim().is_empty() {
            system_parts.push(json!({ "text": sys_text }));
        }
        msg_start_idx += 1;
    }

    for contrib in system_contributions {
        if !contrib.trim().is_empty() {
            system_parts.push(json!({ "text": contrib }));
        }
    }

    let mut contents: Vec<Value> = Vec::new();

    for contrib in developer_contributions {
        if !contrib.trim().is_empty() {
            contents.push(json!({
                "role": "user",
                "parts": [{ "text": contrib }],
            }));
        }
    }

    let mut expected_call_order: Vec<(LogicalCallId, Option<ProviderCallId>, String)> = Vec::new();
    let mut idx = msg_start_idx;

    while let Some(msg) = plan.messages.get(idx) {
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
                            parts.push(json!({
                                "text": format!("[image_ref: {media_type} {blob_ref}]"),
                            }));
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

    if let Some(gen_cfg) = build_generation_config(config) {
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

    if let Some(ref cached) = config.cached_content {
        if !cached.trim().is_empty() {
            body.insert("cachedContent".to_owned(), Value::String(cached.clone()));
        }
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

#[expect(
    clippy::match_same_arms,
    reason = "the reasoning arm records that unsigned thoughts are never sent as plain text"
)]
fn encode_model_parts(
    msg: &CanonicalMessage,
    signed_records: &[VertexSignedPartRecord],
) -> Result<Vec<Value>, VertexError> {
    let mut parts: Vec<Value> = Vec::new();

    let mut thought_records: Vec<&VertexSignedPartRecord> = signed_records
        .iter()
        .filter(|record| record.kind == VertexSignedPartKind::Thought)
        .collect();
    thought_records.sort_by_key(|record| record.part_index);

    let mut text_sigs: Vec<&VertexSignedPartRecord> = signed_records
        .iter()
        .filter(|record| record.kind == VertexSignedPartKind::Text)
        .collect();
    text_sigs.sort_by_key(|record| record.part_index);
    let mut text_sig_cursor = 0usize;

    let fc_records: Vec<&VertexSignedPartRecord> = signed_records
        .iter()
        .filter(|record| record.kind == VertexSignedPartKind::FunctionCall)
        .collect();
    let mut used_fc_records: HashSet<usize> = HashSet::new();

    for rec in &thought_records {
        let mut obj = Map::new();
        obj.insert("thought".to_owned(), Value::Bool(true));
        obj.insert(
            "text".to_owned(),
            Value::String(rec.text.clone().unwrap_or_default()),
        );
        obj.insert(
            "thoughtSignature".to_owned(),
            Value::String(rec.thought_signature.clone()),
        );
        parts.push(Value::Object(obj));
    }

    for block in &msg.content {
        match block {
            ContentBlock::Text { text } if !text.is_empty() => {
                let mut obj = Map::new();
                obj.insert("text".to_owned(), Value::String(text.clone()));
                if let Some(rec) = text_sigs.get(text_sig_cursor) {
                    if rec.text.as_deref().is_none_or(|text| !text.is_empty()) {
                        obj.insert(
                            "thoughtSignature".to_owned(),
                            Value::String(rec.thought_signature.clone()),
                        );
                        text_sig_cursor += 1;
                    }
                }
                parts.push(Value::Object(obj));
            }
            ContentBlock::Reasoning { .. } => {
                // Compatible signed thought parts are emitted verbatim from the verified
                // SignedBlock ReplayAttachment above. Foreign or unsigned reasoning is never
                // forged into a Vertex thoughtSignature or downgraded to plaintext!
            }
            ContentBlock::ToolCall(spec) => {
                if spec.execution_owner == ExecutionOwner::Host {
                    let fc_part =
                        encode_function_call_part(spec, &fc_records, &mut used_fc_records)?;
                    parts.push(fc_part);
                }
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
            ContentBlock::Text { .. }
            | ContentBlock::ImageRef { .. }
            | ContentBlock::ToolResult(_) => {}
        }
    }

    while let Some(rec) = text_sigs.get(text_sig_cursor) {
        text_sig_cursor += 1;
        parts.push(json!({
            "text": rec.text.as_deref().unwrap_or(""),
            "thoughtSignature": rec.thought_signature,
        }));
    }

    Ok(parts)
}

fn encode_function_call_part(
    spec: &ToolCallSpec,
    fc_records: &[&VertexSignedPartRecord],
    used_fc_records: &mut HashSet<usize>,
) -> Result<Value, VertexError> {
    if spec.tool_name.trim().is_empty() {
        return Err(VertexError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::MissingOrEmptyFunctionName,
            logical_call_ids: vec![spec.logical_call_id],
            native_call_id: spec
                .provider_call_id
                .as_ref()
                .map(|id| id.as_str().to_owned()),
            detail: format!(
                "cannot replay host functionCall ({}) with empty tool_name",
                spec.logical_call_id
            ),
        });
    }

    let mut fc = Map::new();
    fc.insert("name".to_owned(), Value::String(spec.tool_name.clone()));
    fc.insert("args".to_owned(), spec.arguments_json.clone());
    if let Some(ref native_id) = spec.provider_call_id {
        let trimmed = native_id.as_str().trim();
        if !trimmed.is_empty() {
            fc.insert("id".to_owned(), Value::String(trimmed.to_owned()));
        }
    }

    let mut part = Map::new();
    part.insert("functionCall".to_owned(), Value::Object(fc));

    if let Some(sig) = find_matching_fc_signature(spec, fc_records, used_fc_records) {
        part.insert("thoughtSignature".to_owned(), Value::String(sig));
    }

    Ok(Value::Object(part))
}

fn find_matching_fc_signature(
    spec: &ToolCallSpec,
    fc_records: &[&VertexSignedPartRecord],
    used: &mut HashSet<usize>,
) -> Option<String> {
    for (i, rec) in fc_records.iter().enumerate() {
        if !used.contains(&i) && rec.logical_call_id == Some(spec.logical_call_id) {
            used.insert(i);
            return Some(rec.thought_signature.clone());
        }
    }
    if let Some(ref native_id) = spec.provider_call_id {
        for (i, rec) in fc_records.iter().enumerate() {
            if !used.contains(&i) && rec.provider_call_id.as_deref() == Some(native_id.as_str()) {
                used.insert(i);
                return Some(rec.thought_signature.clone());
            }
        }
    }
    for (i, rec) in fc_records.iter().enumerate() {
        if !used.contains(&i) && rec.tool_name.as_deref() == Some(spec.tool_name.as_str()) {
            used.insert(i);
            return Some(rec.thought_signature.clone());
        }
    }
    None
}

fn build_generation_config(config: &VertexGeminiConfig) -> Option<Value> {
    let mut cfg = Map::new();
    if let Some(max_tokens) = config.max_output_tokens {
        cfg.insert("maxOutputTokens".to_owned(), json!(max_tokens));
    }
    if let Some(ref thinking) = config.thinking {
        let mut tc = Map::new();
        tc.insert(
            "includeThoughts".to_owned(),
            Value::Bool(thinking.include_thoughts),
        );
        if let Some(budget) = thinking.thinking_budget {
            tc.insert("thinkingBudget".to_owned(), json!(budget));
        }
        if let Some(level) = thinking.thinking_level {
            tc.insert(
                "thinkingLevel".to_owned(),
                Value::String(level.as_wire_str().to_owned()),
            );
        }
        cfg.insert("thinkingConfig".to_owned(), Value::Object(tc));
    }
    if cfg.is_empty() {
        None
    } else {
        Some(Value::Object(cfg))
    }
}

fn resolve_replay_attachments(
    plan: &ProviderRequestPlan,
    compat_key: &ReplayCompatibilityKey,
    replay_store: Option<&dyn ReplayPayloadStore>,
) -> Result<ResolvedReplay, VertexError> {
    let mut signed_parts_by_msg_idx: HashMap<usize, Vec<VertexSignedPartRecord>> = HashMap::new();
    let mut correlations_by_logical: HashMap<LogicalCallId, VertexCallCorrelation> = HashMap::new();
    let mut stripped_foreign_attachments = 0usize;

    let entry_to_index: HashMap<u64, usize> = plan
        .messages
        .iter()
        .enumerate()
        .map(|(i, msg)| (msg.entry_id, i))
        .collect();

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
                if let Some(target_idx) = find_target_assistant_index(
                    &plan.messages,
                    &entry_to_index,
                    &att.covered_entries,
                    payload.turn_id,
                ) {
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

fn find_target_assistant_index(
    messages: &[CanonicalMessage],
    entry_to_index: &HashMap<u64, usize>,
    covered_entries: &[u64],
    turn_id: TurnId,
) -> Option<usize> {
    for entry_id in covered_entries.iter().rev() {
        if let Some(&idx) = entry_to_index.get(entry_id) {
            if messages
                .get(idx)
                .is_some_and(|msg| msg.role == MessageRole::Assistant)
            {
                return Some(idx);
            }
        }
    }
    if let Some(idx) = messages
        .iter()
        .rposition(|msg| msg.role == MessageRole::Assistant && msg.turn_id == turn_id)
    {
        return Some(idx);
    }
    if let Some(last_covered) = covered_entries.last() {
        if let Some(&idx) = entry_to_index.get(last_covered) {
            if let Some(next_msg) = messages.get(idx + 1) {
                if next_msg.role == MessageRole::Assistant {
                    return Some(idx + 1);
                }
            }
        }
    }
    None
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
                    .map(|id| id.as_str().to_owned()),
                detail: format!(
                    "cannot encode Vertex functionResponse ({}) without tool_name",
                    result.logical_call_id
                ),
            });
        };

        let native_id = result
            .provider_call_id
            .as_ref()
            .or_else(|| call_meta.and_then(|(_, id)| id.as_ref()))
            .or_else(|| corr_meta.and_then(|corr| corr.provider_call_id.as_ref()))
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

    for (_pos, _orig_idx, result, tool_name, native_id) in resolved {
        if !emitted_logical.insert(result.logical_call_id) {
            continue;
        }
        let mut fr = Map::new();
        fr.insert("name".to_owned(), Value::String(tool_name));
        fr.insert("response".to_owned(), encode_tool_outcome(&result.outcome));
        if let Some(id) = native_id {
            fr.insert("id".to_owned(), Value::String(id));
        }
        parts.push(json!({ "functionResponse": Value::Object(fr) }));
    }

    Ok(parts)
}

fn collect_extra_contributions(
    plan: &ProviderRequestPlan,
    embedded_injection_ids: &HashSet<&str>,
    resolver: Option<&dyn ContributionResolver>,
) -> (Vec<String>, Vec<String>) {
    let Some(resolver) = resolver else {
        return (Vec::new(), Vec::new());
    };

    let mut ordered: Vec<&InjectionReceipt> = plan.rendered_contributions.iter().collect();
    ordered.sort_by(|left, right| {
        (
            left.placement,
            left.ordering_key.as_str(),
            left.injection_id.as_str(),
        )
            .cmp(&(
                right.placement,
                right.ordering_key.as_str(),
                right.injection_id.as_str(),
            ))
    });

    let mut seen_keys: HashSet<(&str, &str)> = HashSet::new();
    let mut system_parts = Vec::new();
    let mut developer_parts = Vec::new();

    for receipt in ordered {
        if embedded_injection_ids.contains(receipt.injection_id.as_str()) {
            continue;
        }
        let dedup_key = (
            receipt.injection_id.as_str(),
            receipt.rendered_content_digest.as_hex(),
        );
        if !seen_keys.insert(dedup_key) {
            continue;
        }
        let Some(text) = resolver.resolve_contribution(receipt) else {
            continue;
        };
        if text.is_empty() {
            continue;
        }

        match receipt.placement {
            PromptRegion::SystemInstructions => system_parts.push(text),
            PromptRegion::ToolDefs
            | PromptRegion::SessionStartMemory
            | PromptRegion::HistoricalExchanges
            | PromptRegion::TurnLocalRecall
            | PromptRegion::VolatileTail
            | PromptRegion::CompactionEpoch => developer_parts.push(text),
        }
    }

    (system_parts, developer_parts)
}

fn extract_plain_text(msg: &CanonicalMessage) -> String {
    let mut parts = Vec::new();
    for block in &msg.content {
        if let ContentBlock::Text { text } = block {
            if !text.is_empty() {
                parts.push(text.as_str());
            }
        }
    }
    parts.join("\n")
}
