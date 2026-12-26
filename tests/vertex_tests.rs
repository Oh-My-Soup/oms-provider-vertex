//! Comprehensive integration & security test suite for `oms-provider-vertex`
//! (RFC-0001 v5 §§4.3, 4.4 Slot 1, R9–R11, R19, B4, B5).

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, VecDeque},
    fmt::Write as _,
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, ArtifactDigest, AttemptId, AuthorizationDomain, BlobRef, BranchId,
    CanonicalMessage, CapabilitySpec, ContentBlock, ContentDigest, ContractSlot, DeliveryState,
    ExecutionContextScope, ExecutionOwner, HttpBrokerRequest, HttpBrokerResponse, InjectionReceipt,
    LogicalCallId, MessageRole, ModuleId, ModuleManifest, ModuleTransport, MountMode,
    NetworkProtocol, PromptRegion, ProviderAccountAffinity, ProviderCallId, ProviderEvent,
    ProviderFinishReason, ProviderRequestPlan, ProviderTurnResult, RedirectPolicy,
    ReplayAttachment, ReplayCompatibilityKey, ReplayMode, RunId, SchedulingClass, SecretHandleId,
    SessionId, SpeculationClass, ToolDescriptor, ToolOutcome, ToolOutput, ToolResultBlock,
    TrustClass, TurnId,
};
use oms_provider_support::MAX_SSE_BODY_BYTES;
use oms_provider_vertex::{
    EncodeOptions, FixedClock, GOOGLE_VERTEX_API_FAMILY, InMemoryContributionResolver,
    InMemoryReplayPayloadStore, LogicalCallIdAllocator, MalformedCorrelationKind, PROVIDER_ID,
    PROVIDER_MODULE_ID, ParseContext, ReplayPayloadStore, RetryPolicy, StreamHealConfig,
    VertexError, VertexGeminiConfig, VertexGeminiProvider, VertexLocation, VertexSafetySetting,
    VertexServiceTier, VertexThinkingConfig, VertexThinkingLevel,
    encode_vertex_request_with_options, is_sse_response, parse_vertex_body, parse_vertex_chunks,
    resolve_vertex_endpoint,
};
use oms_sdk::{HttpBrokerStreamResponse, HttpCredentialBroker, Provider, SdkError};
use oms_security_runtime::{
    BrokerSecretEntry, LiveEpochFence, ProtectedSecret, ScopedHttpCredentialBroker,
    StreamingLiteralRedactor, canonical_origin,
};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::mpsc,
};
use url::Url;

// ============================================================================
// Pure-Tokio Local HTTP/1.1 Mock Server Utilities
// ============================================================================

#[derive(Debug, Clone)]
struct CapturedHttpRequest {
    request_line: String,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

async fn read_http_request(stream: &mut TcpStream) -> CapturedHttpRequest {
    let mut buf = Vec::with_capacity(4096);
    let header_end = loop {
        let mut tmp = [0u8; 1024];
        let n = stream.read(&mut tmp).await.expect("read HTTP request");
        if n == 0 {
            break buf.len();
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
    };

    let header_str = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut lines = header_str.split("\r\n");
    let request_line = lines.next().unwrap_or("").to_owned();
    let mut headers = BTreeMap::new();
    let mut content_length = 0usize;

    for line in lines {
        if let Some((raw_key, raw_value)) = line.split_once(':') {
            let key = raw_key.trim().to_ascii_lowercase();
            let val = raw_value.trim().to_owned();
            if key == "content-length" {
                content_length = val.parse::<usize>().unwrap_or(0);
            }
            headers.insert(key, val);
        }
    }

    let already_read_body = buf.len().saturating_sub(header_end);
    let mut body = buf[header_end..].to_vec();
    if content_length > already_read_body {
        let remaining = content_length - already_read_body;
        let mut rest = vec![0u8; remaining];
        stream
            .read_exact(&mut rest)
            .await
            .expect("read HTTP request body");
        body.extend_from_slice(&rest);
    }

    CapturedHttpRequest {
        request_line,
        headers,
        body,
    }
}

async fn write_http_response(
    stream: &mut TcpStream,
    status_line: &str,
    content_type: &str,
    extra_headers: &[(&str, &str)],
    body: &[u8],
) {
    let mut head = format!(
        "HTTP/1.1 {status_line}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    for (name, value) in extra_headers {
        write!(head, "{name}: {value}\r\n").expect("format header");
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes()).await.expect("write head");
    stream.write_all(body).await.expect("write body");
    stream.flush().await.expect("flush response");
}

fn build_scoped_broker(
    endpoint_url: &str,
    handle_name: &str,
    oauth_token_literal: &str,
) -> (
    SecretHandleId,
    BrokerSecretEntry,
    Arc<ScopedHttpCredentialBroker>,
) {
    let parsed = Url::parse(endpoint_url).expect("valid endpoint url");
    let origin = canonical_origin(&parsed).expect("canonical origin");
    let handle = SecretHandleId::new(handle_name).expect("valid handle");

    let redactor = StreamingLiteralRedactor::with_default_limit(vec![ProtectedSecret::new(
        handle_name,
        oauth_token_literal.as_bytes().to_vec(),
        b"[REDACTED]".to_vec(),
    )])
    .expect("redactor");

    let entry = BrokerSecretEntry::new(
        handle.clone(),
        oauth_token_literal,
        vec![origin],
        vec!["/v1/projects/".to_owned()],
    )
    .expect("broker secret entry");

    let broker = ScopedHttpCredentialBroker::new(LiveEpochFence::initial())
        .expect("broker")
        .with_redactor(redactor)
        .expect("redactor");
    broker
        .register_secret(entry.clone())
        .expect("register secret");

    (handle, entry, Arc::new(broker))
}

fn sample_tool(name: &str) -> ToolDescriptor {
    ToolDescriptor {
        tool_id: name.to_owned(),
        description: format!("Run {name} via brokered host capabilities"),
        input_schema_json: json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" }
            },
            "required": ["path"]
        }),
        scheduling_class: SchedulingClass::Read,
        conflict_footprint: None,
        approval_severity: ApprovalSeverity::Low,
        speculation_class: SpeculationClass::None,
        mount_mode: MountMode::TopLevel,
        required_capabilities: Vec::new(),
    }
}

fn mk_msg(
    entry_id: u64,
    parent_entry_id: Option<u64>,
    turn_id: u64,
    role: MessageRole,
    content: Vec<ContentBlock>,
) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id,
        turn_id: TurnId::new(turn_id),
        role,
        content,
        created_at_unix_ms: 1_700_600_000_000 + entry_id,
        injection_receipts: Vec::new(),
    }
}

fn mk_plan(
    turn_id: u64,
    model: &str,
    messages: Vec<CanonicalMessage>,
    tools: Vec<ToolDescriptor>,
) -> ProviderRequestPlan {
    ProviderRequestPlan {
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        run_id: RunId::initial(),
        turn_id: TurnId::new(turn_id),
        attempt_id: AttemptId::initial(),
        model: model.to_owned(),
        messages,
        tools,
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: None,
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("domain-vertex-test").unwrap(),
        plan_digest: ContentDigest::sha256_of(format!("vertex-plan-{turn_id}").as_bytes()),
    }
}

async fn drain_events(mut rx: mpsc::Receiver<ProviderEvent>) -> Vec<ProviderEvent> {
    let mut events = Vec::new();
    while let Some(ev) = rx.recv().await {
        events.push(ev);
    }
    events
}

/// Run one turn against a server that answers with `status_line` and `body`.
async fn run_turn_against(
    status_line: &'static str,
    content_type: &'static str,
    body: String,
) -> (Result<ProviderTurnResult, VertexError>, Vec<ProviderEvent>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let server = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.expect("accept");
        read_http_request(&mut stream).await;
        write_http_response(&mut stream, status_line, content_type, &[], body.as_bytes()).await;
    });

    let (handle, _entry, broker) = build_scoped_broker(
        &format!("http://{addr}/v1/projects/"),
        "google-vertex-oauth",
        "unrelated-token",
    );
    let config = VertexGeminiConfig::new(
        "gcp-errors",
        VertexLocation::Global,
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-errors").unwrap(),
        handle,
    )
    .with_endpoint_override(format!("http://{addr}/v1"));
    let provider = VertexGeminiProvider::new(config, broker).unwrap();
    let plan = mk_plan(
        1,
        "gemini-2.5-pro",
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "run".to_owned(),
            }],
        )],
        Vec::new(),
    );
    let (tx, rx) = mpsc::channel(64);
    let result = provider.stream_turn_typed(plan, tx).await;
    server.await.unwrap();
    (result, drain_events(rx).await)
}

#[tokio::test]
async fn test_upstream_error_text_is_scrubbed_and_bounded() {
    // JSON error message and status, with the OAuth access token.
    let body = json!({ "error": {
        "status": "UNAUTHENTICATED",
        "message": "Invalid token ya29.a0AfH6SMC_leaked, key AIzaSyLeaked333, Bearer opaque_tok_1. Sign in."
    }});
    let (result, _) =
        run_turn_against("401 Unauthorized", "application/json", body.to_string()).await;
    assert_eq!(
        result.unwrap_err(),
        VertexError::HttpStatus {
            status: 401,
            provider_code: Some("UNAUTHENTICATED".to_owned()),
            body_excerpt: "Invalid token [REDACTED], key [REDACTED], Bearer [REDACTED]. Sign in."
                .to_owned(),
            retryable: false,
            retry_after: None,
        }
    );

    // Raw body.
    let (result, _) = run_turn_against(
        "403 Forbidden",
        "text/plain",
        "x-goog-api-key: opaque_tok_2 and api_key=opaque_tok_3&mode=fast".to_owned(),
    )
    .await;
    assert_eq!(
        result.unwrap_err(),
        VertexError::HttpStatus {
            status: 403,
            provider_code: None,
            body_excerpt: "x-goog-api-key: [REDACTED] and api_key=[REDACTED]&mode=fast".to_owned(),
            retryable: false,
            retry_after: None,
        }
    );

    // A token across the 512-byte limit, with and without a recognizable pattern.
    let pad = "x ".repeat(250);
    for token in [
        "ya29.crossing-the-limit-secret",
        "opaquecrossingthelimitsecretvalue",
    ] {
        let body = json!({ "error": { "message": format!("{pad}{token} tail") } });
        let (result, _) =
            run_turn_against("401 Unauthorized", "application/json", body.to_string()).await;
        let err = result.unwrap_err();
        let VertexError::HttpStatus { body_excerpt, .. } = err else {
            panic!("expected HttpStatus, got {err:?}");
        };
        assert!(!body_excerpt.contains("ya29"), "{body_excerpt}");
        assert!(!body_excerpt.contains("opaque"), "{body_excerpt}");
        assert!(body_excerpt.ends_with("..."), "{body_excerpt}");
        assert!(body_excerpt.len() <= 515);
    }

    // In-band error.
    let chunk = json!({ "error": {
        "status": "INTERNAL ya29.in-status",
        "message": format!("bad token ya29.in-message {}", "y ".repeat(600))
    }});
    let (result, _) =
        run_turn_against("200 OK", "text/event-stream", format!("data: {chunk}\n\n")).await;
    let err = result.unwrap_err();
    let VertexError::ProviderResponseFailed {
        code,
        message,
        retry_after,
    } = err
    else {
        panic!("expected ProviderResponseFailed, got {err:?}");
    };
    assert_eq!(code.as_deref(), Some("INTERNAL [REDACTED]"));
    assert!(message.starts_with("bad token [REDACTED] y"), "{message}");
    assert!(message.len() <= 515);
    assert_eq!(retry_after, None);

    // Prompt block text.
    let chunk = json!({ "promptFeedback": {
        "blockReason": " OTHER ",
        "blockReasonMessage": "blocked ya29.in-block-message"
    }});
    let (result, events) =
        run_turn_against("200 OK", "text/event-stream", format!("data: {chunk}\n\n")).await;
    assert_eq!(
        result.unwrap().finish_reason,
        ProviderFinishReason::ContentFilter
    );
    assert!(events.iter().any(|event| matches!(
        event,
        ProviderEvent::RefusalDiagnostic { message, .. }
            if message == "Vertex prompt blocked (OTHER): blocked [REDACTED]"
    )));
}

#[tokio::test]
async fn unknown_finish_reason_diagnostics_are_control_safe_scrubbed_and_bounded() {
    let raw_reason = format!(
        "\u{1b}[31mUPSTREAM\nya29.finish-reason-secret {}",
        "oversized ".repeat(40)
    );
    let chunk = json!({
        "candidates": [{
            "content": { "role": "model", "parts": [{ "text": "partial" }] },
            "finishReason": raw_reason
        }]
    });
    let (result, events) =
        run_turn_against("200 OK", "text/event-stream", format!("data: {chunk}\n\n")).await;
    assert_eq!(result.unwrap().finish_reason, ProviderFinishReason::Error);

    let (message, provider_code) = events
        .iter()
        .find_map(|event| match event {
            ProviderEvent::RefusalDiagnostic {
                message,
                provider_code: Some(provider_code),
            } => Some((message, provider_code)),
            _ => None,
        })
        .expect("broken-off finish reason diagnostic");
    assert!(provider_code.len() <= 131, "{provider_code:?}");
    assert!(!provider_code.contains('\u{1b}'), "{provider_code:?}");
    assert!(!provider_code.contains('\n'), "{provider_code:?}");
    assert!(!provider_code.contains("ya29."), "{provider_code:?}");
    assert!(
        message.ends_with(provider_code),
        "diagnostic must use the stored scrubbed code: {message:?}"
    );
}

#[tokio::test]
async fn non_streaming_arrays_validate_every_chunk_before_incomplete_classification() {
    let config = stream_config();
    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"json-array-shape"),
        compatibility_key: config.compatibility_key(),
        now_unix_ms: 1_700_000_000_000,
    };
    let alloc = LogicalCallIdAllocator::default();

    for payload in [
        json!([]),
        json!([1]),
        json!([{}, false]),
        json!("primitive"),
    ] {
        let bytes = serde_json::to_vec(&payload).unwrap();
        let (tx, _rx) = mpsc::channel(8);
        let error = parse_vertex_body(&bytes, &ctx, &alloc, None, &tx)
            .await
            .expect_err("invalid JSON response shape must fail");
        assert!(
            matches!(error, VertexError::MalformedResponse(_)),
            "{payload} produced {error:?}"
        );
    }

    let (tx, _rx) = mpsc::channel(8);
    let error = parse_vertex_body(b"[{}]", &ctx, &alloc, None, &tx)
        .await
        .expect_err("object array without finishReason must be incomplete");
    assert!(matches!(error, VertexError::IncompleteResponse(_)));

    let unspecified = serde_json::to_vec(&json!([{
        "promptFeedback": { "blockReason": " BLOCK_REASON_UNSPECIFIED " }
    }]))
    .unwrap();
    let (tx, _rx) = mpsc::channel(8);
    let error = parse_vertex_body(&unspecified, &ctx, &alloc, None, &tx)
        .await
        .expect_err("trimmed unspecified block reason is not an end marker");
    assert!(matches!(error, VertexError::IncompleteResponse(_)));
}

#[test]
fn test_sse_detection_accepts_invalid_utf8() {
    let headers = BTreeMap::new();
    assert!(is_sse_response(&headers, b"data: {}\n\n\xff"));
    assert!(is_sse_response(&headers, b"\r\n: ping \xff\n"));
    assert!(!is_sse_response(&headers, b" [{\"text\":\"\xff\"}]"));
    assert!(!is_sse_response(&headers, b"{\"text\":\"\xff\"}"));
}

// ============================================================================
// TEST 1: Regional vs Global Endpoint Builder + Traversal / `?key=` Rejection
// ============================================================================

#[test]
fn test_1_regional_vs_global_endpoint_builder_and_r19_injection_rejection() {
    let affinity = ProviderAccountAffinity::new("acct-gcp-prod").unwrap();
    let handle = SecretHandleId::new("google-vertex-oauth").unwrap();

    // 1. Global location -> https://aiplatform.googleapis.com/v1/...
    let cfg_global = VertexGeminiConfig::new(
        "acme-ai-prod-123",
        VertexLocation::Global,
        "gemini-2.5-pro",
        affinity.clone(),
        handle.clone(),
    );
    assert_eq!(
        resolve_vertex_endpoint(&cfg_global, None).unwrap().as_str(),
        "https://aiplatform.googleapis.com/v1/projects/acme-ai-prod-123/locations/global/publishers/google/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
    );

    // 2. Regional locations -> https://{location}-aiplatform.googleapis.com/v1/...
    let cfg_us = VertexGeminiConfig::new(
        "acme-ai-prod-123",
        VertexLocation::parse("us-central1").unwrap(),
        "gemini-2.5-flash",
        affinity.clone(),
        handle.clone(),
    );
    assert_eq!(
        resolve_vertex_endpoint(&cfg_us, None).unwrap().as_str(),
        "https://us-central1-aiplatform.googleapis.com/v1/projects/acme-ai-prod-123/locations/us-central1/publishers/google/models/gemini-2.5-flash:streamGenerateContent?alt=sse"
    );

    let cfg_eu = VertexGeminiConfig::new(
        "acme-ai-prod-123",
        VertexLocation::parse("europe-west4").unwrap(),
        "gemini-2.5-pro",
        affinity.clone(),
        handle.clone(),
    )
    .with_stream(false);
    assert_eq!(
        resolve_vertex_endpoint(&cfg_eu, None).unwrap().as_str(),
        "https://europe-west4-aiplatform.googleapis.com/v1/projects/acme-ai-prod-123/locations/europe-west4/publishers/google/models/gemini-2.5-pro:generateContent"
    );

    // Multi-region REP endpoint matches upstream `resolveVertexEndpointHost`.
    let cfg_rep = VertexGeminiConfig::new(
        "acme-ai-prod-123",
        VertexLocation::parse("eu").unwrap(),
        "gemini-2.5-pro",
        affinity.clone(),
        handle.clone(),
    );
    assert_eq!(
        resolve_vertex_endpoint(&cfg_rep, None).unwrap().as_str(),
        "https://aiplatform.eu.rep.googleapis.com/v1/projects/acme-ai-prod-123/locations/eu/publishers/google/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
    );

    // 3. Explicit validated PSC / VPC endpoint_override.
    let cfg_psc = cfg_us
        .clone()
        .with_endpoint_override("https://psc-vertex.corp.internal/v1");
    assert_eq!(
        resolve_vertex_endpoint(&cfg_psc, None).unwrap().as_str(),
        "https://psc-vertex.corp.internal/v1/projects/acme-ai-prod-123/locations/us-central1/publishers/google/models/gemini-2.5-flash:streamGenerateContent?alt=sse"
    );

    // 4. Strict fail-closed rejection on project_id traversal / injection / `?key=` (R19).
    for bad_project in [
        "",
        "../other-proj",
        "proj/evil",
        "proj?key=AIzaSecret",
        "proj#frag",
        "proj with space",
        "proj%2fother",
    ] {
        let bad = VertexGeminiConfig::new(
            bad_project,
            VertexLocation::Global,
            "gemini-2.5-pro",
            affinity.clone(),
            handle.clone(),
        );
        assert!(
            matches!(
                resolve_vertex_endpoint(&bad, None),
                Err(VertexError::InvalidConfig(_))
            ),
            "expected InvalidConfig for project_id `{bad_project}`"
        );
    }

    // 5. Strict fail-closed rejection on location traversal / injection.
    for bad_loc in [
        "",
        "../global",
        "us-central1/evil",
        "us-central1?key=abc",
        "us-central1#x",
        "us central1",
        "US-CENTRAL1",
        "-us-central1",
    ] {
        assert!(VertexLocation::parse(bad_loc).is_err());
        let bad = VertexGeminiConfig::new(
            "acme-proj",
            VertexLocation::Regional(bad_loc.to_owned()),
            "gemini-2.5-pro",
            affinity.clone(),
            handle.clone(),
        );
        assert!(
            matches!(
                resolve_vertex_endpoint(&bad, None),
                Err(VertexError::InvalidConfig(_))
            ),
            "expected InvalidConfig for location `{bad_loc}`"
        );
    }

    // 6. Strict fail-closed rejection on model_id traversal / injection / `?key=`.
    for bad_model in [
        "",
        "../secret-model",
        "models/gemini-2.5-pro",
        "gemini-2.5-pro?key=AIzaSecret",
        "gemini-2.5-pro#frag",
        "gemini 2.5 pro",
    ] {
        let bad = VertexGeminiConfig::new(
            "acme-proj",
            VertexLocation::Global,
            bad_model,
            affinity.clone(),
            handle.clone(),
        );
        assert!(
            matches!(
                resolve_vertex_endpoint(&bad, None),
                Err(VertexError::InvalidConfig(_))
            ),
            "expected InvalidConfig for model_id `{bad_model}`"
        );
    }

    // 7. Strict fail-closed rejection on `endpoint_override` with `?key=`, userinfo, traversal.
    for bad_override in [
        "https://aiplatform.googleapis.com/v1?key=AIzaSecret",
        "https://user:pass@aiplatform.googleapis.com/v1",
        "https://aiplatform.googleapis.com/v1/../admin",
        "https://aiplatform.googleapis.com/v1/%2e%2e",
        "ftp://aiplatform.googleapis.com/v1",
    ] {
        let bad = cfg_global.clone().with_endpoint_override(bad_override);
        assert!(
            matches!(
                resolve_vertex_endpoint(&bad, None),
                Err(VertexError::InvalidConfig(_))
            ),
            "expected InvalidConfig for endpoint_override `{bad_override}`"
        );
    }

    // An invalid segment can contain a key, so the error does not repeat it.
    let set_segment: [fn(&mut VertexGeminiConfig, String); 5] = [
        |cfg, value| cfg.project_id = value,
        |cfg, value| cfg.location = VertexLocation::Regional(value),
        |cfg, value| cfg.publisher = value,
        |cfg, value| cfg.model = value,
        |cfg, value| cfg.api_version = value,
    ];
    for set in set_segment {
        for value in [
            "a?key=hidden",
            "a key=hidden",
            "a=hidden",
            ".a-hidden",
            "-hidden=",
        ] {
            let mut bad = cfg_global.clone();
            set(&mut bad, value.to_owned());
            let error = resolve_vertex_endpoint(&bad, None).unwrap_err().to_string();
            assert!(!error.contains("hidden"), "{error}");
        }
    }

    // 8. Reject AllowListedOrigins redirect policy per B5.
    let bad_redir = cfg_global.with_redirect_policy(RedirectPolicy::AllowListedOrigins {
        origins: vec!["https://evil.example.com".to_owned()],
    });
    assert!(matches!(
        bad_redir.validate(),
        Err(VertexError::InvalidConfig(_))
    ));
}

// ============================================================================
// TEST 2: Live Tokio HTTP Server Testing OAuth2 Bearer + `x-goog-user-project`,
//         Streaming Thoughts + Verbatim `thoughtSignature` + `functionCall` + Turn 2 Replay
// ============================================================================

#[tokio::test]
async fn test_2_live_http_oauth_bearer_quota_project_and_thought_signature_replay() {
    let oauth_token = "ya29.a0AfH6SMC_LIVE_VERTEX_OAUTH_BEARER_SECRET_9999";
    let thought_sig = "CiQBAgMEBQYHCAkKCwwNDg8QERITFBUWFxgZGhscHR4fICEiIw==";
    let fc_sig = "CkUBVkVSVEVYX0ZVTl9DQUxMX1RIT1VHSFRfU0lHTkFUVVJF==";

    let sse_turn1 = format!(
        concat!(
            "data: {{\"responseId\":\"vtx_resp_001\",\"candidates\":[{{\"content\":{{\"role\":\"model\",\"parts\":[{{\"thought\":true,\"text\":\"Analyzing workspace \"}}]}}}}]}}\n\n",
            "data: {{\"responseId\":\"vtx_resp_001\",\"candidates\":[{{\"content\":{{\"role\":\"model\",\"parts\":[{{\"thought\":true,\"text\":\"structure.\",\"thoughtSignature\":\"{thought_sig}\"}}]}}}},{{\"content\":{{\"role\":\"model\",\"parts\":[]}}}}]}}\n\n",
            "data: {{\"responseId\":\"vtx_resp_001\",\"candidates\":[{{\"content\":{{\"role\":\"model\",\"parts\":[{{\"text\":\"Reading Cargo.toml and src.\"}}]}}}},{{\"index\":1}}]}}\n\n",
            "data: {{\"responseId\":\"vtx_resp_001\",\"candidates\":[{{\"content\":{{\"role\":\"model\",\"parts\":[{{\"functionCall\":{{\"id\":\"vtx_fc_01\",\"name\":\"read_file\",\"args\":{{\"path\":\"Cargo.toml\"}}}},\"thoughtSignature\":\"{fc_sig}\"}},{{\"functionCall\":{{\"id\":\"vtx_fc_02\",\"name\":\"list_dir\",\"args\":{{\"path\":\"src\"}}}}}}]}},\"finishReason\":\"STOP\"}}],\"usageMetadata\":{{\"promptTokenCount\":420,\"candidatesTokenCount\":55,\"thoughtsTokenCount\":95,\"cachedContentTokenCount\":180,\"totalTokenCount\":570}}}}\n\n"
        ),
        thought_sig = thought_sig,
        fc_sig = fc_sig,
    );

    let sse_turn2 = "data: {\"responseId\":\"vtx_resp_002\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"All checks passed cleanly.\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":600,\"candidatesTokenCount\":14,\"thoughtsTokenCount\":0,\"cachedContentTokenCount\":180,\"totalTokenCount\":614}}\n\n";

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let captured = Arc::new(Mutex::new(Vec::<CapturedHttpRequest>::new()));
    let captured_srv = captured.clone();

    let server = tokio::spawn(async move {
        for sse_body in [sse_turn1.as_bytes(), sse_turn2.as_bytes()] {
            let (mut stream, _) = listener.accept().await.expect("accept");
            let req = read_http_request(&mut stream).await;
            captured_srv.lock().unwrap().push(req);
            write_http_response(
                &mut stream,
                "200 OK",
                "text/event-stream; charset=utf-8",
                &[],
                sse_body,
            )
            .await;
        }
    });

    let override_base = format!("http://{addr}/v1");
    let expected_url = format!(
        "http://{addr}/v1/projects/gcp-prod-ai/locations/us-central1/publishers/google/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
    );
    let (handle, _entry, broker) =
        build_scoped_broker(&expected_url, "google-vertex-oauth", oauth_token);

    let config = VertexGeminiConfig::new(
        "gcp-prod-ai",
        VertexLocation::parse("us-central1").unwrap(),
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-gcp-live").unwrap(),
        handle,
    )
    .with_endpoint_override(&override_base)
    .with_quota_project_id("gcp-billing-quota-proj")
    .with_system_instruction_override("Follow strict enterprise coding standards.")
    .with_thinking(VertexThinkingConfig::with_budget(2048))
    .with_safety_settings(VertexSafetySetting::permissive_defaults())
    .with_label("env", "prod")
    .with_label("team", "oms")
    .with_service_tier(VertexServiceTier::Priority);

    let clock = Arc::new(FixedClock::new(1_700_600_100_000));
    let provider = VertexGeminiProvider::new(config, broker)
        .unwrap()
        .with_clock(clock);

    assert_eq!(provider.provider_id(), PROVIDER_ID);
    assert_eq!(provider.provider_id(), "google-vertex");

    // Turn 1
    let plan1 = mk_plan(
        1,
        "gemini-2.5-pro",
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Inspect Cargo.toml and src".to_owned(),
            }],
        )],
        vec![sample_tool("read_file"), sample_tool("list_dir")],
    );

    let (tx1, rx1) = mpsc::channel(64);
    let res1 = provider.stream_turn(plan1.clone(), tx1).await.unwrap();
    let events1 = drain_events(rx1).await;

    assert_eq!(res1.response_id.as_deref(), Some("vtx_resp_001"));
    assert_eq!(res1.finish_reason, ProviderFinishReason::ToolCalls);
    assert_eq!(res1.usage.input_tokens, 420);
    assert_eq!(res1.usage.output_tokens, 150); // 55 candidates + 95 thoughts
    assert_eq!(res1.usage.cached_input_tokens, 180);
    assert_eq!(res1.usage.reasoning_tokens, 95);
    assert_eq!(res1.tool_calls.len(), 2);
    assert!(events1.iter().any(|event| matches!(
        event,
        ProviderEvent::ReasoningDelta { delta } if delta.contains("Analyzing workspace")
    )));
    assert!(events1.iter().any(|event| matches!(
        event,
        ProviderEvent::ReplayAttachmentProduced(attachment)
        if attachment.replay_mode == ReplayMode::SignedBlock
            && attachment.compatibility_key.api_family == GOOGLE_VERTEX_API_FAMILY
    )));

    // Turn 2: attach Turn 1's ReplayAttachments + a foreign incompatible attachment +
    // deliver tool results out-of-order (call #2 before call #1)!
    let foreign_att = ReplayAttachment {
        owner: ModuleId::new("oms/provider-anthropic").unwrap(),
        format_version: semver::Version::new(0, 1, 0),
        scope: "turn:1:foreign".to_owned(),
        covered_entries: vec![2],
        base_projection_digest: ContentDigest::sha256_of(b"foreign"),
        compatibility_key: ReplayCompatibilityKey {
            provider_impl: "oms/provider-anthropic".to_owned(),
            api_family: "anthropic_messages".to_owned(),
            endpoint: "https://api.anthropic.com/v1/messages".to_owned(),
            account_scope: ProviderAccountAffinity::new("acct-foreign").unwrap(),
            model_compat_class: "anthropic-messages-v1".to_owned(),
            encoding_rev: "messages-v1".to_owned(),
        },
        payload_ref: BlobRef::new(
            "blob:sha256:1111111111111111111111111111111111111111111111111111111111111111",
        )
        .unwrap(),
        replay_mode: ReplayMode::SignedBlock,
    };

    let mut plan2 = mk_plan(
        2,
        "gemini-2.5-pro",
        vec![
            plan1.messages[0].clone(),
            mk_msg(
                2,
                Some(1),
                1,
                MessageRole::Assistant,
                res1.assistant_content,
            ),
            mk_msg(
                3,
                Some(2),
                1,
                MessageRole::Tool,
                vec![ContentBlock::ToolResult(ToolResultBlock {
                    logical_call_id: res1.tool_calls[1].logical_call_id,
                    provider_call_id: res1.tool_calls[1].provider_call_id.clone(),
                    provider_item_id: None,
                    tool_name: "list_dir".to_owned(),
                    outcome: ToolOutcome::Completed {
                        output: ToolOutput {
                            content_blocks: vec![ContentBlock::Text {
                                text: "lib.rs\nconfig.rs".to_owned(),
                            }],
                            details_json: Value::Null,
                            is_error: false,
                            artifacts: Vec::new(),
                        },
                    },
                })],
            ),
            mk_msg(
                4,
                Some(3),
                1,
                MessageRole::Tool,
                vec![ContentBlock::ToolResult(ToolResultBlock {
                    logical_call_id: res1.tool_calls[0].logical_call_id,
                    provider_call_id: res1.tool_calls[0].provider_call_id.clone(),
                    provider_item_id: None,
                    tool_name: "read_file".to_owned(),
                    outcome: ToolOutcome::Completed {
                        output: ToolOutput {
                            content_blocks: vec![ContentBlock::Text {
                                text: "[package]\nname = \"oms-provider-vertex\"".to_owned(),
                            }],
                            details_json: Value::Null,
                            is_error: false,
                            artifacts: Vec::new(),
                        },
                    },
                })],
            ),
        ],
        vec![sample_tool("read_file"), sample_tool("list_dir")],
    );
    plan2.replay_attachments = res1.replay_attachments;
    plan2.replay_attachments.push(foreign_att);

    let (tx2, _rx2) = mpsc::channel(64);
    let res2 = provider.stream_turn(plan2, tx2).await.unwrap();
    assert_eq!(res2.response_id.as_deref(), Some("vtx_resp_002"));
    assert_eq!(res2.finish_reason, ProviderFinishReason::Stop);

    server.await.expect("server join");

    let reqs = captured.lock().unwrap();
    assert_eq!(reqs.len(), 2);

    // Verify exact URL, OAuth Bearer header, quota project header, and priority header!
    for req in reqs.iter() {
        assert_eq!(
            req.request_line,
            "POST /v1/projects/gcp-prod-ai/locations/us-central1/publishers/google/models/gemini-2.5-pro:streamGenerateContent?alt=sse HTTP/1.1"
        );
        assert_eq!(
            req.headers.get("authorization").map(String::as_str),
            Some(format!("Bearer {oauth_token}").as_str())
        );
        assert_eq!(
            req.headers.get("x-goog-user-project").map(String::as_str),
            Some("gcp-billing-quota-proj")
        );
        // Priority pay-as-you-go is only supported on global/us/eu endpoints, so single-region
        // `us-central1` omits `x-vertex-ai-llm-shared-request-type`.
        assert_eq!(
            req.headers
                .get("x-vertex-ai-llm-shared-request-type")
                .map(String::as_str),
            None
        );
    }

    // Verify Turn 1 body: thinkingConfig, labels, safetySettings, systemInstruction, tools.
    let body1: Value = serde_json::from_slice(&reqs[0].body).unwrap();
    assert_eq!(
        body1["generationConfig"]["thinkingConfig"]["includeThoughts"],
        true
    );
    assert_eq!(
        body1["generationConfig"]["thinkingConfig"]["thinkingBudget"],
        2048
    );
    assert_eq!(body1["labels"]["env"], "prod");
    assert_eq!(body1["labels"]["team"], "oms");
    assert_eq!(body1["safetySettings"].as_array().unwrap().len(), 4);

    // Verify Turn 2 body preserved BYTE-EXACT `thoughtSignature`s on both thought AND functionCall
    // AND restored canonical `functionResponse` order (read_file first, list_dir second)!
    let body2: Value = serde_json::from_slice(&reqs[1].body).unwrap();
    let contents2 = body2["contents"].as_array().unwrap();
    assert_eq!(contents2.len(), 3); // user, model, user(functionResponses)

    let model_parts = contents2[1]["parts"].as_array().unwrap();
    assert_eq!(model_parts[0]["thought"], true);
    assert_eq!(model_parts[0]["text"], "Analyzing workspace ");
    assert!(model_parts[0].get("thoughtSignature").is_none());
    assert_eq!(model_parts[1]["thought"], true);
    assert_eq!(model_parts[1]["text"], "structure.");
    assert_eq!(model_parts[1]["thoughtSignature"], thought_sig);
    assert_eq!(model_parts[2]["text"], "Reading Cargo.toml and src.");

    let fc_part_1 = model_parts
        .iter()
        .find(|part| {
            part.pointer("/functionCall/name").and_then(Value::as_str) == Some("read_file")
        })
        .expect("read_file functionCall part");
    assert_eq!(fc_part_1["thoughtSignature"], fc_sig);
    assert_eq!(fc_part_1["functionCall"]["id"], "vtx_fc_01");

    let resp_parts = contents2[2]["parts"].as_array().unwrap();
    assert_eq!(resp_parts.len(), 2);
    assert_eq!(resp_parts[0]["functionResponse"]["name"], "read_file");
    assert_eq!(resp_parts[0]["functionResponse"]["id"], "vtx_fc_01");
    assert_eq!(resp_parts[1]["functionResponse"]["name"], "list_dir");
    assert_eq!(resp_parts[1]["functionResponse"]["id"], "vtx_fc_02");
}

// ============================================================================
// TEST 3: Positional & Explicit B4 Function Call Correlation (Rejecting
//         Duplicate Non-Empty `functionCall.id` Fail-Closed!)
// ============================================================================

#[tokio::test]
async fn test_3_positional_and_explicit_b4_correlation() {
    let cfg = VertexGeminiConfig::new(
        "gcp-b4-proj",
        VertexLocation::Global,
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-b4").unwrap(),
        SecretHandleId::new("vtx-b4-oauth").unwrap(),
    );
    let replay_store = InMemoryReplayPayloadStore::new();
    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"b4-pos"),
        compatibility_key: cfg.compatibility_key(),
        now_unix_ms: 1_700_610_000_000,
    };

    // Case A: Positional (id-less) parallel Gemini functionCalls preserve order with NO fabricated IDs!
    let sse_positional = "data: {\"responseId\":\"vtx_pos_1\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"functionCall\":{\"name\":\"read_file\",\"args\":{\"path\":\"a.rs\"}}},{\"functionCall\":{\"name\":\"list_dir\",\"args\":{\"path\":\"src\"}}}]},\"finishReason\":\"STOP\"}]}\n\n";
    let (tx_pos, _rx_pos) = mpsc::channel(32);
    let res_pos = parse_vertex_chunks(
        [sse_positional.as_bytes()],
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&replay_store),
        &tx_pos,
    )
    .await
    .unwrap();
    assert_eq!(res_pos.tool_calls.len(), 2);
    assert_eq!(res_pos.tool_calls[0].logical_call_id, LogicalCallId::new(1));
    assert_eq!(res_pos.tool_calls[0].provider_call_id, None);
    assert_eq!(res_pos.tool_calls[1].logical_call_id, LogicalCallId::new(2));
    assert_eq!(res_pos.tool_calls[1].provider_call_id, None);

    // Turn 2 out-of-order positional tool results restore canonical order WITHOUT fabricating `"id"`.
    let mut plan2 = mk_plan(
        2,
        "gemini-2.5-pro",
        vec![
            mk_msg(
                1,
                None,
                1,
                MessageRole::User,
                vec![ContentBlock::Text {
                    text: "Check files".to_owned(),
                }],
            ),
            mk_msg(
                2,
                Some(1),
                1,
                MessageRole::Assistant,
                res_pos.assistant_content,
            ),
            mk_msg(
                3,
                Some(2),
                1,
                MessageRole::Tool,
                vec![ContentBlock::ToolResult(ToolResultBlock {
                    logical_call_id: LogicalCallId::new(2),
                    provider_call_id: None,
                    provider_item_id: None,
                    tool_name: "list_dir".to_owned(),
                    outcome: ToolOutcome::Completed {
                        output: ToolOutput {
                            content_blocks: vec![ContentBlock::Text {
                                text: "src/lib.rs".to_owned(),
                            }],
                            details_json: Value::Null,
                            is_error: false,
                            artifacts: Vec::new(),
                        },
                    },
                })],
            ),
            mk_msg(
                4,
                Some(3),
                1,
                MessageRole::Tool,
                vec![ContentBlock::ToolResult(ToolResultBlock {
                    logical_call_id: LogicalCallId::new(1),
                    provider_call_id: None,
                    provider_item_id: None,
                    tool_name: "read_file".to_owned(),
                    outcome: ToolOutcome::Completed {
                        output: ToolOutput {
                            content_blocks: vec![ContentBlock::Text {
                                text: "fn main() {}".to_owned(),
                            }],
                            details_json: Value::Null,
                            is_error: false,
                            artifacts: Vec::new(),
                        },
                    },
                })],
            ),
        ],
        vec![sample_tool("read_file"), sample_tool("list_dir")],
    );
    plan2.replay_attachments = res_pos.replay_attachments;

    let encoded2 = encode_vertex_request_with_options(
        &cfg,
        &plan2,
        &EncodeOptions::new().with_replay_store(&replay_store),
    )
    .unwrap();
    let resp_parts = encoded2.body["contents"][2]["parts"].as_array().unwrap();
    assert_eq!(resp_parts[0]["functionResponse"]["name"], "read_file");
    assert!(resp_parts[0]["functionResponse"].get("id").is_none());
    assert_eq!(resp_parts[1]["functionResponse"]["name"], "list_dir");
    assert!(resp_parts[1]["functionResponse"].get("id").is_none());

    // Case B: Duplicate non-empty explicit `functionCall.id` REJECTED fail-closed BEFORE execution!
    let sse_dup = "data: {\"responseId\":\"vtx_dup\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"functionCall\":{\"id\":\"dup_id_42\",\"name\":\"read_file\",\"args\":{\"path\":\"a.rs\"}}},{\"functionCall\":{\"id\":\"dup_id_42\",\"name\":\"read_file\",\"args\":{\"path\":\"b.rs\"}}}]},\"finishReason\":\"STOP\"}]}\n\n";
    let (tx_dup, rx_dup) = mpsc::channel(32);
    let err_dup = parse_vertex_chunks(
        [sse_dup.as_bytes()],
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&replay_store),
        &tx_dup,
    )
    .await
    .unwrap_err();
    drop(tx_dup);
    let events_dup = drain_events(rx_dup).await;

    assert!(err_dup.is_malformed_native_correlation());
    match err_dup {
        VertexError::MalformedNativeCorrelation {
            kind,
            logical_call_ids,
            native_call_id,
            ..
        } => {
            assert_eq!(kind, MalformedCorrelationKind::DuplicateExplicitCallId);
            assert_eq!(
                logical_call_ids,
                vec![LogicalCallId::new(1), LogicalCallId::new(2)]
            );
            assert_eq!(native_call_id.as_deref(), Some("dup_id_42"));
        }
        other => panic!("expected DuplicateExplicitCallId, got {other:?}"),
    }
    assert!(!events_dup.iter().any(|event| matches!(
        event,
        ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
    )));

    // Case C: Empty explicit `functionCall.id` and missing `functionCall.name` rejected fail-closed!
    let sse_empty_id = "data: {\"responseId\":\"vtx_empty\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"functionCall\":{\"id\":\"  \",\"name\":\"read_file\",\"args\":{}}}]},\"finishReason\":\"STOP\"}]}\n\n";
    let (tx_e, _rx_e) = mpsc::channel(16);
    let err_empty = parse_vertex_chunks(
        [sse_empty_id.as_bytes()],
        &ctx,
        &LogicalCallIdAllocator::default(),
        None,
        &tx_e,
    )
    .await
    .unwrap_err();
    assert!(matches!(
        err_empty,
        VertexError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::EmptyExplicitCallId,
            ..
        }
    ));
}

// ============================================================================
// TEST 4: `SAFETY` / `RECITATION` / `PROHIBITED_CONTENT` Refusal Isolation
// ============================================================================

#[tokio::test]
async fn test_4_safety_recitation_prohibited_content_refusal_isolation() {
    let cfg = VertexGeminiConfig::new(
        "gcp-safety-proj",
        VertexLocation::Global,
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-safety").unwrap(),
        SecretHandleId::new("vtx-safety-oauth").unwrap(),
    );
    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"safety"),
        compatibility_key: cfg.compatibility_key(),
        now_unix_ms: 1_700_620_000_000,
    };

    for reason in ["SAFETY", "RECITATION", "PROHIBITED_CONTENT"] {
        let sse = format!(
            "data: {{\"responseId\":\"vtx_{reason}\",\"candidates\":[{{\"content\":{{\"role\":\"model\",\"parts\":[{{\"text\":\"partial unsafe text that must be isolated\"}}]}},\"finishReason\":\"{reason}\"}}],\"usageMetadata\":{{\"promptTokenCount\":90,\"candidatesTokenCount\":10,\"thoughtsTokenCount\":0,\"totalTokenCount\":100}}}}\n\n"
        );
        let (tx, rx) = mpsc::channel(32);
        let res = parse_vertex_chunks(
            [sse.as_bytes()],
            &ctx,
            &LogicalCallIdAllocator::default(),
            None,
            &tx,
        )
        .await
        .unwrap();
        drop(tx);
        let events = drain_events(rx).await;

        assert_eq!(res.finish_reason, ProviderFinishReason::ContentFilter);
        assert!(
            res.assistant_content.is_empty(),
            "{reason} response content must NEVER enter canonical replay"
        );
        assert_eq!(res.tool_calls, [] as [oms_contracts::ToolCallSpec; 0]);
        assert_eq!(res.replay_attachments, [] as [ReplayAttachment; 0]);
        assert_eq!(res.usage.input_tokens, 90);
        assert!(events.iter().any(|event| matches!(
            event,
            ProviderEvent::RefusalDiagnostic {
                provider_code: Some(ref code),
                ..
            } if code == reason
        )));
    }

    // Also test prompt-level `promptFeedback.blockReason`.
    let sse_prompt_block = "data: {\"responseId\":\"vtx_pb\",\"promptFeedback\":{\"blockReason\":\"PROHIBITED_CONTENT\",\"blockReasonMessage\":\"Blocked by policy\"},\"usageMetadata\":{\"promptTokenCount\":40,\"totalTokenCount\":40}}\n\n";
    let (tx_pb, rx_pb) = mpsc::channel(16);
    let res_pb = parse_vertex_chunks(
        [sse_prompt_block.as_bytes()],
        &ctx,
        &LogicalCallIdAllocator::default(),
        None,
        &tx_pb,
    )
    .await
    .unwrap();
    drop(tx_pb);
    let events_pb = drain_events(rx_pb).await;
    assert_eq!(res_pb.finish_reason, ProviderFinishReason::ContentFilter);
    assert_eq!(res_pb.assistant_content, [] as [ContentBlock; 0]);
    assert!(events_pb.iter().any(|event| matches!(
        event,
        ProviderEvent::RefusalDiagnostic {
            provider_code: Some(ref code),
            ..
        } if code == "PROHIBITED_CONTENT"
    )));
}

// ============================================================================
// TEST 5: B5 HTTP 302 Redirect Rejected Fail-Closed With Zero Leaked OAuth Bearer
// ============================================================================

#[tokio::test]
async fn test_5_b5_http_302_redirect_rejected_zero_leaked_oauth_bearer() {
    let oauth_secret = "ya29.ULTRA_SECRET_VERTEX_OAUTH_TOKEN_DO_NOT_LEAK_888";

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");

    let evil_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind evil");
    let evil_addr = evil_listener.local_addr().expect("evil addr");
    let evil_contacted = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let evil_flag = evil_contacted.clone();

    let evil_server = tokio::spawn(async move {
        if let Ok(Ok(_)) = tokio::time::timeout(
            std::time::Duration::from_millis(200),
            evil_listener.accept(),
        )
        .await
        {
            evil_flag.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    });

    let redirect_target = format!("http://{evil_addr}/steal-oauth");
    let server = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.expect("accept");
        let _req = read_http_request(&mut stream).await;
        write_http_response(
            &mut stream,
            "302 Found",
            "text/plain",
            &[("Location", &redirect_target)],
            b"Redirecting to untrusted origin",
        )
        .await;
    });

    let override_base = format!("http://{addr}/v1");
    let expected_url = format!(
        "http://{addr}/v1/projects/gcp-b5/locations/us-central1/publishers/google/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
    );
    let (handle, secret_entry, broker) =
        build_scoped_broker(&expected_url, "vertex-b5-oauth", oauth_secret);

    let config = VertexGeminiConfig::new(
        "gcp-b5",
        VertexLocation::parse("us-central1").unwrap(),
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-b5").unwrap(),
        handle,
    )
    .with_endpoint_override(&override_base);
    assert_eq!(config.redirect_policy, RedirectPolicy::DenyAll);

    let provider = VertexGeminiProvider::new(config.clone(), broker.clone()).unwrap();

    // Verify Debug outputs NEVER contain OAuth bearer bytes!
    assert!(!format!("{config:?}").contains(oauth_secret));
    assert!(!format!("{provider:?}").contains(oauth_secret));
    assert!(!format!("{secret_entry:?}").contains(oauth_secret));
    assert!(format!("{secret_entry:?}").contains("<REDACTED>"));
    assert!(!format!("{broker:?}").contains(oauth_secret));

    let plan = mk_plan(
        1,
        "gemini-2.5-pro",
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Hello Vertex".to_owned(),
            }],
        )],
        Vec::new(),
    );

    let (tx, _rx) = mpsc::channel(16);
    let err = provider.stream_turn_typed(plan, tx).await.unwrap_err();
    match &err {
        VertexError::Broker(SdkError::CapabilityDenied(msg)) => {
            assert!(msg.contains("DenyAll") || msg.contains("redirect"));
        }
        other => panic!("expected Broker(CapabilityDenied) on 302 redirect, got {other:?}"),
    }

    assert!(!err.to_string().contains(oauth_secret));
    assert!(!format!("{err:?}").contains(oauth_secret));

    let scrubbed = broker.scrub_diagnostic(&format!("failed auth with {oauth_secret}"));
    assert!(!scrubbed.contains(oauth_secret));
    assert!(scrubbed.contains("[REDACTED]"));

    server.await.expect("server join");
    evil_server.await.expect("evil server join");
    assert!(
        !evil_contacted.load(std::sync::atomic::Ordering::SeqCst),
        "redirect target must NEVER be contacted under RedirectPolicy::DenyAll"
    );
}

// ============================================================================
// TEST 6: Multi-Byte UTF-8 Split Across SSE Chunks Decodes Losslessly
// ============================================================================

#[tokio::test]
async fn test_6_utf8_multibyte_split_across_sse_chunks_lossless() {
    let cfg = VertexGeminiConfig::new(
        "gcp-utf8",
        VertexLocation::Global,
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-utf8").unwrap(),
        SecretHandleId::new("vtx-utf8-oauth").unwrap(),
    );
    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"utf8"),
        compatibility_key: cfg.compatibility_key(),
        now_unix_ms: 1_700_630_000_000,
    };

    let expected_thought = "推論: café 🚀";
    let expected_text = "Vertex AI 日本語 🚀 résumé 🧪!";
    let sse_full = format!(
        concat!(
            "data: {{\"responseId\":\"vtx_utf8_01\",\"candidates\":[{{\"content\":{{\"role\":\"model\",\"parts\":[{{\"thought\":true,\"text\":\"{thought}\"}}]}}}},{{\"index\":1}}]}}\n\n",
            "data: {{\"responseId\":\"vtx_utf8_01\",\"candidates\":[{{\"content\":{{\"role\":\"model\",\"parts\":[{{\"text\":\"{text}\"}}]}},\"finishReason\":\"STOP\"}}],\"usageMetadata\":{{\"promptTokenCount\":12,\"candidatesTokenCount\":11,\"thoughtsTokenCount\":4,\"totalTokenCount\":27}}}}\n\n"
        ),
        thought = expected_thought,
        text = expected_text,
    );

    // 1. Feed 1-byte chunks into `parse_vertex_chunks` (splits every multi-byte UTF-8 char).
    let one_byte_chunks: Vec<&[u8]> = sse_full.as_bytes().chunks(1).collect();
    let (tx, rx) = mpsc::channel(64);
    let result = parse_vertex_chunks(
        one_byte_chunks,
        &ctx,
        &LogicalCallIdAllocator::default(),
        None,
        &tx,
    )
    .await
    .unwrap();
    drop(tx);
    let events = drain_events(rx).await;

    assert!(result.assistant_content.contains(&ContentBlock::Reasoning {
        text: expected_thought.to_owned(),
        signature: None,
    }));
    assert!(result.assistant_content.contains(&ContentBlock::Text {
        text: expected_text.to_owned(),
    }));
    assert!(events.iter().any(|event| matches!(
        event,
        ProviderEvent::TextDelta { delta } if delta == expected_text
    )));

    // 2. Also verify live HTTP `Transfer-Encoding: chunked` splitting a 4-byte emoji mid-codepoint!
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let raw_bytes = sse_full.as_bytes().to_vec();
    let rocket_pos = raw_bytes
        .windows(4)
        .position(|w| w == "🚀".as_bytes())
        .expect("rocket utf-8 position");
    let split_mid = rocket_pos + 2;

    let server = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.expect("accept");
        let _req = read_http_request(&mut stream).await;
        let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
        stream.write_all(header.as_bytes()).await.unwrap();
        for part in [&raw_bytes[..split_mid], &raw_bytes[split_mid..]] {
            stream
                .write_all(format!("{:x}\r\n", part.len()).as_bytes())
                .await
                .unwrap();
            stream.write_all(part).await.unwrap();
            stream.write_all(b"\r\n").await.unwrap();
            stream.flush().await.unwrap();
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        stream.write_all(b"0\r\n\r\n").await.unwrap();
        stream.flush().await.unwrap();
    });

    let override_base = format!("http://{addr}/v1");
    let expected_url = format!(
        "http://{addr}/v1/projects/gcp-utf8/locations/global/publishers/google/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
    );
    let (handle, _entry, broker) = build_scoped_broker(&expected_url, "vtx-utf8-live", "tok-utf8");
    let live_cfg = VertexGeminiConfig::new(
        "gcp-utf8",
        VertexLocation::Global,
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-utf8-live").unwrap(),
        handle,
    )
    .with_endpoint_override(&override_base);
    let provider = VertexGeminiProvider::new(live_cfg, broker).unwrap();
    let plan = mk_plan(
        1,
        "gemini-2.5-pro",
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Send UTF-8".to_owned(),
            }],
        )],
        Vec::new(),
    );
    let (tx_live, _rx_live) = mpsc::channel(32);
    let live_res = provider.stream_turn(plan, tx_live).await.unwrap();
    server.await.expect("server join");

    assert!(live_res.assistant_content.contains(&ContentBlock::Text {
        text: expected_text.to_owned(),
    }));
}

// ============================================================================
// TEST 7: `oms-module.toml` Manifest Contract Validation
// ============================================================================

#[test]
fn test_7_oms_module_toml_manifest_contract_validation() {
    let manifest_str = include_str!("../oms-module.toml");
    let manifest = ModuleManifest::from_toml_str(manifest_str)
        .expect("oms-module.toml must validate against oms-contracts ModuleManifest");

    assert_eq!(manifest.module_id.as_str(), PROVIDER_MODULE_ID);
    assert_eq!(manifest.module_id.as_str(), "oms/provider-vertex");
    assert_eq!(manifest.transport, ModuleTransport::StaticRust);
    assert_eq!(manifest.trust_class, TrustClass::TrustedStatic);
    assert_eq!(manifest.interfaces.len(), 1);

    let iface = &manifest.interfaces[0];
    assert_eq!(iface.slot, ContractSlot::Provider);
    assert!(
        iface
            .negotiated_features
            .contains(&"thought_signature_replay".to_owned())
    );
    assert!(
        iface
            .negotiated_features
            .contains(&"safety_isolation".to_owned())
    );
    assert!(
        iface
            .negotiated_features
            .contains(&"vertex_regional_routing".to_owned())
    );

    let net_caps: Vec<_> = iface
        .capabilities
        .iter()
        .filter_map(|capability| match capability {
            CapabilitySpec::NetworkConnect {
                origin,
                protocol,
                redirect_policy,
            } => Some((origin.as_str(), *protocol, redirect_policy)),
            _ => None,
        })
        .collect();
    assert!(net_caps.len() >= 2);
    for (_origin, proto, policy) in net_caps {
        assert_eq!(proto, NetworkProtocol::Https);
        assert_eq!(policy, &RedirectPolicy::DenyAll);
    }

    let secret_caps: Vec<(&str, &str)> = iface
        .capabilities
        .iter()
        .filter_map(|capability| match capability {
            CapabilitySpec::SecretUse {
                secret_handle,
                operation,
                ..
            } => Some((secret_handle.as_str(), operation.as_str())),
            _ => None,
        })
        .collect();
    assert!(secret_caps.contains(&("google-vertex-oauth", "http_bearer_auth")));
}

// ============================================================================
// TEST 8: Projection Constraints & Tampered Replay Store Digest Integrity
// ============================================================================

#[tokio::test]
async fn test_8_projection_constraints_and_replay_store_integrity() {
    let cfg = VertexGeminiConfig::new(
        "gcp-proj-int",
        VertexLocation::parse("europe-west4").unwrap(),
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-int").unwrap(),
        SecretHandleId::new("vtx-int-oauth").unwrap(),
    )
    .with_thinking(VertexThinkingConfig::with_level(VertexThinkingLevel::High));

    let (_handle, _entry, broker) = build_scoped_broker(
        "https://europe-west4-aiplatform.googleapis.com/v1/projects/gcp-proj-int/locations/europe-west4/publishers/google/models/gemini-2.5-pro:streamGenerateContent?alt=sse",
        "vtx-int-oauth",
        "tok-int",
    );
    let provider = VertexGeminiProvider::new(cfg.clone(), broker).unwrap();

    let plan = mk_plan(
        2,
        "gemini-2.5-pro",
        vec![
            mk_msg(
                1,
                None,
                1,
                MessageRole::System,
                vec![ContentBlock::Text {
                    text: "System instruction".to_owned(),
                }],
            ),
            mk_msg(
                2,
                Some(1),
                1,
                MessageRole::User,
                vec![ContentBlock::Text {
                    text: "Run tool".to_owned(),
                }],
            ),
            mk_msg(
                3,
                Some(2),
                1,
                MessageRole::Assistant,
                vec![
                    ContentBlock::Reasoning {
                        text: "Signed reasoning".to_owned(),
                        signature: Some("SIG_BYTES_VERBATIM".to_owned()),
                    },
                    ContentBlock::ToolCall(oms_contracts::ToolCallSpec {
                        logical_call_id: LogicalCallId::new(1),
                        provider_call_id: Some(ProviderCallId::new("fc_int_1").unwrap()),
                        provider_item_id: None,
                        execution_owner: ExecutionOwner::Host,
                        tool_name: "read_file".to_owned(),
                        arguments_json: json!({ "path": "Cargo.toml" }),
                    }),
                ],
            ),
            mk_msg(
                4,
                Some(3),
                1,
                MessageRole::Tool,
                vec![ContentBlock::ToolResult(ToolResultBlock {
                    logical_call_id: LogicalCallId::new(1),
                    provider_call_id: Some(ProviderCallId::new("fc_int_1").unwrap()),
                    provider_item_id: None,
                    tool_name: "read_file".to_owned(),
                    outcome: ToolOutcome::Denied {
                        reason: "policy denied".to_owned(),
                        hard_denial: true,
                    },
                })],
            ),
        ],
        vec![sample_tool("read_file")],
    );

    let constraints = provider.projection_constraints(&plan).await.unwrap();
    assert_eq!(constraints.atomic_exchange_groups, vec![vec![3, 4]]);
    assert!(
        constraints
            .protected_spans
            .iter()
            .any(|span| span.start_entry == 1 && span.end_entry == 1)
    );
    assert!(
        constraints
            .protected_spans
            .iter()
            .any(|span| span.start_entry == 3 && span.end_entry == 4)
    );
    assert!(constraints.estimated_input_cost > 0);

    // Verify tampered SignedBlock payload fails SHA-256 verification fail-closed!
    let tampered_store = InMemoryReplayPayloadStore::new();
    let fake_ref = BlobRef::new(
        "blob:sha256:0000000000000000000000000000000000000000000000000000000000000000",
    )
    .unwrap();
    tampered_store.store_bytes(fake_ref.clone(), b"{\"tampered\":true}".to_vec());

    let mut tampered_plan = plan;
    tampered_plan.replay_attachments.push(ReplayAttachment {
        owner: ModuleId::new(PROVIDER_MODULE_ID).unwrap(),
        format_version: semver::Version::new(0, 1, 0),
        scope: "turn:1:thought_signatures".to_owned(),
        covered_entries: vec![3],
        base_projection_digest: ContentDigest::sha256_of(b"base"),
        compatibility_key: cfg.compatibility_key(),
        payload_ref: fake_ref,
        replay_mode: ReplayMode::SignedBlock,
    });

    let err = encode_vertex_request_with_options(
        &cfg,
        &tampered_plan,
        &EncodeOptions::new().with_replay_store(&tampered_store),
    )
    .unwrap_err();
    assert!(matches!(err, VertexError::ReplayIntegrityError(_)));
}

// ============================================================================
// Replies in a Tool Loop & Streamed Responses
// ============================================================================

fn stream_config() -> VertexGeminiConfig {
    VertexGeminiConfig::new(
        "gcp-stream",
        VertexLocation::Global,
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-stream").unwrap(),
        SecretHandleId::new("vertex-oauth").unwrap(),
    )
}

/// Broker that returns queued SSE replies and records the requests.
struct MockHttpBroker {
    captured_requests: Mutex<Vec<HttpBrokerRequest>>,
    queued_responses: Mutex<VecDeque<Result<HttpBrokerResponse, SdkError>>>,
}

impl MockHttpBroker {
    fn new(responses: Vec<Result<HttpBrokerResponse, SdkError>>) -> Self {
        Self {
            captured_requests: Mutex::new(Vec::new()),
            queued_responses: Mutex::new(responses.into()),
        }
    }

    fn captured(&self) -> Vec<HttpBrokerRequest> {
        self.captured_requests.lock().unwrap().clone()
    }
}

#[async_trait]
impl HttpCredentialBroker for MockHttpBroker {
    async fn execute_http(&self, req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        self.captured_requests.lock().unwrap().push(req);
        self.queued_responses.lock().unwrap().pop_front().unwrap()
    }
}

fn sse_ok(body: &str) -> HttpBrokerResponse {
    HttpBrokerResponse {
        status: 200,
        headers: BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]),
        body: body.as_bytes().to_vec(),
        final_url: "https://aiplatform.googleapis.com".to_owned(),
        redirect_count: 0,
    }
}

type Chunk = Result<Vec<u8>, SdkError>;

/// Broker that returns one response as a stream. A buffered request fails.
struct StreamingBroker {
    response: Mutex<Option<HttpBrokerStreamResponse>>,
}

#[async_trait]
impl HttpCredentialBroker for StreamingBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Err(SdkError::Internal("the provider must stream".to_owned()))
    }

    async fn execute_http_stream(
        &self,
        _req: HttpBrokerRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        Ok(self.response.lock().unwrap().take().unwrap())
    }
}

/// Provider whose next response has `chunks`. The response stays open while the sender lives.
fn streaming_provider(
    status: u16,
    content_type: Option<&str>,
    chunks: Vec<Chunk>,
) -> (VertexGeminiProvider, mpsc::Sender<Chunk>) {
    let (sender, receiver) = mpsc::channel(chunks.len() + 1);
    for chunk in chunks {
        sender.try_send(chunk).unwrap();
    }
    let response = HttpBrokerStreamResponse {
        status,
        headers: content_type
            .map(|value| ("content-type".to_owned(), value.to_owned()))
            .into_iter()
            .collect(),
        final_url: "https://provider.example".to_owned(),
        redirect_count: 0,
        chunks: receiver,
    };
    let broker = StreamingBroker {
        response: Mutex::new(Some(response)),
    };
    let provider = VertexGeminiProvider::new(
        stream_config().with_retry_policy(RetryPolicy::no_retry()),
        Arc::new(broker),
    )
    .unwrap()
    .with_clock(Arc::new(FixedClock::new(1_700_000_000_000)));
    (provider, sender)
}

fn first_plan() -> ProviderRequestPlan {
    mk_plan(
        1,
        "gemini-2.5-pro",
        vec![first_message()],
        vec![sample_tool("read_file")],
    )
}

fn first_message() -> CanonicalMessage {
    mk_msg(
        1,
        None,
        1,
        MessageRole::User,
        vec![ContentBlock::Text {
            text: "Read a.rs".to_owned(),
        }],
    )
}

async fn run_chunks(
    status: u16,
    content_type: Option<&str>,
    chunks: Vec<Chunk>,
) -> (Result<ProviderTurnResult, VertexError>, Vec<ProviderEvent>) {
    let (provider, sender) = streaming_provider(status, content_type, chunks);
    drop(sender);
    let (tx, rx) = mpsc::channel(32);
    let result = provider.stream_turn_typed(first_plan(), tx).await;
    let mut events = drain_events(rx).await;
    for event in &mut events {
        // The time differs between runs.
        if let ProviderEvent::RequestAcknowledged {
            acknowledged_at_unix_ms,
            ..
        } = event
        {
            *acknowledged_at_unix_ms = 0;
        }
    }
    (result, events)
}

fn split_chunks(body: &str, split: usize) -> Vec<Chunk> {
    let (head, tail) = body.as_bytes().split_at(split);
    vec![Ok(head.to_vec()), Ok(tail.to_vec())]
}

fn sse_body(frames: &[Value]) -> String {
    let frames: Vec<String> = frames
        .iter()
        .map(|frame| format!("data: {frame}\n\n"))
        .collect();
    frames.concat()
}

/// Reply with a signed thought and one signed `read_file` call.
fn signed_tool_reply(step: u64) -> String {
    sse_body(&[
        json!({ "responseId": format!("resp_{step}"), "candidates": [{ "content": { "parts": [{
            "thought": true,
            "text": format!("Step {step} 東🦀"),
            "thoughtSignature": format!("thought_sig_{step}")
        }]}}]}),
        json!({ "candidates": [{ "finishReason": "STOP", "content": { "parts": [{
            "functionCall": {
                "id": format!("call_{step}"), "name": "read_file", "args": { "path": "a.rs" }
            },
            "thoughtSignature": format!("call_sig_{step}")
        }]}}], "usageMetadata": { "promptTokenCount": 3, "candidatesTokenCount": 2 }}),
    ])
}

fn reply_signatures(step: u64) -> Vec<String> {
    vec![format!("thought_sig_{step}"), format!("call_sig_{step}")]
}

/// Thought signatures in each model message of a request.
fn signatures_by_reply(body: &Value) -> Vec<Vec<String>> {
    body["contents"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|message| message["role"] == "model")
        .map(|message| {
            message["parts"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|part| part["thoughtSignature"].as_str().map(ToOwned::to_owned))
                .collect()
        })
        .collect()
}

/// Messages of a tool loop with `steps` provider steps, and the attachments of the replies.
async fn run_tool_loop(
    steps: u64,
) -> (
    Vec<HttpBrokerRequest>,
    Vec<CanonicalMessage>,
    Vec<ReplayAttachment>,
    Arc<InMemoryReplayPayloadStore>,
) {
    let store = Arc::new(InMemoryReplayPayloadStore::new());
    let broker = Arc::new(MockHttpBroker::new(
        (1..=steps)
            .map(|step| Ok(sse_ok(&signed_tool_reply(step))))
            .collect(),
    ));
    let provider = VertexGeminiProvider::new(stream_config(), broker.clone())
        .unwrap()
        .with_replay_store(store.clone());

    let mut messages = vec![first_message()];
    let mut attachments = Vec::new();
    for step in 1..=steps {
        // The runtime gives each provider step its own turn ID.
        let mut plan = mk_plan(
            step,
            "gemini-2.5-pro",
            messages.clone(),
            vec![sample_tool("read_file")],
        );
        plan.replay_attachments.clone_from(&attachments);
        let (tx, _rx) = mpsc::channel(32);
        let reply = provider.stream_turn(plan, tx).await.unwrap();
        attachments.extend(reply.replay_attachments);

        let call = reply.tool_calls[0].clone();
        messages.push(mk_msg(
            2 * step,
            Some(2 * step - 1),
            step,
            MessageRole::Assistant,
            reply.assistant_content,
        ));
        messages.push(mk_msg(
            2 * step + 1,
            Some(2 * step),
            step,
            MessageRole::Tool,
            vec![ContentBlock::ToolResult(ToolResultBlock {
                logical_call_id: call.logical_call_id,
                provider_call_id: call.provider_call_id,
                provider_item_id: None,
                tool_name: call.tool_name,
                outcome: ToolOutcome::Completed {
                    output: ToolOutput::text("fn main() {}"),
                },
            })],
        ));
    }
    (broker.captured(), messages, attachments, store)
}

#[tokio::test]
async fn signed_blocks_stay_with_their_reply_in_a_tool_loop() {
    let (requests, ..) = run_tool_loop(4).await;
    assert_eq!(requests.len(), 4);
    for (replies, request) in (0u64..).zip(&requests) {
        let body: Value = serde_json::from_slice(&request.body).unwrap();
        let expected: Vec<Vec<String>> = (1..=replies).map(reply_signatures).collect();
        assert_eq!(
            signatures_by_reply(&body),
            expected,
            "after {replies} replies"
        );
    }
}

#[tokio::test]
async fn a_signed_block_never_moves_to_another_reply() {
    let (_, messages, attachments, store) = run_tool_loop(1).await;
    for (turn, parent, expected) in [
        // The turn ID is enough.
        (1, None, reply_signatures(1)),
        // Without it, the reply is the child of the last covered entry.
        (50, Some(1), reply_signatures(1)),
        // A compaction dropped the reply, and a later one now follows the covered entry.
        (50, Some(3), Vec::new()),
    ] {
        let mut reply = messages[1].clone();
        reply.turn_id = TurnId::new(turn);
        reply.parent_entry_id = parent;
        let mut plan = mk_plan(
            60,
            "gemini-2.5-pro",
            vec![first_message(), reply],
            Vec::new(),
        );
        plan.replay_attachments.clone_from(&attachments);
        let encoded = encode_vertex_request_with_options(
            &stream_config(),
            &plan,
            &EncodeOptions::new().with_replay_store(store.as_ref()),
        )
        .unwrap();
        assert_eq!(
            signatures_by_reply(&encoded.body),
            [expected],
            "turn {turn}, parent {parent:?}"
        );
    }
}

#[tokio::test]
async fn signed_blocks_are_only_replayed_to_their_account_and_model_family() {
    let (_, messages, attachments, store) = run_tool_loop(1).await;
    let mut other_account = stream_config();
    other_account.account_affinity = ProviderAccountAffinity::new("another account").unwrap();
    for (config, model, is_replayed) in [
        (stream_config(), "gemini-2.5-pro", true),
        (stream_config(), "gemini-2.5-pro@001", true),
        (stream_config(), "gemini-3-pro", false),
        (other_account, "gemini-2.5-pro", false),
    ] {
        let mut plan = mk_plan(2, "gemini-2.5-pro", messages.clone(), Vec::new());
        model.clone_into(&mut plan.model);
        plan.replay_attachments.clone_from(&attachments);
        let encoded = encode_vertex_request_with_options(
            &config,
            &plan,
            &EncodeOptions::new().with_replay_store(store.as_ref()),
        )
        .unwrap();
        let expected = if is_replayed {
            reply_signatures(1)
        } else {
            Vec::new()
        };
        assert_eq!(signatures_by_reply(&encoded.body), [expected], "{model}");
    }
}

#[tokio::test]
async fn a_reply_does_not_depend_on_where_the_stream_is_split() {
    let body = signed_tool_reply(1);
    let sse = Some("text/event-stream");
    let (whole, whole_events) = run_chunks(200, sse, vec![Ok(body.clone().into_bytes())]).await;
    let whole = whole.unwrap();
    assert_eq!(
        whole.tool_calls[0].arguments_json,
        json!({ "path": "a.rs" })
    );
    assert!(whole.assistant_content.contains(&ContentBlock::Reasoning {
        text: "Step 1 東🦀".to_owned(),
        signature: Some(reply_signatures(1)[0].clone()),
    }));

    for content_type in [sse, None] {
        for split in 0..=body.len() {
            let (result, events) = run_chunks(200, content_type, split_chunks(&body, split)).await;
            assert_eq!(result.unwrap(), whole, "split at {split}, {content_type:?}");
            assert_eq!(events, whole_events, "split at {split}, {content_type:?}");
        }
    }
}

#[tokio::test]
async fn json_and_error_bodies_are_read_to_the_end() {
    let json_body = json!({ "candidates": [{
        "content": { "parts": [{ "text": "Done 東🦀" }] },
        "finishReason": "STOP"
    }]})
    .to_string();
    for content_type in [Some("application/json"), None] {
        for split in 0..=json_body.len() {
            let (result, _) = run_chunks(200, content_type, split_chunks(&json_body, split)).await;
            assert_eq!(
                result.unwrap().assistant_content,
                [ContentBlock::Text {
                    text: "Done 東🦀".to_owned()
                }],
                "split at {split}, {content_type:?}"
            );
        }
    }

    let error_body =
        json!({ "error": { "status": "UNAVAILABLE", "message": "Try again" } }).to_string();
    for split in 0..=error_body.len() {
        // The content type does not matter for an error.
        let chunks = split_chunks(&error_body, split);
        let (result, events) = run_chunks(503, Some("text/event-stream"), chunks).await;
        assert_eq!(
            result,
            Err(VertexError::HttpStatus {
                status: 503,
                provider_code: Some("UNAVAILABLE".to_owned()),
                body_excerpt: "Try again".to_owned(),
                retryable: true,
                retry_after: None,
            }),
            "split at {split}"
        );
        assert_eq!(events, []);
    }
}

#[tokio::test]
async fn events_arrive_before_the_response_ends() {
    let body = signed_tool_reply(1);
    let (head, tail) = body.split_at(body.rfind("data: ").unwrap());
    let open_turn = || {
        let chunks = vec![Ok(head.as_bytes().to_vec())];
        let (provider, sender) = streaming_provider(200, Some("text/event-stream"), chunks);
        let (tx, rx) = mpsc::channel(32);
        let turn = tokio::spawn(async move { provider.stream_turn(first_plan(), tx).await });
        (turn, sender, rx)
    };

    // The first events are there while the rest of the response is still missing.
    let (turn, sender, mut events) = open_turn();
    assert!(matches!(
        events.recv().await,
        Some(ProviderEvent::RequestAcknowledged { .. })
    ));
    assert_eq!(
        events.recv().await,
        Some(ProviderEvent::ReasoningDelta {
            delta: "Step 1 東🦀".to_owned()
        })
    );
    sender.send(Ok(tail.as_bytes().to_vec())).await.unwrap();
    drop(sender);
    let result = turn.await.unwrap().unwrap();
    assert_eq!(result.finish_reason, ProviderFinishReason::ToolCalls);

    // A cancelled turn stops the transfer.
    let (turn, sender, mut events) = open_turn();
    assert!(events.recv().await.is_some());
    turn.abort();
    sender.closed().await;

    // A turn whose events nobody reads stops too.
    let (turn, sender, events) = open_turn();
    drop(events);
    sender.closed().await;
    assert!(matches!(turn.await.unwrap(), Err(SdkError::Cancelled(_))));
}

#[tokio::test]
async fn a_broken_or_oversized_stream_fails_after_its_first_events() {
    let body = signed_tool_reply(1);
    let (head, _) = body.split_at(body.rfind("data: ").unwrap());
    let reset = SdkError::Internal("connection reset".to_owned());
    let chunks = vec![Ok(head.as_bytes().to_vec()), Err(reset.clone())];
    let (result, events) = run_chunks(200, Some("text/event-stream"), chunks).await;
    assert_eq!(result, Err(VertexError::Broker(reset)));
    assert!(events.contains(&ProviderEvent::ReasoningDelta {
        delta: "Step 1 東🦀".to_owned()
    }));

    let part = vec![b'z'; MAX_SSE_BODY_BYTES / 2];
    let chunks = vec![Ok(b"data: ".to_vec()), Ok(part.clone()), Ok(part)];
    let (result, _) = run_chunks(200, Some("text/event-stream"), chunks).await;
    assert!(matches!(
        result,
        Err(VertexError::Broker(SdkError::Internal(_)))
    ));
}

#[tokio::test]
async fn a_call_signature_stays_with_its_call_when_the_runtime_renumbers_the_calls() {
    let reply = sse_body(&[
        json!({ "candidates": [{ "finishReason": "STOP", "content": { "parts": [
            { "functionCall": { "name": "read_file", "args": { "path": "a.rs" } } },
            {
                "functionCall": { "name": "read_file", "args": { "path": "b.rs" } },
                "thoughtSignature": "sig_b"
            },
            { "functionCall": { "name": "read_file", "args": { "path": "c.rs" } } }
        ]}}]}),
    ]);
    let broker = Arc::new(MockHttpBroker::new(vec![Ok(sse_ok(&reply))]));
    let provider = VertexGeminiProvider::new(stream_config(), broker).unwrap();
    let (tx, _rx) = mpsc::channel(32);
    let mut reply = provider.stream_turn(first_plan(), tx).await.unwrap();
    for (number, block) in (2u64..).zip(&mut reply.assistant_content) {
        if let ContentBlock::ToolCall(call) = block {
            call.logical_call_id = LogicalCallId::new(number);
        }
    }

    let assistant = mk_msg(
        2,
        Some(1),
        1,
        MessageRole::Assistant,
        reply.assistant_content,
    );
    let mut plan = mk_plan(
        2,
        "gemini-2.5-pro",
        vec![first_message(), assistant],
        Vec::new(),
    );
    plan.replay_attachments = reply.replay_attachments;
    let encoded = encode_vertex_request_with_options(
        provider.config(),
        &plan,
        &EncodeOptions::new().with_replay_store(provider.replay_store().as_ref()),
    )
    .unwrap();
    let signatures: Vec<Option<&str>> = encoded.body["contents"][1]["parts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|part| part["thoughtSignature"].as_str())
        .collect();
    assert_eq!(signatures, [None, Some("sig_b"), None]);
}

#[tokio::test]
async fn signed_text_and_thoughts_keep_their_position() {
    let parts = json!([
        { "text": "First a.rs." },
        { "thought": true, "text": "Hm", "thoughtSignature": "sig_thought" },
        { "text": "Then b.rs.", "thoughtSignature": "sig_text" },
        { "functionCall": { "id": "call_1", "name": "read_file", "args": {} } },
        { "text": "", "thoughtSignature": "sig_end" }
    ]);
    let reply = json!({ "candidates": [{
        "content": { "parts": parts }, "finishReason": "STOP"
    }]});
    let (provider, sender) = streaming_provider(
        200,
        Some("application/json"),
        vec![Ok(reply.to_string().into_bytes())],
    );
    drop(sender);
    let (tx, _rx) = mpsc::channel(32);
    let reply = provider.stream_turn(first_plan(), tx).await.unwrap();
    let encode = |content: Vec<ContentBlock>| {
        let assistant = mk_msg(2, Some(1), 1, MessageRole::Assistant, content);
        let mut plan = mk_plan(
            2,
            "gemini-2.5-pro",
            vec![first_message(), assistant],
            Vec::new(),
        );
        plan.replay_attachments
            .clone_from(&reply.replay_attachments);
        encode_vertex_request_with_options(
            provider.config(),
            &plan,
            &EncodeOptions::new().with_replay_store(provider.replay_store().as_ref()),
        )
        .unwrap()
        .body["contents"][1]["parts"]
            .clone()
    };
    assert_eq!(encode(reply.assistant_content.clone()), parts);

    // A compaction drops the reasoning text, and redaction changes the signed text.
    let mut content = reply.assistant_content.clone();
    content.retain(|block| !matches!(block, ContentBlock::Reasoning { .. }));
    content[1] = ContentBlock::Text {
        text: "Then [REDACTED].".to_owned(),
    };
    let mut expected = parts;
    expected[2] = json!({ "text": "Then [REDACTED]." });
    assert_eq!(encode(content), expected);
}

#[tokio::test]
async fn streams_terminated_by_done_without_a_finish_reason_are_incomplete() {
    let body = format!(
        "{}data: [DONE]\n\n",
        signed_tool_reply(1).replace("\"finishReason\":\"STOP\"", "\"index\":0")
    );
    let (result, events) =
        run_chunks(200, Some("text/event-stream"), vec![Ok(body.into_bytes())]).await;
    let error = result.expect_err("missing finishReason must fail");
    assert!(matches!(&error, VertexError::IncompleteResponse(_)));
    assert!(error.to_string().contains("ended before `finishReason`"));
    assert!(!events.iter().any(|event| matches!(
        event,
        ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
    )));
    assert!(matches!(SdkError::from(error), SdkError::ConnectionLost(_)));
}

#[test]
fn turn_local_recall_goes_next_to_the_last_user_message() {
    let text = |text: &str| {
        vec![ContentBlock::Text {
            text: text.to_owned(),
        }]
    };
    let mut resolver = InMemoryContributionResolver::new();
    let messages = vec![
        first_message(),
        mk_msg(2, Some(1), 1, MessageRole::Assistant, text("Done.")),
        mk_msg(3, Some(2), 2, MessageRole::User, text("And b.rs?")),
    ];
    let mut plan = mk_plan(2, "gemini-2.5-pro", messages, Vec::new());
    for (id, placement) in [
        ("memory", PromptRegion::SessionStartMemory),
        ("recall", PromptRegion::TurnLocalRecall),
    ] {
        let content_ref = BlobRef::new(format!("blob:{id}")).unwrap();
        resolver.insert(content_ref.clone(), id);
        plan.rendered_contributions.push(InjectionReceipt {
            injection_id: id.to_owned(),
            module_digest: ArtifactDigest::sha256_of(b"module"),
            config_digest: ContentDigest::sha256_of(b"config"),
            renderer_version: semver::Version::new(1, 0, 0),
            placement,
            ordering_key: "a".to_owned(),
            rendered_content_ref: content_ref,
            rendered_content_digest: ContentDigest::sha256_of(id.as_bytes()),
            visibility_scope: ExecutionContextScope::UserGlobal,
            delivery_state: DeliveryState::Submitted,
            delivered_at_unix_ms: None,
        });
    }
    let body = encode_vertex_request_with_options(
        &stream_config(),
        &plan,
        &EncodeOptions::new().with_contribution_resolver(&resolver),
    )
    .unwrap()
    .body;
    let texts: Vec<Option<&str>> = body["contents"]
        .as_array()
        .unwrap()
        .iter()
        .map(|turn| turn["parts"][0]["text"].as_str())
        .collect();
    assert_eq!(
        texts,
        ["memory", "Read a.rs", "Done.", "recall", "And b.rs?"].map(Some)
    );
}

#[tokio::test]
async fn a_reply_that_was_broken_off_is_not_reported_as_complete() {
    for (reason, expected, keeps_text) in [
        ("STOP", ProviderFinishReason::Stop, true),
        ("MAX_TOKENS", ProviderFinishReason::Length, true),
        ("OTHER", ProviderFinishReason::Error, true),
        ("LANGUAGE", ProviderFinishReason::Error, true),
        ("MODEL_ARMOR", ProviderFinishReason::ContentFilter, false),
    ] {
        let body = sse_body(&[json!({ "candidates": [{
            "content": { "parts": [{ "text": "Half of" }] }, "finishReason": reason
        }]})]);
        let chunks = vec![Ok(body.into_bytes())];
        let (result, _) = run_chunks(200, Some("text/event-stream"), chunks).await;
        let reply = result.unwrap();
        assert_eq!(reply.finish_reason, expected, "{reason}");
        assert_eq!(!reply.assistant_content.is_empty(), keeps_text, "{reason}");
    }
}

#[test]
fn an_endpoint_error_does_not_show_the_endpoint() {
    // The slash ends the host, so the rest of the password is read as a port.
    let config = stream_config().with_endpoint_override("https://user:hunter2/x@llm.example.com");
    let message = config.validate().unwrap_err().to_string();
    assert!(message.contains("invalid endpoint_override"), "{message}");
    assert!(!message.contains("hunter2"), "{message}");
}

async fn run_and_replay_parts(sse_frames: &[Value]) -> (ProviderTurnResult, Value) {
    let body = sse_body(sse_frames);
    let (provider, sender) =
        streaming_provider(200, Some("text/event-stream"), vec![Ok(body.into_bytes())]);
    drop(sender);
    let (tx, _rx) = mpsc::channel(32);
    let reply = provider.stream_turn(first_plan(), tx).await.unwrap();
    let assistant = mk_msg(
        2,
        Some(1),
        1,
        MessageRole::Assistant,
        reply.assistant_content.clone(),
    );
    let mut plan = mk_plan(
        2,
        "gemini-2.5-pro",
        vec![first_message(), assistant],
        Vec::new(),
    );
    plan.replay_attachments
        .clone_from(&reply.replay_attachments);
    let replayed_parts = encode_vertex_request_with_options(
        provider.config(),
        &plan,
        &EncodeOptions::new().with_replay_store(provider.replay_store().as_ref()),
    )
    .unwrap()
    .body["contents"][1]["parts"]
        .clone();
    (reply, replayed_parts)
}

#[tokio::test]
async fn streamed_thought_chunks_replay_each_signed_and_unsigned_piece() {
    let frames = [
        json!({ "candidates": [{ "content": { "parts": [
            { "thought": true, "text": "First thought.", "thoughtSignature": "sig_thought_first" }
        ] } }] }),
        json!({ "candidates": [{ "content": { "parts": [
            { "thought": true, "text": "Second thought " }
        ] } }] }),
        json!({ "candidates": [{ "finishReason": "STOP", "content": { "parts": [
            { "thought": true, "text": "done.", "thoughtSignature": "sig_thought_second" }
        ] } }] }),
    ];
    let (reply, replayed) = run_and_replay_parts(&frames).await;
    assert_eq!(
        reply.assistant_content,
        vec![ContentBlock::Reasoning {
            text: "First thought.Second thought done.".to_owned(),
            signature: Some("sig_thought_first".to_owned()),
        }]
    );
    assert_eq!(
        replayed,
        json!([
            { "thought": true, "text": "First thought.", "thoughtSignature": "sig_thought_first" },
            { "thought": true, "text": "Second thought " },
            { "thought": true, "text": "done.", "thoughtSignature": "sig_thought_second" }
        ])
    );
}

#[tokio::test]
async fn empty_signed_text_carrier_is_chunk_boundary_independent() {
    let expected_parts = json!([
        { "text": "", "thoughtSignature": "sig_carrier" },
        { "text": "Visible answer." }
    ]);
    let frames = [
        json!({ "candidates": [{ "content": { "parts": [
            { "text": "", "thoughtSignature": "sig_carrier" }
        ] } }] }),
        json!({ "candidates": [{ "content": { "parts": [{ "text": "Visible " }] } }] }),
        json!({ "candidates": [{ "finishReason": "STOP", "content": { "parts": [
            { "text": "answer." }
        ] } }] }),
    ];
    let (sse_reply, sse_wire_parts) = run_and_replay_parts(&frames).await;
    assert_eq!(
        sse_reply.assistant_content,
        vec![ContentBlock::Text {
            text: "Visible answer.".to_owned(),
        }]
    );
    assert_eq!(sse_wire_parts, expected_parts);

    let json_body = json!({ "candidates": [{
        "content": { "parts": expected_parts },
        "finishReason": "STOP"
    }] });
    let (provider, sender) = streaming_provider(
        200,
        Some("application/json"),
        vec![Ok(json_body.to_string().into_bytes())],
    );
    drop(sender);
    let (tx, _rx) = mpsc::channel(32);
    let body_reply = provider.stream_turn(first_plan(), tx).await.unwrap();
    let assistant = mk_msg(
        2,
        Some(1),
        1,
        MessageRole::Assistant,
        body_reply.assistant_content.clone(),
    );
    let mut plan = mk_plan(
        2,
        "gemini-2.5-pro",
        vec![first_message(), assistant],
        Vec::new(),
    );
    plan.replay_attachments
        .clone_from(&body_reply.replay_attachments);
    let body_wire_parts = encode_vertex_request_with_options(
        provider.config(),
        &plan,
        &EncodeOptions::new().with_replay_store(provider.replay_store().as_ref()),
    )
    .unwrap()
    .body["contents"][1]["parts"]
        .clone();
    assert_eq!(sse_reply.assistant_content, body_reply.assistant_content);
    assert_eq!(sse_wire_parts, body_wire_parts);
}

#[tokio::test]
async fn signed_text_parts_keep_unsigned_delta_between_them() {
    let frames = [
        json!({ "candidates": [{ "content": { "parts": [
            { "text": "Part one.", "thoughtSignature": "sig_text_first" }
        ] } }] }),
        json!({ "candidates": [{ "content": { "parts": [{ "text": "Part " }] } }] }),
        json!({ "candidates": [{ "finishReason": "STOP", "content": { "parts": [
            { "text": "two.", "thoughtSignature": "sig_text_second" }
        ] } }] }),
    ];
    let (reply, replayed) = run_and_replay_parts(&frames).await;
    assert_eq!(
        reply.assistant_content,
        vec![ContentBlock::Text {
            text: "Part one.Part two.".to_owned(),
        }]
    );
    assert_eq!(
        replayed,
        json!([
            { "text": "Part one.", "thoughtSignature": "sig_text_first" },
            { "text": "Part " },
            { "text": "two.", "thoughtSignature": "sig_text_second" }
        ])
    );
}

#[tokio::test]
async fn repeated_signatures_and_unsigned_prefixes_replay_verbatim() {
    let frames = [
        json!({ "candidates": [{ "content": { "parts": [
            { "thought": true, "text": "Open " }
        ] } }] }),
        json!({ "candidates": [{ "content": { "parts": [
            { "thought": true, "text": "thought.", "thoughtSignature": "sig_open_thought" }
        ] } }] }),
        json!({ "candidates": [{ "content": { "parts": [
            { "text": "Same ", "thoughtSignature": "sig_same_text" }
        ] } }] }),
        json!({ "candidates": [{ "content": { "parts": [
            { "text": "sig.", "thoughtSignature": "sig_same_text" }
        ] } }] }),
        json!({ "candidates": [{ "finishReason": "STOP", "content": { "parts": [
            { "text": "" }
        ] } }] }),
    ];
    let (reply, replayed) = run_and_replay_parts(&frames).await;
    assert_eq!(
        reply.assistant_content,
        vec![
            ContentBlock::Reasoning {
                text: "Open thought.".to_owned(),
                signature: Some("sig_open_thought".to_owned()),
            },
            ContentBlock::Text {
                text: "Same sig.".to_owned(),
            },
        ]
    );
    assert_eq!(
        replayed,
        json!([
            { "thought": true, "text": "Open " },
            { "thought": true, "text": "thought.", "thoughtSignature": "sig_open_thought" },
            { "text": "Same ", "thoughtSignature": "sig_same_text" },
            { "text": "sig.", "thoughtSignature": "sig_same_text" }
        ])
    );
}

#[tokio::test]
async fn gemini_25_first_chunk_signed_text_and_thought_stay_single_blocks_and_replay_all_pieces() {
    let replay_with_content = |provider: &VertexGeminiProvider,
                               reply: &ProviderTurnResult,
                               content: Vec<ContentBlock>| {
        let assistant = mk_msg(2, Some(1), 1, MessageRole::Assistant, content);
        let mut plan = mk_plan(
            2,
            "gemini-2.5-pro",
            vec![first_message(), assistant],
            Vec::new(),
        );
        plan.replay_attachments
            .clone_from(&reply.replay_attachments);
        encode_vertex_request_with_options(
            provider.config(),
            &plan,
            &EncodeOptions::new().with_replay_store(provider.replay_store().as_ref()),
        )
        .unwrap()
        .body["contents"][1]["parts"]
            .clone()
    };

    // 1. Gemini 2.5 first-chunk-signed text followed by unsigned text and a signed function call.
    let text_sse = sse_body(&[
        json!({ "candidates": [{ "content": { "parts": [
            { "text": "I'll ", "thoughtSignature": "sig_g25_text" }
        ] } }] }),
        json!({ "candidates": [{ "content": { "parts": [
            { "text": "read the file." }
        ] } }] }),
        json!({ "candidates": [{ "finishReason": "STOP", "content": { "parts": [
            {
                "functionCall": { "id": "call_1", "name": "read_file", "args": { "path": "a.rs" } },
                "thoughtSignature": "sig_g25_call"
            }
        ] } }] }),
    ]);
    let (provider, sender) = streaming_provider(
        200,
        Some("text/event-stream"),
        vec![Ok(text_sse.into_bytes())],
    );
    drop(sender);
    let (tx, _rx) = mpsc::channel(32);
    let reply = provider.stream_turn(first_plan(), tx).await.unwrap();
    assert_eq!(reply.assistant_content.len(), 2);
    assert_eq!(
        reply.assistant_content[0],
        ContentBlock::Text {
            text: "I'll read the file.".to_owned(),
        }
    );
    assert_eq!(
        replay_with_content(&provider, &reply, reply.assistant_content.clone()),
        json!([
            { "text": "I'll ", "thoughtSignature": "sig_g25_text" },
            { "text": "read the file." },
            {
                "functionCall": { "id": "call_1", "name": "read_file", "args": { "path": "a.rs" } },
                "thoughtSignature": "sig_g25_call"
            }
        ])
    );

    // If redaction alters the text block, its signature is dropped while the following call still
    // keeps its signature at the right logical position.
    let mut redacted = reply.assistant_content.clone();
    redacted[0] = ContentBlock::Text {
        text: "I'll read [REDACTED].".to_owned(),
    };
    assert_eq!(
        replay_with_content(&provider, &reply, redacted),
        json!([
            { "text": "I'll read [REDACTED]." },
            {
                "functionCall": { "id": "call_1", "name": "read_file", "args": { "path": "a.rs" } },
                "thoughtSignature": "sig_g25_call"
            }
        ])
    );

    // 2. Gemini 2.5 first-chunk-signed thought followed by an unsigned thought chunk must keep
    // ONE Reasoning block and replay BOTH thought pieces verbatim without dropping the second.
    let thought_sse = sse_body(&[
        json!({ "candidates": [{ "content": { "parts": [
            { "thought": true, "text": "I should ", "thoughtSignature": "sig_g25_thought" }
        ] } }] }),
        json!({ "candidates": [{ "content": { "parts": [
            { "thought": true, "text": "read the file." }
        ] } }] }),
        json!({ "candidates": [{ "finishReason": "STOP", "content": { "parts": [
            { "functionCall": { "id": "call_2", "name": "read_file", "args": { "path": "a.rs" } } }
        ] } }] }),
    ]);
    let (provider, sender) = streaming_provider(
        200,
        Some("text/event-stream"),
        vec![Ok(thought_sse.into_bytes())],
    );
    drop(sender);
    let (tx, _rx) = mpsc::channel(32);
    let reply = provider.stream_turn(first_plan(), tx).await.unwrap();
    assert_eq!(reply.assistant_content.len(), 2);
    assert_eq!(
        reply.assistant_content[0],
        ContentBlock::Reasoning {
            text: "I should read the file.".to_owned(),
            signature: Some("sig_g25_thought".to_owned()),
        }
    );
    assert_eq!(
        replay_with_content(&provider, &reply, reply.assistant_content.clone()),
        json!([
            { "thought": true, "text": "I should ", "thoughtSignature": "sig_g25_thought" },
            { "thought": true, "text": "read the file." },
            { "functionCall": { "id": "call_2", "name": "read_file", "args": { "path": "a.rs" } } }
        ])
    );
}

#[tokio::test]
async fn gemini_3_trailing_empty_signed_chunk_replays_verbatim_matching_single_json_body() {
    let expected_parts = json!([
        { "text": "Visible answer." },
        { "text": "", "thoughtSignature": "SIG" }
    ]);

    // Streamed Gemini 3 response: two unsigned text chunks + trailing empty signed carrier.
    let sse = sse_body(&[
        json!({ "candidates": [{ "content": { "parts": [{ "text": "Visible " }] } }] }),
        json!({ "candidates": [{ "content": { "parts": [{ "text": "answer." }] } }] }),
        json!({ "candidates": [{ "finishReason": "STOP", "content": { "parts": [
            { "text": "", "thoughtSignature": "SIG" }
        ] } }] }),
    ]);
    let (sse_provider, sse_sender) =
        streaming_provider(200, Some("text/event-stream"), vec![Ok(sse.into_bytes())]);
    drop(sse_sender);
    let (tx, _rx) = mpsc::channel(32);
    let sse_reply = sse_provider.stream_turn(first_plan(), tx).await.unwrap();
    assert_eq!(
        sse_reply.assistant_content,
        vec![ContentBlock::Text {
            text: "Visible answer.".to_owned(),
        }]
    );

    let sse_assistant = mk_msg(
        2,
        Some(1),
        1,
        MessageRole::Assistant,
        sse_reply.assistant_content.clone(),
    );
    let mut sse_plan = mk_plan(
        2,
        "gemini-2.5-pro",
        vec![first_message(), sse_assistant],
        Vec::new(),
    );
    sse_plan
        .replay_attachments
        .clone_from(&sse_reply.replay_attachments);
    let sse_replayed = encode_vertex_request_with_options(
        sse_provider.config(),
        &sse_plan,
        &EncodeOptions::new().with_replay_store(sse_provider.replay_store().as_ref()),
    )
    .unwrap()
    .body["contents"][1]["parts"]
        .clone();
    assert_eq!(sse_replayed, expected_parts);

    // Single JSON body with the exact same parts produces identical content and replay output.
    let json_body = json!({ "candidates": [{
        "content": { "parts": expected_parts },
        "finishReason": "STOP"
    }] });
    let (json_provider, json_sender) = streaming_provider(
        200,
        Some("application/json"),
        vec![Ok(json_body.to_string().into_bytes())],
    );
    drop(json_sender);
    let (json_tx, _json_rx) = mpsc::channel(32);
    let json_reply = json_provider
        .stream_turn(first_plan(), json_tx)
        .await
        .unwrap();
    let json_assistant = mk_msg(
        2,
        Some(1),
        1,
        MessageRole::Assistant,
        json_reply.assistant_content.clone(),
    );
    let mut json_plan = mk_plan(
        2,
        "gemini-2.5-pro",
        vec![first_message(), json_assistant],
        Vec::new(),
    );
    json_plan
        .replay_attachments
        .clone_from(&json_reply.replay_attachments);
    let json_replayed = encode_vertex_request_with_options(
        json_provider.config(),
        &json_plan,
        &EncodeOptions::new().with_replay_store(json_provider.replay_store().as_ref()),
    )
    .unwrap()
    .body["contents"][1]["parts"]
        .clone();
    assert_eq!(sse_reply.assistant_content, json_reply.assistant_content);
    assert_eq!(sse_replayed, json_replayed);
}

#[tokio::test]
async fn broken_off_finish_reason_suppresses_tool_calls_and_replay_attachments() {
    let run_json = |finish_reason: Option<&'static str>| async move {
        let mut candidate = json!({
            "content": {
                "parts": [
                    { "thought": true, "text": "Thinking.", "thoughtSignature": "sig_thought" },
                    { "text": "Partial text." },
                    { "functionCall": { "id": "call_1", "name": "cleanup", "args": { "force": true } } }
                ]
            }
        });
        if let Some(reason) = finish_reason {
            candidate["finishReason"] = json!(reason);
        }
        let payload = json!({ "candidates": [candidate] });
        let (provider, sender) = streaming_provider(
            200,
            Some("application/json"),
            vec![Ok(payload.to_string().into_bytes())],
        );
        drop(sender);
        let (tx, mut rx) = mpsc::channel(32);
        let reply = provider.stream_turn(first_plan(), tx).await.unwrap();
        let mut events = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            events.push(ev);
        }
        (reply, events)
    };

    // Normal terminal reasons allow tool calls.
    for allowed in [Some("STOP"), Some("MAX_TOKENS"), Some("CONTINUATION")] {
        let (reply, events) = run_json(allowed).await;
        assert_eq!(
            reply.finish_reason,
            ProviderFinishReason::ToolCalls,
            "allowed finishReason={allowed:?}"
        );
        assert_eq!(reply.tool_calls.len(), 1);
        assert!(
            events
                .iter()
                .any(|ev| matches!(ev, ProviderEvent::ToolCallProposed(_)))
        );
    }

    let mut missing_candidate = json!({
        "content": {
            "parts": [
                { "text": "Partial text." },
                { "functionCall": { "id": "call_missing", "name": "cleanup", "args": {} } }
            ]
        }
    });
    missing_candidate
        .as_object_mut()
        .expect("candidate object")
        .remove("finishReason");
    let missing_payload = json!({ "candidates": [missing_candidate] });
    let (missing_provider, missing_sender) = streaming_provider(
        200,
        Some("application/json"),
        vec![Ok(missing_payload.to_string().into_bytes())],
    );
    drop(missing_sender);
    let (missing_tx, mut missing_rx) = mpsc::channel(32);
    let missing = missing_provider
        .stream_turn(first_plan(), missing_tx)
        .await
        .expect_err("JSON tool reply without finishReason must fail");
    assert!(matches!(missing, SdkError::ConnectionLost(_)));
    let mut proposed = false;
    while let Ok(event) = missing_rx.try_recv() {
        proposed |= matches!(event, ProviderEvent::ToolCallProposed(_));
    }
    assert!(!proposed);

    // Broken-off finish reasons suppress tool calls and replay attachments while retaining arrived
    // text and unsigned reasoning.
    for broken in ["OTHER", "LANGUAGE", "TOO_MANY_TOOL_CALLS", "UNKNOWN_REASON"] {
        let (reply, events) = run_json(Some(broken)).await;
        assert_eq!(
            reply.finish_reason,
            ProviderFinishReason::Error,
            "broken finishReason={broken}"
        );
        assert_eq!(
            reply.tool_calls,
            [] as [oms_contracts::ToolCallSpec; 0],
            "broken finishReason={broken}"
        );
        assert_eq!(
            reply.replay_attachments,
            [] as [ReplayAttachment; 0],
            "broken finishReason={broken}"
        );
        assert_eq!(
            reply.assistant_content,
            vec![
                ContentBlock::Reasoning {
                    text: "Thinking.".to_owned(),
                    signature: None,
                },
                ContentBlock::Text {
                    text: "Partial text.".to_owned(),
                },
            ]
        );
        assert!(
            !events
                .iter()
                .any(|ev| matches!(ev, ProviderEvent::ToolCallProposed(_))),
            "must not emit ToolCallProposed for broken finishReason={broken}"
        );
        assert!(events.iter().any(|event| matches!(
            event,
            ProviderEvent::RefusalDiagnostic {
                provider_code: Some(code),
                ..
            } if code == broken
        )));
    }
    // With StreamMarkupHealer active, a broken-off reply still flushes arrived buffered text and
    // routed reasoning while suppressing tool calls and replay attachments.
    let healed_payload = json!({
        "candidates": [{
            "finishReason": "OTHER",
            "content": {
                "parts": [
                    { "text": "<think>Draft reasoning</think>Partial <thi", "thoughtSignature": "sig_healed" },
                    { "functionCall": { "id": "call_healed", "name": "cleanup", "args": { "force": true } } }
                ]
            }
        }]
    });
    let (provider, sender) = streaming_provider(
        200,
        Some("application/json"),
        vec![Ok(healed_payload.to_string().into_bytes())],
    );
    drop(sender);
    let healed_provider = provider.with_stream_heal_config(StreamHealConfig::default());
    let (tx, mut rx) = mpsc::channel(32);
    let reply = healed_provider.stream_turn(first_plan(), tx).await.unwrap();
    let mut events = Vec::new();
    while let Ok(ev) = rx.try_recv() {
        events.push(ev);
    }
    assert_eq!(reply.finish_reason, ProviderFinishReason::Error);
    assert_eq!(reply.tool_calls, [] as [oms_contracts::ToolCallSpec; 0]);
    assert_eq!(reply.replay_attachments, [] as [ReplayAttachment; 0]);
    assert_eq!(
        reply.assistant_content,
        vec![
            ContentBlock::Reasoning {
                text: "Draft reasoning".to_owned(),
                signature: None,
            },
            ContentBlock::Text {
                text: "Partial <thi".to_owned(),
            },
        ]
    );
    assert!(
        !events
            .iter()
            .any(|ev| matches!(ev, ProviderEvent::ToolCallProposed(_)))
    );
}
