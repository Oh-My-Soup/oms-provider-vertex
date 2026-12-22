//! Comprehensive integration & security test suite for `oms-provider-vertex`
//! (RFC-0001 v5 §§4.3, 4.4 Slot 1, R9–R11, R19, B4, B5).

#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    fmt::Write as _,
    sync::{Arc, Mutex},
};

use oms_contracts::{
    ApprovalSeverity, AttemptId, AuthorizationDomain, BlobRef, BranchId, CanonicalMessage,
    CapabilitySpec, ContentBlock, ContentDigest, ContractSlot, ExecutionOwner, LogicalCallId,
    MessageRole, ModuleId, ModuleManifest, ModuleTransport, MountMode, NetworkProtocol,
    ProviderAccountAffinity, ProviderCallId, ProviderEvent, ProviderFinishReason,
    ProviderRequestPlan, RedirectPolicy, ReplayAttachment, ReplayCompatibilityKey, ReplayMode,
    RunId, SchedulingClass, SecretHandleId, SessionId, SpeculationClass, ToolDescriptor,
    ToolOutcome, ToolOutput, ToolResultBlock, TrustClass, TurnId,
};
use oms_provider_vertex::{
    EncodeOptions, FixedClock, GOOGLE_VERTEX_API_FAMILY, InMemoryReplayPayloadStore,
    LogicalCallIdAllocator, MalformedCorrelationKind, PROVIDER_ID, PROVIDER_MODULE_ID,
    ParseContext, ReplayPayloadStore, VertexError, VertexGeminiConfig, VertexGeminiProvider,
    VertexLocation, VertexSafetySetting, VertexServiceTier, VertexThinkingConfig,
    VertexThinkingLevel, encode_vertex_request_with_options, is_sse_response, parse_vertex_chunks,
    resolve_vertex_endpoint,
};
use oms_sdk::{Provider, SdkError};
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
        .with_redactor(redactor);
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
) -> (
    Result<oms_contracts::ProviderTurnResult, VertexError>,
    Vec<ProviderEvent>,
) {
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
    let VertexError::ProviderResponseFailed { code, message } = err else {
        panic!("expected ProviderResponseFailed, got {err:?}");
    };
    assert_eq!(code.as_deref(), Some("INTERNAL [REDACTED]"));
    assert!(message.starts_with("bad token [REDACTED] y"), "{message}");
    assert!(message.len() <= 515);

    // Prompt block text.
    let chunk = json!({ "promptFeedback": {
        "blockReason": "OTHER",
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
        assert_eq!(
            req.headers
                .get("x-vertex-ai-llm-shared-request-type")
                .map(String::as_str),
            Some("priority")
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
    assert_eq!(model_parts[0]["text"], "Analyzing workspace structure.");
    assert_eq!(model_parts[0]["thoughtSignature"], thought_sig);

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
