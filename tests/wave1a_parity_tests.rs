//! Behavior-named Wave 1A regression tests for `oms-provider-vertex`:
//! - Pre-delta transient HTTP retries (`408`/`424`/`429`/`500`/`502`/`503`/`504`/`529`) +
//!   `Retry-After` handling + `ScopedHttpCredentialBroker` & `RedirectPolicy::DenyAll` preservation
//! - Non-retry invariant once any observable assistant delta has crossed downstream (`R9`, `R13`)
//! - Benign empty-completion retries via `evaluate_empty_completion_retry`
//! - Native multimodal Vertex `inlineData` encoding for `ContentBlock::ImageRef` + fail-closed
//!   MIME allowlist, size-cap, SHA-256 digest, and missing-resolver rejections
//! - Wave 0 `ModelRequestOptions` (`SamplingParams`, `ServiceTier`, `CacheRetention`) via
//!   `Provider::stream_turn_with_options`

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, VecDeque},
    fmt::Write as _,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    AttemptId, AuthorizationDomain, BlobRef, BranchId, CacheRetention, CanonicalMessage,
    ContentBlock, ContentDigest, ExecutionOwner, HttpBrokerRequest, HttpBrokerResponse,
    LogicalCallId, MessageRole, ModelRequestOptions, ModelRole, ProviderAccountAffinity,
    ProviderCallId, ProviderEvent, ProviderFinishReason, ProviderRequestPlan, RedirectPolicy,
    RunId, SamplingParams, SecretHandleId, ServiceTier, SessionId, ToolCallSpec, ToolOutcome,
    ToolOutput, ToolResultBlock, TurnId,
};
use oms_provider_support::encode_base64;
use oms_provider_vertex::{
    EncodeOptions, FixedClock, ImageEncodeError, InMemoryImagePayloadResolver,
    MAX_INLINE_IMAGE_BYTES, RetryPolicy, VertexError, VertexGeminiConfig, VertexGeminiProvider,
    VertexLocation, VertexServiceTier, VertexThinkingConfig, encode_vertex_request_with_options,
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
        let read_bytes = stream.read(&mut tmp).await.expect("read HTTP request");
        if read_bytes == 0 {
            break buf.len();
        }
        buf.extend_from_slice(&tmp[..read_bytes]);
        if let Some(pos) = buf.windows(4).position(|window| window == b"\r\n\r\n") {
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

    let already_read = buf.len().saturating_sub(header_end);
    let mut body = buf[header_end..].to_vec();
    if content_length > already_read {
        let remaining = content_length - already_read;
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
        write!(head, "{name}: {value}\r\n").expect("format response header");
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
) -> (SecretHandleId, Arc<ScopedHttpCredentialBroker>) {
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
    broker.register_secret(entry).expect("register secret");

    (handle, Arc::new(broker))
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
        created_at_unix_ms: 1_700_700_000_000 + entry_id,
        injection_receipts: Vec::new(),
    }
}

fn mk_plan(turn_id: u64, messages: Vec<CanonicalMessage>) -> ProviderRequestPlan {
    ProviderRequestPlan {
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        run_id: RunId::initial(),
        turn_id: TurnId::new(turn_id),
        attempt_id: AttemptId::initial(),
        model: "gemini-2.5-pro".to_owned(),
        messages,
        tools: Vec::new(),
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: None,
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("domain-vertex-wave1a").unwrap(),
        plan_digest: ContentDigest::sha256_of(format!("vertex-wave1a-{turn_id}").as_bytes()),
    }
}

fn user_text_plan(text: &str) -> ProviderRequestPlan {
    mk_plan(
        1,
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: text.to_owned(),
            }],
        )],
    )
}

fn sse_text_reply(response_id: &str, text: &str) -> String {
    let chunk = json!({
        "responseId": response_id,
        "candidates": [{
            "content": { "role": "model", "parts": [{ "text": text }] },
            "finishReason": "STOP"
        }],
        "usageMetadata": {
            "promptTokenCount": 18,
            "candidatesTokenCount": 6,
            "totalTokenCount": 24
        }
    });
    format!("data: {chunk}\n\n")
}

fn sse_empty_stop_reply(response_id: &str) -> String {
    let chunk = json!({
        "responseId": response_id,
        "candidates": [{
            "content": { "role": "model", "parts": [] },
            "finishReason": "STOP"
        }],
        "usageMetadata": {
            "promptTokenCount": 14,
            "candidatesTokenCount": 0,
            "totalTokenCount": 14
        }
    });
    format!("data: {chunk}\n\n")
}

async fn drain_events(mut rx: mpsc::Receiver<ProviderEvent>) -> Vec<ProviderEvent> {
    let mut events = Vec::new();
    while let Some(ev) = rx.recv().await {
        events.push(ev);
    }
    events
}

struct QueuedHttpBroker {
    attempts: AtomicUsize,
    responses: Mutex<VecDeque<Result<HttpBrokerResponse, SdkError>>>,
}

impl QueuedHttpBroker {
    fn new(responses: Vec<Result<HttpBrokerResponse, SdkError>>) -> Self {
        Self {
            attempts: AtomicUsize::new(0),
            responses: Mutex::new(responses.into()),
        }
    }

    fn attempts(&self) -> usize {
        self.attempts.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl HttpCredentialBroker for QueuedHttpBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        self.attempts.fetch_add(1, Ordering::SeqCst);
        self.responses
            .lock()
            .unwrap()
            .pop_front()
            .expect("queued mock response")
    }
}

type StreamChunk = Result<Vec<u8>, SdkError>;

struct ScriptedStream {
    status: u16,
    headers: BTreeMap<String, String>,
    chunks: Vec<StreamChunk>,
}

struct QueuedStreamBroker {
    attempts: AtomicUsize,
    streams: Mutex<VecDeque<ScriptedStream>>,
}

impl QueuedStreamBroker {
    fn new(streams: Vec<ScriptedStream>) -> Self {
        Self {
            attempts: AtomicUsize::new(0),
            streams: Mutex::new(streams.into()),
        }
    }

    fn attempts(&self) -> usize {
        self.attempts.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl HttpCredentialBroker for QueuedStreamBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Err(SdkError::Internal("expected streaming path".to_owned()))
    }

    async fn execute_http_stream(
        &self,
        _req: HttpBrokerRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        self.attempts.fetch_add(1, Ordering::SeqCst);
        let scripted = self
            .streams
            .lock()
            .unwrap()
            .pop_front()
            .expect("queued stream response");
        let (tx, rx) = mpsc::channel(scripted.chunks.len().max(1));
        for chunk in scripted.chunks {
            tx.try_send(chunk).expect("enqueue stream chunk");
        }
        Ok(HttpBrokerStreamResponse {
            status: scripted.status,
            headers: scripted.headers,
            final_url: "https://aiplatform.googleapis.com".to_owned(),
            redirect_count: 0,
            chunks: rx,
        })
    }
}

struct ScriptedHttpReply {
    status_line: &'static str,
    content_type: &'static str,
    extra_headers: Vec<(&'static str, &'static str)>,
    body: Vec<u8>,
}

fn mock_config() -> VertexGeminiConfig {
    VertexGeminiConfig::new(
        "gcp-wave1a-proj",
        VertexLocation::Global,
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-wave1a").unwrap(),
        SecretHandleId::new("vertex-wave1a-oauth").unwrap(),
    )
}

// ============================================================================
// 1. Pre-Delta Transient HTTP Retry & Retry-After Handling Against Mock Server
// ============================================================================

#[tokio::test]
async fn pre_delta_transient_http_statuses_retry_with_retry_after_and_scoped_broker() {
    let oauth_token = "ya29.VERTEX_RETRY_BEARER_SECRET_VALUE";
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let captured = Arc::new(Mutex::new(Vec::<CapturedHttpRequest>::new()));
    let captured_srv = captured.clone();

    let ok_sse = sse_text_reply("vtx_recovered", "Recovered after 429, 529, and 503.");

    let server = tokio::spawn(async move {
        let scripted = vec![
            ScriptedHttpReply {
                status_line: "429 Too Many Requests",
                content_type: "application/json",
                extra_headers: vec![("Retry-After", "0.02")],
                body: json!({ "error": { "status": "RESOURCE_EXHAUSTED", "message": "Rate limited" } })
                    .to_string()
                    .into_bytes(),
            },
            ScriptedHttpReply {
                status_line: "529 Overloaded",
                content_type: "application/json",
                extra_headers: vec![("retry-after-ms", "15")],
                body: json!({ "error": { "status": "OVERLOADED", "message": "Temporarily overloaded" } })
                    .to_string()
                    .into_bytes(),
            },
            ScriptedHttpReply {
                status_line: "503 Service Unavailable",
                content_type: "application/json",
                extra_headers: vec![],
                body: json!({ "error": { "status": "UNAVAILABLE", "message": "Backend unavailable" } })
                    .to_string()
                    .into_bytes(),
            },
            ScriptedHttpReply {
                status_line: "200 OK",
                content_type: "text/event-stream; charset=utf-8",
                extra_headers: vec![],
                body: ok_sse.into_bytes(),
            },
        ];

        for reply in scripted {
            let (mut stream, _) = listener.accept().await.expect("accept");
            let req = read_http_request(&mut stream).await;
            captured_srv.lock().unwrap().push(req);
            write_http_response(
                &mut stream,
                reply.status_line,
                reply.content_type,
                &reply.extra_headers,
                &reply.body,
            )
            .await;
        }
    });

    let override_base = format!("http://{addr}/v1");
    let expected_url = format!(
        "http://{addr}/v1/projects/gcp-retry/locations/us-central1/publishers/google/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
    );
    let (handle, broker) = build_scoped_broker(&expected_url, "vertex-retry-oauth", oauth_token);

    let policy = RetryPolicy::default()
        .with_max_attempts(4)
        .with_base_delay(Duration::from_millis(5))
        .with_max_delay(Duration::from_millis(200))
        .with_max_total_wait(Duration::from_secs(5));

    let config = VertexGeminiConfig::new(
        "gcp-retry",
        VertexLocation::parse("us-central1").unwrap(),
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-retry").unwrap(),
        handle,
    )
    .with_endpoint_override(&override_base)
    .with_retry_policy(policy);

    assert_eq!(config.redirect_policy, RedirectPolicy::DenyAll);
    let provider = VertexGeminiProvider::new(config, broker)
        .unwrap()
        .with_clock(Arc::new(FixedClock::new(1_700_700_000_000)));
    assert_eq!(provider.retry_policy(), policy);

    let (tx, rx) = mpsc::channel(32);
    let result = provider
        .stream_turn_typed(user_text_plan("Retry test"), tx)
        .await
        .expect("turn should recover on attempt 4");
    let events = drain_events(rx).await;

    server.await.expect("server join");

    assert_eq!(result.response_id.as_deref(), Some("vtx_recovered"));
    assert_eq!(
        result.assistant_content,
        vec![ContentBlock::Text {
            text: "Recovered after 429, 529, and 503.".to_owned(),
        }]
    );

    let reqs = captured.lock().unwrap();
    assert_eq!(reqs.len(), 4);
    for req in reqs.iter() {
        assert_eq!(
            req.request_line,
            "POST /v1/projects/gcp-retry/locations/us-central1/publishers/google/models/gemini-2.5-pro:streamGenerateContent?alt=sse HTTP/1.1"
        );
        assert_eq!(
            req.headers.get("authorization").map(String::as_str),
            Some(format!("Bearer {oauth_token}").as_str())
        );
    }

    // Failed pre-delta attempts must emit zero duplicate RequestAcknowledged or Completed events.
    let ack_count = events
        .iter()
        .filter(|ev| matches!(ev, ProviderEvent::RequestAcknowledged { .. }))
        .count();
    let completed_count = events
        .iter()
        .filter(|ev| matches!(ev, ProviderEvent::Completed(_)))
        .count();
    assert_eq!(ack_count, 1);
    assert_eq!(completed_count, 1);
}

#[tokio::test]
async fn all_supported_transient_http_codes_retry_while_non_retryable_codes_fail_immediately() {
    let fast_policy = RetryPolicy::default()
        .with_max_attempts(3)
        .with_base_delay(Duration::from_millis(1))
        .with_max_delay(Duration::from_millis(5))
        .with_max_total_wait(Duration::from_secs(1));

    for status in [408u16, 424, 429, 500, 502, 503, 504, 529] {
        let broker = Arc::new(QueuedHttpBroker::new(vec![
            Ok(HttpBrokerResponse {
                status,
                headers: BTreeMap::new(),
                body: json!({ "error": { "status": "TRANSIENT", "message": "try again" } })
                    .to_string()
                    .into_bytes(),
                final_url: "https://aiplatform.googleapis.com".to_owned(),
                redirect_count: 0,
            }),
            Ok(HttpBrokerResponse {
                status: 200,
                headers: BTreeMap::from([(
                    "content-type".to_owned(),
                    "text/event-stream".to_owned(),
                )]),
                body: sse_text_reply("resp_ok", "ok").into_bytes(),
                final_url: "https://aiplatform.googleapis.com".to_owned(),
                redirect_count: 0,
            }),
        ]));
        let provider = VertexGeminiProvider::new(mock_config(), broker.clone())
            .unwrap()
            .with_retry_policy(fast_policy);
        let (tx, _rx) = mpsc::channel(16);
        let res = provider
            .stream_turn_typed(user_text_plan("ping"), tx)
            .await
            .unwrap_or_else(|err| panic!("status {status} should have retried: {err:?}"));
        assert_eq!(res.response_id.as_deref(), Some("resp_ok"));
        assert_eq!(
            broker.attempts(),
            2,
            "expected 2 attempts for status {status}"
        );
    }

    // Non-retryable statuses, `x-should-retry: false`, and zero-quota 429 fail after 1 attempt.
    for (status, headers) in [
        (400u16, BTreeMap::new()),
        (401, BTreeMap::new()),
        (403, BTreeMap::new()),
        (404, BTreeMap::new()),
        (
            503,
            BTreeMap::from([("x-should-retry".to_owned(), "false".to_owned())]),
        ),
        (
            429,
            BTreeMap::from([
                ("x-ratelimit-limit-requests".to_owned(), "0".to_owned()),
                ("retry-after".to_owned(), "1".to_owned()),
            ]),
        ),
    ] {
        let broker = Arc::new(QueuedHttpBroker::new(vec![Ok(HttpBrokerResponse {
            status,
            headers,
            body: json!({ "error": { "status": "TERMINAL", "message": "stop" } })
                .to_string()
                .into_bytes(),
            final_url: "https://aiplatform.googleapis.com".to_owned(),
            redirect_count: 0,
        })]));
        let provider = VertexGeminiProvider::new(mock_config(), broker.clone())
            .unwrap()
            .with_retry_policy(fast_policy);
        let (tx, _rx) = mpsc::channel(16);
        let err = provider
            .stream_turn_typed(user_text_plan("ping"), tx)
            .await
            .unwrap_err();
        assert!(matches!(err, VertexError::HttpStatus { status: code, .. } if code == status));
        assert_eq!(
            broker.attempts(),
            1,
            "non-retryable status {status} must not retry"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn retry_after_delta_seconds_and_http_date_govern_backoff_deterministically() {
    // 2015-10-21T07:28:00 GMT in Unix ms.
    let now_unix_ms = 1_445_412_480_000u64;
    let clock = Arc::new(FixedClock::new(now_unix_ms));

    let broker = Arc::new(QueuedHttpBroker::new(vec![
        Ok(HttpBrokerResponse {
            status: 429,
            headers: BTreeMap::from([("Retry-After".to_owned(), "4".to_owned())]),
            body: b"rate limited".to_vec(),
            final_url: "https://aiplatform.googleapis.com".to_owned(),
            redirect_count: 0,
        }),
        Ok(HttpBrokerResponse {
            status: 529,
            headers: BTreeMap::from([(
                "Retry-After".to_owned(),
                "Wed, 21 Oct 2015 07:28:06 GMT".to_owned(),
            )]),
            body: b"overloaded".to_vec(),
            final_url: "https://aiplatform.googleapis.com".to_owned(),
            redirect_count: 0,
        }),
        Ok(HttpBrokerResponse {
            status: 200,
            headers: BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]),
            body: sse_text_reply("vtx_after_wait", "done").into_bytes(),
            final_url: "https://aiplatform.googleapis.com".to_owned(),
            redirect_count: 0,
        }),
    ]));

    let policy = RetryPolicy::default()
        .with_max_attempts(4)
        .with_base_delay(Duration::from_millis(200))
        .with_max_delay(Duration::from_secs(30))
        .with_max_total_wait(Duration::from_secs(60));

    let provider = VertexGeminiProvider::new(mock_config(), broker.clone())
        .unwrap()
        .with_clock(clock)
        .with_retry_policy(policy);

    let start = tokio::time::Instant::now();
    let (tx, _rx) = mpsc::channel(16);
    let result = provider
        .stream_turn_typed(user_text_plan("wait for retry-after"), tx)
        .await
        .expect("should succeed after honoring Retry-After");
    let elapsed = start.elapsed();

    assert_eq!(result.response_id.as_deref(), Some("vtx_after_wait"));
    assert_eq!(broker.attempts(), 3);
    assert_eq!(elapsed, Duration::from_secs(10));
}

#[tokio::test]
async fn pre_delta_retry_preserves_deny_all_redirect_policy_and_never_retries_redirect_denial() {
    let oauth_secret = "ya29.VERTEX_REDIRECT_RETRY_SECRET_999";
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");

    let evil_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind evil");
    let evil_addr = evil_listener.local_addr().expect("evil addr");
    let evil_contacted = Arc::new(AtomicBool::new(false));
    let evil_flag = evil_contacted.clone();

    let evil_server = tokio::spawn(async move {
        if let Ok(Ok(_)) =
            tokio::time::timeout(Duration::from_millis(150), evil_listener.accept()).await
        {
            evil_flag.store(true, Ordering::SeqCst);
        }
    });

    let redirect_target = format!("http://{evil_addr}/steal");
    let request_count = Arc::new(AtomicUsize::new(0));
    let request_count_srv = request_count.clone();

    let server = tokio::spawn(async move {
        // Attempt 1: retryable 429; Attempt 2: 302 redirect (must halt immediately, no attempt 3).
        for attempt in 1..=2 {
            let (mut stream, _) = listener.accept().await.expect("accept");
            let _req = read_http_request(&mut stream).await;
            request_count_srv.fetch_add(1, Ordering::SeqCst);
            if attempt == 1 {
                write_http_response(
                    &mut stream,
                    "429 Too Many Requests",
                    "application/json",
                    &[("retry-after-ms", "5")],
                    b"{}",
                )
                .await;
            } else {
                write_http_response(
                    &mut stream,
                    "302 Found",
                    "text/plain",
                    &[("Location", &redirect_target)],
                    b"redirecting",
                )
                .await;
            }
        }
    });

    let override_base = format!("http://{addr}/v1");
    let expected_url = format!(
        "http://{addr}/v1/projects/gcp-redir/locations/global/publishers/google/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
    );
    let (handle, broker) = build_scoped_broker(&expected_url, "vertex-redir-oauth", oauth_secret);

    let config = VertexGeminiConfig::new(
        "gcp-redir",
        VertexLocation::Global,
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-redir").unwrap(),
        handle,
    )
    .with_endpoint_override(&override_base)
    .with_retry_policy(
        RetryPolicy::default()
            .with_max_attempts(4)
            .with_base_delay(Duration::from_millis(5)),
    );
    assert_eq!(config.redirect_policy, RedirectPolicy::DenyAll);

    let provider = VertexGeminiProvider::new(config, broker).unwrap();
    let (tx, _rx) = mpsc::channel(16);
    let err = provider
        .stream_turn_typed(user_text_plan("check redirect"), tx)
        .await
        .unwrap_err();

    server.await.expect("server join");
    evil_server.await.expect("evil server join");

    assert!(matches!(
        err,
        VertexError::Broker(SdkError::CapabilityDenied(_))
    ));
    assert!(!err.to_string().contains(oauth_secret));
    assert_eq!(request_count.load(Ordering::SeqCst), 2);
    assert!(
        !evil_contacted.load(Ordering::SeqCst),
        "redirect target must never be contacted on any retry attempt"
    );
}

// ============================================================================
// 2. Non-Retry Invariant Once Any Observable Assistant Delta Is Emitted (R9/R13)
// ============================================================================

#[tokio::test]
async fn mid_stream_failure_after_assistant_delta_is_never_retried() {
    let sse_headers = BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]);
    let first_chunk = format!(
        "data: {}\n\n",
        json!({
            "responseId": "vtx_partial",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "Partial answer " }] }
            }]
        })
    );

    let broker = Arc::new(QueuedStreamBroker::new(vec![
        ScriptedStream {
            status: 200,
            headers: sse_headers.clone(),
            chunks: vec![
                Ok(first_chunk.into_bytes()),
                Err(SdkError::connection_lost("peer reset mid-stream")),
            ],
        },
        ScriptedStream {
            status: 200,
            headers: sse_headers,
            chunks: vec![Ok(
                sse_text_reply("vtx_should_not_run", "duplicate").into_bytes()
            )],
        },
    ]));

    let provider = VertexGeminiProvider::new(mock_config(), broker.clone())
        .unwrap()
        .with_retry_policy(
            RetryPolicy::default()
                .with_max_attempts(4)
                .with_base_delay(Duration::from_millis(1)),
        );

    let (tx, rx) = mpsc::channel(32);
    let err = provider
        .stream_turn_typed(user_text_plan("stream then fail"), tx)
        .await
        .unwrap_err();
    let events = drain_events(rx).await;

    assert!(matches!(
        err,
        VertexError::Broker(SdkError::ConnectionLost(_))
    ));
    assert_eq!(
        broker.attempts(),
        1,
        "provider MUST NOT retry once any assistant delta has been emitted"
    );
    assert!(events.iter().any(|ev| matches!(
        ev,
        ProviderEvent::TextDelta { delta } if delta == "Partial answer "
    )));
    assert!(
        !events
            .iter()
            .any(|ev| matches!(ev, ProviderEvent::Completed(_)))
    );
}

#[tokio::test]
async fn pre_delta_connection_reset_before_any_output_retries_without_duplicate_ack() {
    let sse_headers = BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]);
    let metadata_only_chunk = format!(
        "data: {}\n\n",
        json!({ "responseId": "vtx_dropped_early", "candidates": [] })
    );

    let broker = Arc::new(QueuedStreamBroker::new(vec![
        ScriptedStream {
            status: 200,
            headers: sse_headers.clone(),
            chunks: vec![
                Ok(metadata_only_chunk.into_bytes()),
                Err(SdkError::connection_lost("reset before first delta")),
            ],
        },
        ScriptedStream {
            status: 200,
            headers: sse_headers,
            chunks: vec![Ok(
                sse_text_reply("vtx_clean_retry", "Clean response").into_bytes()
            )],
        },
    ]));

    let provider = VertexGeminiProvider::new(mock_config(), broker.clone())
        .unwrap()
        .with_retry_policy(
            RetryPolicy::default()
                .with_max_attempts(3)
                .with_base_delay(Duration::from_millis(1)),
        );

    let (tx, rx) = mpsc::channel(32);
    let result = provider
        .stream_turn_typed(user_text_plan("pre-delta reset"), tx)
        .await
        .expect("pre-delta reset should recover cleanly");
    let events = drain_events(rx).await;

    assert_eq!(broker.attempts(), 2);
    assert_eq!(result.response_id.as_deref(), Some("vtx_clean_retry"));
    assert_eq!(
        events
            .iter()
            .filter(|ev| matches!(ev, ProviderEvent::RequestAcknowledged { .. }))
            .count(),
        1
    );
}

// ============================================================================
// 3. Benign Empty-Completion Retry via evaluate_empty_completion_retry
// ============================================================================

#[tokio::test]
async fn benign_empty_completion_retries_and_falls_back_cleanly_when_budget_exhausted() {
    let fast_policy = RetryPolicy::default()
        .with_max_attempts(2)
        .with_base_delay(Duration::from_millis(1))
        .with_max_delay(Duration::from_millis(10))
        .with_max_total_wait(Duration::from_secs(1))
        .with_empty_completion_retries(2);

    let sse_headers = BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]);

    // Recovery after a benign empty STOP completion.
    let recovering_broker = Arc::new(QueuedHttpBroker::new(vec![
        Ok(HttpBrokerResponse {
            status: 200,
            headers: sse_headers.clone(),
            body: sse_empty_stop_reply("vtx_empty_one").into_bytes(),
            final_url: "https://aiplatform.googleapis.com".to_owned(),
            redirect_count: 0,
        }),
        Ok(HttpBrokerResponse {
            status: 200,
            headers: sse_headers.clone(),
            body: sse_text_reply("vtx_visible_two", "Recovered visible output").into_bytes(),
            final_url: "https://aiplatform.googleapis.com".to_owned(),
            redirect_count: 0,
        }),
    ]));

    let provider = VertexGeminiProvider::new(mock_config(), recovering_broker.clone())
        .unwrap()
        .with_retry_policy(fast_policy);
    let (tx, rx) = mpsc::channel(32);
    let recovered = provider
        .stream_turn_typed(user_text_plan("recover empty"), tx)
        .await
        .expect("empty completion should retry and recover");
    let recovered_events = drain_events(rx).await;

    assert_eq!(recovering_broker.attempts(), 2);
    assert_eq!(recovered.response_id.as_deref(), Some("vtx_visible_two"));
    assert_eq!(
        recovered.assistant_content,
        vec![ContentBlock::Text {
            text: "Recovered visible output".to_owned(),
        }]
    );
    assert_eq!(
        recovered_events
            .iter()
            .filter(|ev| matches!(ev, ProviderEvent::Completed(_)))
            .count(),
        1
    );
    assert_eq!(
        recovered_events
            .iter()
            .filter(|ev| matches!(ev, ProviderEvent::RequestAcknowledged { .. }))
            .count(),
        1
    );

    // Exhausted empty-completion budget returns the final empty result with its lifecycle events.
    let exhausted_broker = Arc::new(QueuedHttpBroker::new(vec![
        Ok(HttpBrokerResponse {
            status: 200,
            headers: sse_headers.clone(),
            body: sse_empty_stop_reply("vtx_empty_a").into_bytes(),
            final_url: "https://aiplatform.googleapis.com".to_owned(),
            redirect_count: 0,
        }),
        Ok(HttpBrokerResponse {
            status: 200,
            headers: sse_headers.clone(),
            body: sse_empty_stop_reply("vtx_empty_b").into_bytes(),
            final_url: "https://aiplatform.googleapis.com".to_owned(),
            redirect_count: 0,
        }),
    ]));
    let exhausted_provider = VertexGeminiProvider::new(mock_config(), exhausted_broker.clone())
        .unwrap()
        .with_retry_policy(fast_policy.with_empty_completion_retries(1));
    let (tx_ex, rx_ex) = mpsc::channel(32);
    let exhausted = exhausted_provider
        .stream_turn_typed(user_text_plan("stay empty"), tx_ex)
        .await
        .expect("exhausted empty retries should return final result");
    let exhausted_events = drain_events(rx_ex).await;

    assert_eq!(exhausted_broker.attempts(), 2);
    assert_eq!(exhausted.response_id.as_deref(), Some("vtx_empty_b"));
    assert_eq!(exhausted.finish_reason, ProviderFinishReason::Stop);
    assert_eq!(exhausted.assistant_content, [] as [ContentBlock; 0]);
    assert_eq!(
        exhausted_events
            .iter()
            .filter(|ev| matches!(ev, ProviderEvent::Completed(_)))
            .count(),
        1
    );

    // Safety / content-filter empty responses must NEVER retry.
    let safety_sse = format!(
        "data: {}\n\n",
        json!({
            "responseId": "vtx_safety",
            "candidates": [{ "content": { "role": "model", "parts": [] }, "finishReason": "SAFETY" }]
        })
    );
    let safety_broker = Arc::new(QueuedHttpBroker::new(vec![Ok(HttpBrokerResponse {
        status: 200,
        headers: sse_headers,
        body: safety_sse.into_bytes(),
        final_url: "https://aiplatform.googleapis.com".to_owned(),
        redirect_count: 0,
    })]));
    let safety_provider = VertexGeminiProvider::new(mock_config(), safety_broker.clone())
        .unwrap()
        .with_retry_policy(fast_policy);
    let (tx_safe, rx_safe) = mpsc::channel(32);
    let safe_res = safety_provider
        .stream_turn_typed(user_text_plan("blocked"), tx_safe)
        .await
        .expect("safety isolation returns ContentFilter result");
    let safe_events = drain_events(rx_safe).await;

    assert_eq!(safety_broker.attempts(), 1);
    assert_eq!(safe_res.finish_reason, ProviderFinishReason::ContentFilter);
    assert!(
        safe_events
            .iter()
            .any(|ev| matches!(ev, ProviderEvent::RefusalDiagnostic { .. }))
    );
}

// ============================================================================
// 4. Native Multimodal Vertex `inlineData` Encoding & Fail-Closed Rejections
// ============================================================================

#[tokio::test]
async fn multimodal_image_ref_encodes_native_vertex_inline_data_over_mock_server() {
    let png_bytes = b"\x89PNG\r\n\x1a\nvertex-png-payload".to_vec();
    let png_digest = ContentDigest::sha256_of(&png_bytes);
    let png_ref = BlobRef::new(format!("blob:sha256:{}", png_digest.as_hex())).unwrap();

    let webp_bytes = b"RIFF\x00\x00\x00\x00WEBPscreenshot".to_vec();
    let webp_ref = BlobRef::new("blob:tool-screenshot-webp").unwrap();

    let mut image_resolver = InMemoryImagePayloadResolver::new();
    image_resolver.insert(png_ref.clone(), png_bytes.clone());
    image_resolver.insert(webp_ref.clone(), webp_bytes.clone());

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let captured = Arc::new(Mutex::new(Vec::<CapturedHttpRequest>::new()));
    let captured_srv = captured.clone();

    let server = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.expect("accept");
        let req = read_http_request(&mut stream).await;
        captured_srv.lock().unwrap().push(req);
        write_http_response(
            &mut stream,
            "200 OK",
            "text/event-stream; charset=utf-8",
            &[],
            sse_text_reply("vtx_vision", "I see both images.").as_bytes(),
        )
        .await;
    });

    let override_base = format!("http://{addr}/v1");
    let expected_url = format!(
        "http://{addr}/v1/projects/gcp-vision/locations/us-central1/publishers/google/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
    );
    let (handle, broker) = build_scoped_broker(&expected_url, "vertex-vision-oauth", "ya29.vision");

    let config = VertexGeminiConfig::new(
        "gcp-vision",
        VertexLocation::parse("us-central1").unwrap(),
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-vision").unwrap(),
        handle,
    )
    .with_endpoint_override(&override_base);

    let provider = VertexGeminiProvider::new(config, broker)
        .unwrap()
        .with_image_resolver(Arc::new(image_resolver));
    assert!(provider.image_resolver().is_some());

    let call_id = LogicalCallId::new(1);
    let plan = mk_plan(
        2,
        vec![
            mk_msg(
                1,
                None,
                1,
                MessageRole::User,
                vec![
                    ContentBlock::Text {
                        text: "Inspect this PNG".to_owned(),
                    },
                    ContentBlock::ImageRef {
                        blob_ref: png_ref,
                        media_type: "IMAGE/PNG; charset=binary".to_owned(),
                    },
                ],
            ),
            mk_msg(
                2,
                Some(1),
                1,
                MessageRole::Assistant,
                vec![ContentBlock::ToolCall(ToolCallSpec {
                    logical_call_id: call_id,
                    provider_call_id: Some(ProviderCallId::new("fc_shot_1").unwrap()),
                    provider_item_id: None,
                    execution_owner: ExecutionOwner::Host,
                    tool_name: "capture_screen".to_owned(),
                    arguments_json: json!({}),
                })],
            ),
            mk_msg(
                3,
                Some(2),
                1,
                MessageRole::Tool,
                vec![ContentBlock::ToolResult(ToolResultBlock {
                    logical_call_id: call_id,
                    provider_call_id: Some(ProviderCallId::new("fc_shot_1").unwrap()),
                    provider_item_id: None,
                    tool_name: "capture_screen".to_owned(),
                    outcome: ToolOutcome::Completed {
                        output: ToolOutput {
                            content_blocks: vec![
                                ContentBlock::Text {
                                    text: "captured".to_owned(),
                                },
                                ContentBlock::ImageRef {
                                    blob_ref: webp_ref,
                                    media_type: "image/webp".to_owned(),
                                },
                            ],
                            details_json: Value::Null,
                            is_error: false,
                            artifacts: Vec::new(),
                        },
                    },
                })],
            ),
        ],
    );

    let (tx, _rx) = mpsc::channel(32);
    let turn_result = provider
        .stream_turn(plan, tx)
        .await
        .expect("multimodal turn should succeed");
    server.await.expect("server join");

    assert_eq!(turn_result.response_id.as_deref(), Some("vtx_vision"));

    let captured_reqs = captured.lock().unwrap();
    assert_eq!(captured_reqs.len(), 1);
    let raw_body_str = String::from_utf8(captured_reqs[0].body.clone()).unwrap();
    assert!(
        !raw_body_str.contains("[image_ref:"),
        "wire JSON must not downgrade ImageRef to placeholder text: {raw_body_str}"
    );

    let body: Value = serde_json::from_slice(&captured_reqs[0].body).unwrap();
    let user_parts = body["contents"][0]["parts"].as_array().unwrap();
    assert_eq!(user_parts[0], json!({ "text": "Inspect this PNG" }));
    assert_eq!(
        user_parts[1],
        json!({
            "inlineData": {
                "mimeType": "image/png",
                "data": encode_base64(&png_bytes),
            }
        })
    );

    let tool_turn_parts = body["contents"][2]["parts"].as_array().unwrap();
    assert_eq!(
        tool_turn_parts[0]["functionResponse"]["name"],
        "capture_screen"
    );
    assert_eq!(
        tool_turn_parts[0]["functionResponse"]["response"],
        json!({ "output": "captured" })
    );
    assert_eq!(
        tool_turn_parts[1],
        json!({
            "inlineData": {
                "mimeType": "image/webp",
                "data": encode_base64(&webp_bytes),
            }
        })
    );
}

#[tokio::test]
async fn multimodal_image_ref_fails_closed_on_invalid_mime_oversized_tampered_and_missing_resolver()
{
    let config = mock_config();
    let mut resolver = InMemoryImagePayloadResolver::new();

    let valid_ref = BlobRef::new("blob:valid-img").unwrap();
    resolver.insert(valid_ref.clone(), b"valid-bytes".to_vec());

    let empty_ref = BlobRef::new("blob:empty-img").unwrap();
    resolver.insert(empty_ref.clone(), Vec::new());

    let oversized_ref = BlobRef::new("blob:oversized-img").unwrap();
    resolver.insert(
        oversized_ref.clone(),
        vec![0xABu8; MAX_INLINE_IMAGE_BYTES + 1],
    );

    let tampered_ref = BlobRef::new(
        "blob:sha256:0000000000000000000000000000000000000000000000000000000000000000",
    )
    .unwrap();
    resolver.insert(tampered_ref.clone(), b"tampered-image".to_vec());

    let missing_ref = BlobRef::new("blob:not-in-store").unwrap();

    let image_plan = |blob_ref: BlobRef, media_type: &str| {
        mk_plan(
            1,
            vec![mk_msg(
                1,
                None,
                1,
                MessageRole::User,
                vec![ContentBlock::ImageRef {
                    blob_ref,
                    media_type: media_type.to_owned(),
                }],
            )],
        )
    };

    // 1. Disallowed / injected MIME types fail closed.
    for bad_mime in [
        "image/svg+xml",
        "image/jpg",
        "text/html",
        "image/png\r\nX-Injected: 1",
    ] {
        let err = encode_vertex_request_with_options(
            &config,
            &image_plan(valid_ref.clone(), bad_mime),
            &EncodeOptions::new().with_image_resolver(&resolver),
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                VertexError::ImageEncode(ImageEncodeError::UnsupportedMediaType { .. })
            ),
            "expected UnsupportedMediaType for {bad_mime:?}, got {err:?}"
        );
    }

    // 2. Oversized payload (> 20 MiB) fails closed.
    let err_large = encode_vertex_request_with_options(
        &config,
        &image_plan(oversized_ref, "image/png"),
        &EncodeOptions::new().with_image_resolver(&resolver),
    )
    .unwrap_err();
    assert!(matches!(
        err_large,
        VertexError::ImageEncode(ImageEncodeError::PayloadTooLarge {
            byte_len,
            max_bytes: MAX_INLINE_IMAGE_BYTES,
        }) if byte_len == MAX_INLINE_IMAGE_BYTES + 1
    ));

    // 3. Empty payload fails closed.
    let err_empty = encode_vertex_request_with_options(
        &config,
        &image_plan(empty_ref, "image/jpeg"),
        &EncodeOptions::new().with_image_resolver(&resolver),
    )
    .unwrap_err();
    assert!(matches!(
        err_empty,
        VertexError::ImageEncode(ImageEncodeError::EmptyPayload { .. })
    ));

    // 4. Tampered SHA-256 digest fails closed.
    let err_digest = encode_vertex_request_with_options(
        &config,
        &image_plan(tampered_ref, "image/gif"),
        &EncodeOptions::new().with_image_resolver(&resolver),
    )
    .unwrap_err();
    assert!(matches!(
        err_digest,
        VertexError::ImageEncode(ImageEncodeError::DigestMismatch(_))
    ));

    // 5. Missing blob in configured resolver fails closed.
    let err_missing = encode_vertex_request_with_options(
        &config,
        &image_plan(missing_ref, "image/png"),
        &EncodeOptions::new().with_image_resolver(&resolver),
    )
    .unwrap_err();
    assert!(matches!(
        err_missing,
        VertexError::ImageEncode(ImageEncodeError::MissingPayload { .. })
    ));

    // 6. Missing resolver on provider fails closed BEFORE any HTTP request is issued.
    let broker = Arc::new(QueuedHttpBroker::new(Vec::new()));
    let provider = VertexGeminiProvider::new(config, broker.clone()).unwrap();
    let (tx, _rx) = mpsc::channel(8);
    let err_no_resolver = provider
        .stream_turn_typed(image_plan(valid_ref.clone(), "image/png"), tx)
        .await
        .unwrap_err();
    assert!(matches!(
        err_no_resolver,
        VertexError::MissingImageResolver { ref blob_ref } if blob_ref == &valid_ref
    ));
    assert_eq!(broker.attempts(), 0);

    // 7. Invalid MIME without resolver still fails closed as UnsupportedMediaType.
    let (tx_bad, _rx_bad) = mpsc::channel(8);
    let err_bad_no_resolver = provider
        .stream_turn_typed(image_plan(valid_ref, "image/svg+xml"), tx_bad)
        .await
        .unwrap_err();
    assert!(matches!(
        err_bad_no_resolver,
        VertexError::ImageEncode(ImageEncodeError::UnsupportedMediaType { .. })
    ));
    assert_eq!(broker.attempts(), 0);
}

// ============================================================================
// 5. Wave 0 ModelRequestOptions (`SamplingParams`, `ServiceTier`, `CacheRetention`)
// ============================================================================

#[tokio::test]
async fn model_request_options_encode_generation_config_and_service_tier_against_mock_server() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let captured = Arc::new(Mutex::new(Vec::<CapturedHttpRequest>::new()));
    let captured_srv = captured.clone();

    let server = tokio::spawn(async move {
        for idx in 1..=4 {
            let (mut stream, _) = listener.accept().await.expect("accept");
            let req = read_http_request(&mut stream).await;
            captured_srv.lock().unwrap().push(req);
            let sse = sse_text_reply(&format!("vtx_opts_{idx}"), "options ok");
            write_http_response(
                &mut stream,
                "200 OK",
                "text/event-stream; charset=utf-8",
                &[],
                sse.as_bytes(),
            )
            .await;
        }
    });

    let override_base = format!("http://{addr}/v1");
    let expected_url = format!(
        "http://{addr}/v1/projects/gcp-opts/locations/europe-west4/publishers/google/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
    );
    let (handle, broker) = build_scoped_broker(&expected_url, "vertex-opts-oauth", "ya29.opts");

    let config = VertexGeminiConfig::new(
        "gcp-opts",
        VertexLocation::parse("europe-west4").unwrap(),
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-opts").unwrap(),
        handle,
    )
    .with_endpoint_override(&override_base)
    .with_max_output_tokens(4096)
    .with_thinking(VertexThinkingConfig::with_budget(1024))
    .with_cached_content("projects/gcp-opts/locations/europe-west4/cachedContents/cache-42")
    .with_service_tier(VertexServiceTier::Priority);

    let provider = VertexGeminiProvider::new(config, broker).unwrap();

    // Request 1: Full SamplingParams + ServiceTier::Fast + CacheRetention::Persistent via trait.
    let opts_full = ModelRequestOptions::new()
        .with_service_tier(ServiceTier::Fast)
        .with_cache_retention(CacheRetention::Persistent)
        .with_model_role(ModelRole::Plan)
        .with_sampling(
            SamplingParams::new()
                .with_temperature(0.35)
                .unwrap()
                .with_top_p(0.9)
                .unwrap()
                .with_top_k(32)
                .unwrap()
                .with_max_output_tokens(1024)
                .unwrap()
                .with_stop_sequences(vec!["END".to_owned(), "\n---".to_owned()])
                .unwrap(),
        )
        .unwrap();
    let (tx1, _rx1) = mpsc::channel(16);
    provider
        .stream_turn_with_options(user_text_plan("turn one"), opts_full, tx1)
        .await
        .expect("stream_turn_with_options full");

    // Request 2: ServiceTier::Slow overrides config Priority -> "flex" + CacheRetention::Ephemeral.
    let opts_slow = ModelRequestOptions::new()
        .with_service_tier(ServiceTier::Slow)
        .with_cache_retention(CacheRetention::Ephemeral)
        .with_sampling(SamplingParams::new().with_temperature(0.0).unwrap())
        .unwrap();
    let (tx2, _rx2) = mpsc::channel(16);
    provider
        .stream_turn_with_options(user_text_plan("turn two"), opts_slow, tx2)
        .await
        .expect("stream_turn_with_options slow");

    // Request 3: ServiceTier::UltraFast maps to "priority".
    let opts_ultra = ModelRequestOptions::new().with_service_tier(ServiceTier::UltraFast);
    let (tx3, _rx3) = mpsc::channel(16);
    provider
        .stream_turn_with_options(user_text_plan("turn three"), opts_ultra, tx3)
        .await
        .expect("stream_turn_with_options ultra_fast");

    // Request 4: Backwards-compatible Provider::stream_turn preserves config defaults.
    let (tx4, _rx4) = mpsc::channel(16);
    provider
        .stream_turn(user_text_plan("turn four"), tx4)
        .await
        .expect("backwards-compatible stream_turn");

    server.await.expect("server join");

    let reqs = captured.lock().unwrap();
    assert_eq!(reqs.len(), 4);

    // Verify Request 1 wire JSON and headers.
    assert_eq!(
        reqs[0]
            .headers
            .get("x-vertex-ai-llm-shared-request-type")
            .map(String::as_str),
        Some("priority")
    );
    let body1: Value = serde_json::from_slice(&reqs[0].body).unwrap();
    let gen1 = &body1["generationConfig"];
    assert_eq!(gen1["temperature"], json!(0.35));
    assert_eq!(gen1["topP"], json!(0.9));
    assert_eq!(gen1["topK"], json!(32));
    assert_eq!(gen1["maxOutputTokens"], json!(1024));
    assert_eq!(gen1["stopSequences"], json!(["END", "\n---"]));
    assert_eq!(gen1["thinkingConfig"]["thinkingBudget"], json!(1024));
    assert_eq!(
        body1["cachedContent"],
        json!("projects/gcp-opts/locations/europe-west4/cachedContents/cache-42")
    );
    assert!(body1.get("cacheRetention").is_none());
    assert!(body1.get("cache_retention").is_none());

    // Verify Request 2 wire JSON and flex header override.
    assert_eq!(
        reqs[1]
            .headers
            .get("x-vertex-ai-llm-shared-request-type")
            .map(String::as_str),
        Some("flex")
    );
    let body2: Value = serde_json::from_slice(&reqs[1].body).unwrap();
    assert_eq!(body2["generationConfig"]["temperature"], json!(0.0));
    assert_eq!(body2["generationConfig"]["maxOutputTokens"], json!(4096));
    assert!(body2["generationConfig"].get("topP").is_none());
    assert!(body2["generationConfig"].get("topK").is_none());
    assert!(body2["generationConfig"].get("stopSequences").is_none());

    // Verify Request 3 UltraFast -> priority.
    assert_eq!(
        reqs[2]
            .headers
            .get("x-vertex-ai-llm-shared-request-type")
            .map(String::as_str),
        Some("priority")
    );

    // Verify Request 4 backwards-compatible stream_turn retains config priority and maxOutputTokens.
    assert_eq!(
        reqs[3]
            .headers
            .get("x-vertex-ai-llm-shared-request-type")
            .map(String::as_str),
        Some("priority")
    );
    let body4: Value = serde_json::from_slice(&reqs[3].body).unwrap();
    assert_eq!(body4["generationConfig"]["maxOutputTokens"], json!(4096));
    assert!(body4["generationConfig"].get("temperature").is_none());
}
