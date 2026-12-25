//! Behavior-named regression tests for `oms-provider-vertex`:
//! - Pre-delta transient HTTP retries (`408`/`424`/`429`/`500`/`502`/`503`/`504`/`529`),
//!   `Retry-After`, in-band transient errors, premature EOF, non-retry of `TimedOut`, and
//!   `ScopedHttpCredentialBroker` & `RedirectPolicy::DenyAll` preservation
//! - Immediate first `RequestAcknowledged` delivery and strict non-retry post-delta (`R9`, `R13`)
//! - Benign empty-completion retries via `is_benign_empty_completion` (including `thoughtsTokenCount`)
//! - Native multimodal Vertex `inlineData` encoding (Gemini 3+ `functionResponse.parts`, Gemini 2.x
//!   labeled follow-up turn, 20 MiB request cap, graceful degradation for GIF/missing/oversized/no
//!   resolver, and fail-closed MIME/digest/empty validation)
//! - Per-request `ModelRequestOptions` (`SamplingParams`, 5-stop-sequence cap, `ServiceTier` with
//!   global-only `flex`, `CacheRetention`) via `Provider::stream_turn_with_options`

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
    ProviderCallId, ProviderEvent, ProviderFinishReason, ProviderRequestEnvelope,
    ProviderRequestPlan, RedirectPolicy, RunId, SamplingParams, SecretHandleId, ServiceTier,
    SessionId, ToolCallSpec, ToolOutcome, ToolOutput, ToolResultBlock, TurnId,
};
use oms_provider_support::encode_base64;
use oms_provider_vertex::{
    EncodeOptions, FixedClock, ImageEncodeError, InMemoryImagePayloadResolver,
    MAX_INLINE_IMAGE_BYTES, MAX_VERTEX_STOP_SEQUENCES, RetryPolicy, VertexError,
    VertexGeminiConfig, VertexGeminiProvider, VertexLocation, VertexServiceTier,
    VertexThinkingConfig, encode_vertex_request_with_options,
    model_supports_function_response_parts,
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

fn sha256_blob_ref(bytes: &[u8]) -> BlobRef {
    BlobRef::new(format!(
        "blob:sha256:{}",
        ContentDigest::sha256_of(bytes).as_hex()
    ))
    .unwrap()
}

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
        .with_redactor(redactor)
        .expect("redactor");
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
        authorization_domain: AuthorizationDomain::new("domain-vertex-options").unwrap(),
        plan_digest: ContentDigest::sha256_of(format!("vertex-options-{turn_id}").as_bytes()),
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
        "gcp-retry-proj",
        VertexLocation::Global,
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-vertex-retry").unwrap(),
        SecretHandleId::new("vertex-retry-oauth").unwrap(),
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
        let provider =
            VertexGeminiProvider::new(mock_config().with_retry_policy(fast_policy), broker.clone())
                .unwrap();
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
        let provider =
            VertexGeminiProvider::new(mock_config().with_retry_policy(fast_policy), broker.clone())
                .unwrap();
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

    let provider =
        VertexGeminiProvider::new(mock_config().with_retry_policy(policy), broker.clone())
            .unwrap()
            .with_clock(clock);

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

    let provider = VertexGeminiProvider::new(
        mock_config().with_retry_policy(
            RetryPolicy::default()
                .with_max_attempts(4)
                .with_base_delay(Duration::from_millis(1)),
        ),
        broker.clone(),
    )
    .unwrap();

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

    let provider = VertexGeminiProvider::new(
        mock_config().with_retry_policy(
            RetryPolicy::default()
                .with_max_attempts(3)
                .with_base_delay(Duration::from_millis(1)),
        ),
        broker.clone(),
    )
    .unwrap();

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

    let provider = VertexGeminiProvider::new(
        mock_config().with_retry_policy(fast_policy),
        recovering_broker.clone(),
    )
    .unwrap();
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
    let exhausted_provider = VertexGeminiProvider::new(
        mock_config().with_retry_policy(fast_policy.with_empty_completion_retries(1)),
        exhausted_broker.clone(),
    )
    .unwrap();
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
    let safety_provider = VertexGeminiProvider::new(
        mock_config().with_retry_policy(fast_policy),
        safety_broker.clone(),
    )
    .unwrap();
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
    let png_ref = sha256_blob_ref(&png_bytes);

    let webp_bytes = b"RIFF\x00\x00\x00\x00WEBPscreenshot".to_vec();
    let webp_ref = sha256_blob_ref(&webp_bytes);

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

    // Gemini 2.5 keeps functionResponse turn pure and places labeled tool images in a follow-up user turn.
    let tool_turn_parts = body["contents"][2]["parts"].as_array().unwrap();
    assert_eq!(tool_turn_parts.len(), 1);
    assert_eq!(
        tool_turn_parts[0]["functionResponse"]["name"],
        "capture_screen"
    );
    assert_eq!(
        tool_turn_parts[0]["functionResponse"]["response"],
        json!({ "output": "captured\n[image 1]" })
    );
    let followup_parts = body["contents"][3]["parts"].as_array().unwrap();
    assert_eq!(followup_parts[0], json!({ "text": "[image 1]" }));
    assert_eq!(
        followup_parts[1],
        json!({
            "inlineData": {
                "mimeType": "image/webp",
                "data": encode_base64(&webp_bytes),
            }
        })
    );

    // Gemini 3+ places tool-result images directly inside `functionResponse.parts`.
    assert!(!model_supports_function_response_parts("gemini-2.5-pro"));
    assert!(model_supports_function_response_parts(
        "gemini-3-flash-preview"
    ));
    let mut g3_plan = mk_plan(
        3,
        vec![
            mk_msg(
                1,
                None,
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
                2,
                Some(1),
                1,
                MessageRole::Tool,
                vec![ContentBlock::ToolResult(ToolResultBlock {
                    logical_call_id: call_id,
                    provider_call_id: Some(ProviderCallId::new("fc_shot_1").unwrap()),
                    provider_item_id: None,
                    tool_name: "capture_screen".to_owned(),
                    outcome: ToolOutcome::Completed {
                        output: ToolOutput {
                            content_blocks: vec![ContentBlock::ImageRef {
                                blob_ref: sha256_blob_ref(&webp_bytes),
                                media_type: "image/webp".to_owned(),
                            }],
                            details_json: Value::Null,
                            is_error: false,
                            artifacts: Vec::new(),
                        },
                    },
                })],
            ),
        ],
    );
    g3_plan.model = "gemini-3-pro-preview".to_owned();
    let mut g3_resolver = InMemoryImagePayloadResolver::new();
    g3_resolver.insert(sha256_blob_ref(&webp_bytes), webp_bytes.clone());
    let encoded_g3 = encode_vertex_request_with_options(
        &mock_config(),
        &g3_plan,
        &EncodeOptions::new().with_image_resolver(&g3_resolver),
    )
    .unwrap();
    let g3_contents = encoded_g3.body["contents"].as_array().unwrap();
    assert_eq!(g3_contents.len(), 2);
    assert_eq!(
        g3_contents[1]["parts"][0]["functionResponse"]["response"],
        json!({ "output": "Returned 1 image." })
    );
    assert_eq!(
        g3_contents[1]["parts"][0]["functionResponse"]["parts"][0],
        json!({
            "inlineData": {
                "mimeType": "image/webp",
                "data": encode_base64(&webp_bytes),
            }
        })
    );
}

#[tokio::test]
async fn multimodal_image_ref_validates_fail_closed_and_degrades_gif_oversized_missing_or_unconfigured()
 {
    let config = mock_config();
    let mut resolver = InMemoryImagePayloadResolver::new();

    let valid_bytes = b"valid-bytes".to_vec();
    let valid_ref = sha256_blob_ref(&valid_bytes);
    resolver.insert(valid_ref.clone(), valid_bytes.clone());

    let gif_bytes = b"GIF89a-payload".to_vec();
    let gif_ref = sha256_blob_ref(&gif_bytes);
    resolver.insert(gif_ref.clone(), gif_bytes);

    let empty_ref = sha256_blob_ref(&[]);
    resolver.insert(empty_ref.clone(), Vec::new());

    let oversized_bytes = vec![0xABu8; MAX_INLINE_IMAGE_BYTES + 1];
    let oversized_ref = sha256_blob_ref(&oversized_bytes);
    resolver.insert(oversized_ref.clone(), oversized_bytes);

    let non_hashed_ref = BlobRef::new("blob:unhashed-legacy").unwrap();
    resolver.insert(non_hashed_ref.clone(), valid_bytes);

    let tampered_ref = BlobRef::new(
        "blob:sha256:0000000000000000000000000000000000000000000000000000000000000000",
    )
    .unwrap();
    resolver.insert(tampered_ref.clone(), b"tampered-image".to_vec());

    let missing_ref = BlobRef::new(
        "blob:sha256:1111111111111111111111111111111111111111111111111111111111111111",
    )
    .unwrap();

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

    // 1. Disallowed / injected MIME types fail closed when a resolver is attached.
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

    // 2. Empty payload fails closed.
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

    // 3. Non-content-addressed BlobRef fails closed.
    let err_unhashed = encode_vertex_request_with_options(
        &config,
        &image_plan(non_hashed_ref, "image/png"),
        &EncodeOptions::new().with_image_resolver(&resolver),
    )
    .unwrap_err();
    assert!(matches!(
        err_unhashed,
        VertexError::ImageEncode(ImageEncodeError::NotContentAddressed { .. })
    ));

    // 4. Tampered SHA-256 digest fails closed.
    let err_digest = encode_vertex_request_with_options(
        &config,
        &image_plan(tampered_ref, "image/png"),
        &EncodeOptions::new().with_image_resolver(&resolver),
    )
    .unwrap_err();
    assert!(matches!(
        err_digest,
        VertexError::ImageEncode(ImageEncodeError::DigestMismatch(_))
    ));

    // 5. GIF, oversized payload (> 20 MiB), missing/deleted blob, and missing resolver degrade
    //    cleanly to `[image_ref: ...]` placeholder text so session history stays operable.
    let gif_encoded = encode_vertex_request_with_options(
        &config,
        &image_plan(gif_ref.clone(), "image/gif"),
        &EncodeOptions::new().with_image_resolver(&resolver),
    )
    .expect("GIF must degrade to placeholder text on Vertex Gemini");
    assert_eq!(
        gif_encoded.body["contents"][0]["parts"][0],
        json!({ "text": format!("[image_ref: image/gif {gif_ref}]") })
    );

    let large_encoded = encode_vertex_request_with_options(
        &config,
        &image_plan(oversized_ref.clone(), "image/png"),
        &EncodeOptions::new().with_image_resolver(&resolver),
    )
    .expect("oversized image must degrade to placeholder text");
    assert_eq!(
        large_encoded.body["contents"][0]["parts"][0],
        json!({ "text": format!("[image_ref: image/png {oversized_ref}]") })
    );

    let missing_encoded = encode_vertex_request_with_options(
        &config,
        &image_plan(missing_ref.clone(), "image/png"),
        &EncodeOptions::new().with_image_resolver(&resolver),
    )
    .expect("deleted/missing blob must degrade to placeholder text");
    assert_eq!(
        missing_encoded.body["contents"][0]["parts"][0],
        json!({ "text": format!("[image_ref: image/png {missing_ref}]") })
    );

    let no_resolver_encoded = encode_vertex_request_with_options(
        &config,
        &image_plan(valid_ref.clone(), "image/png"),
        &EncodeOptions::new(),
    )
    .expect("missing resolver must preserve placeholder text");
    assert_eq!(
        no_resolver_encoded.body["contents"][0]["parts"][0],
        json!({ "text": format!("[image_ref: image/png {valid_ref}]") })
    );
}

// ============================================================================
// 5. Per-Request ModelRequestOptions (`SamplingParams`, `ServiceTier`, `CacheRetention`)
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
        "http://{addr}/v1/projects/gcp-opts/locations/global/publishers/google/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
    );
    let (handle, broker) = build_scoped_broker(&expected_url, "vertex-opts-oauth", "ya29.opts");

    let config = VertexGeminiConfig::new(
        "gcp-opts",
        VertexLocation::Global,
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-opts").unwrap(),
        handle,
    )
    .with_endpoint_override(&override_base)
    .with_max_output_tokens(4096)
    .with_thinking(VertexThinkingConfig::with_budget(1024))
    .with_cached_content("projects/gcp-opts/locations/global/cachedContents/cache-42")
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
        .stream_turn_with_options(
            ProviderRequestEnvelope::new(user_text_plan("turn one"), opts_full),
            tx1,
        )
        .await
        .expect("stream_turn_with_options full");

    // Request 2: ServiceTier::Slow overrides config Priority -> "flex" on global endpoint.
    let opts_slow = ModelRequestOptions::new()
        .with_service_tier(ServiceTier::Slow)
        .with_cache_retention(CacheRetention::Ephemeral)
        .with_sampling(SamplingParams::new().with_temperature(0.0).unwrap())
        .unwrap();
    let (tx2, _rx2) = mpsc::channel(16);
    provider
        .stream_turn_with_options(
            ProviderRequestEnvelope::new(user_text_plan("turn two"), opts_slow),
            tx2,
        )
        .await
        .expect("stream_turn_with_options slow");

    // Request 3: ServiceTier::UltraFast maps to "priority".
    let opts_ultra = ModelRequestOptions::new().with_service_tier(ServiceTier::UltraFast);
    let (tx3, _rx3) = mpsc::channel(16);
    provider
        .stream_turn_with_options(
            ProviderRequestEnvelope::new(user_text_plan("turn three"), opts_ultra),
            tx3,
        )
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
        json!("projects/gcp-opts/locations/global/cachedContents/cache-42")
    );
    assert!(body1.get("cacheRetention").is_none());
    assert!(body1.get("cache_retention").is_none());

    // Verify Request 2 wire JSON and flex header override on Global.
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

#[test]
fn vertex_flex_service_tier_header_emitted_only_on_global_location_and_stop_cap_enforced() {
    let broker = Arc::new(QueuedHttpBroker::new(Vec::new()));
    let plan = user_text_plan("check tier");

    // Global endpoint emits "flex" both from config and from ModelRequestOptions::Slow.
    let global_cfg = mock_config().with_service_tier(VertexServiceTier::Flex);
    let global_encoded =
        encode_vertex_request_with_options(&global_cfg, &plan, &EncodeOptions::new()).unwrap();
    let global_provider = VertexGeminiProvider::new(global_cfg, broker.clone()).unwrap();
    let global_req = global_provider.build_http_request(&global_encoded).unwrap();
    assert_eq!(
        global_req
            .headers
            .get("x-vertex-ai-llm-shared-request-type")
            .map(String::as_str),
        Some("flex")
    );

    // Regional endpoint omits "flex" both from config and from ModelRequestOptions::Slow.
    let regional_cfg = VertexGeminiConfig::new(
        "gcp-reg",
        VertexLocation::parse("europe-west4").unwrap(),
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-reg").unwrap(),
        SecretHandleId::new("vertex-reg-oauth").unwrap(),
    )
    .with_service_tier(VertexServiceTier::Flex);
    let regional_encoded =
        encode_vertex_request_with_options(&regional_cfg, &plan, &EncodeOptions::new()).unwrap();
    let regional_provider = VertexGeminiProvider::new(regional_cfg, broker).unwrap();
    let regional_req_cfg = regional_provider
        .build_http_request(&regional_encoded)
        .unwrap();
    assert!(
        !regional_req_cfg
            .headers
            .contains_key("x-vertex-ai-llm-shared-request-type")
    );
    let regional_req_opt = regional_provider
        .build_http_request_with_options(
            &regional_encoded,
            &ModelRequestOptions::new().with_service_tier(ServiceTier::Slow),
        )
        .unwrap();
    assert!(
        !regional_req_opt
            .headers
            .contains_key("x-vertex-ai-llm-shared-request-type")
    );

    // More than 5 stop sequences are rejected fail-closed.
    let six_stops: Vec<String> = (1..=MAX_VERTEX_STOP_SEQUENCES + 1)
        .map(|idx| format!("STOP_{idx}"))
        .collect();
    let opts = ModelRequestOptions::new()
        .with_sampling(
            SamplingParams::new()
                .with_stop_sequences(six_stops)
                .unwrap(),
        )
        .unwrap();
    let err = encode_vertex_request_with_options(
        &mock_config(),
        &plan,
        &EncodeOptions::new().with_request_options(&opts),
    )
    .expect_err("Vertex Gemini must reject > 5 stop sequences");
    assert!(matches!(err, VertexError::InvalidConfig(_)));
    assert!(matches!(SdkError::from(err), SdkError::InvalidArgument(_)));
}

#[tokio::test]
async fn request_acknowledged_survives_pre_delta_stream_error() {
    let sse_headers = BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]);
    let metadata_chunk = format!(
        "data: {}\n\n",
        json!({ "responseId": "vtx_ack_before_fail", "candidates": [] })
    );
    let broker = Arc::new(QueuedStreamBroker::new(vec![ScriptedStream {
        status: 200,
        headers: sse_headers,
        chunks: vec![
            Ok(metadata_chunk.into_bytes()),
            Err(SdkError::connection_lost("connection dropped before text")),
        ],
    }]));
    let provider = VertexGeminiProvider::new(
        mock_config().with_retry_policy(RetryPolicy::no_retry()),
        broker,
    )
    .unwrap();

    let (tx, rx) = mpsc::channel(16);
    let err = provider
        .stream_turn_typed(user_text_plan("ack test"), tx)
        .await
        .expect_err("connection loss must fail");
    let events = drain_events(rx).await;

    assert!(matches!(
        err,
        VertexError::Broker(SdkError::ConnectionLost(_))
    ));
    assert_eq!(
        events
            .iter()
            .filter(|ev| matches!(
                ev,
                ProviderEvent::RequestAcknowledged { response_id, .. }
                    if response_id.as_deref() == Some("vtx_ack_before_fail")
            ))
            .count(),
        1
    );
}

#[tokio::test(start_paused = true)]
async fn timed_out_fails_immediately_while_in_band_unavailable_and_thoughts_only_empty_retry() {
    let fast_policy = RetryPolicy::default()
        .with_max_attempts(3)
        .with_base_delay(Duration::from_millis(10))
        .with_empty_completion_retries(2);

    // 1. TimedOut is fatal and fails in 1 attempt.
    let timeout_broker = Arc::new(QueuedHttpBroker::new(vec![
        Err(SdkError::TimedOut("120s vertex timeout".to_owned())),
        Ok(HttpBrokerResponse {
            status: 200,
            headers: BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]),
            body: sse_text_reply("vtx_never", "must not run").into_bytes(),
            final_url: "https://aiplatform.googleapis.com".to_owned(),
            redirect_count: 0,
        }),
    ]));
    let timeout_provider = VertexGeminiProvider::new(
        mock_config().with_retry_policy(fast_policy),
        timeout_broker.clone(),
    )
    .unwrap();
    let (tx_to, _rx_to) = mpsc::channel(8);
    let err = timeout_provider
        .stream_turn_typed(user_text_plan("timeout"), tx_to)
        .await
        .expect_err("TimedOut must not retry");
    assert!(matches!(err, VertexError::Broker(SdkError::TimedOut(_))));
    assert_eq!(timeout_broker.attempts(), 1);

    // 2. Pre-delta in-band UNAVAILABLE error retries cleanly.
    let in_band_broker = Arc::new(QueuedHttpBroker::new(vec![
        Ok(HttpBrokerResponse {
            status: 200,
            headers: BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]),
            body: b"data: {\"error\":{\"code\":503,\"status\":\"UNAVAILABLE\",\"message\":\"transient\"}}\n\n"
                .to_vec(),
            final_url: "https://aiplatform.googleapis.com".to_owned(),
            redirect_count: 0,
        }),
        Ok(HttpBrokerResponse {
            status: 200,
            headers: BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]),
            body: sse_text_reply("vtx_inband_ok", "Recovered after UNAVAILABLE").into_bytes(),
            final_url: "https://aiplatform.googleapis.com".to_owned(),
            redirect_count: 0,
        }),
    ]));
    let in_band_provider = VertexGeminiProvider::new(
        mock_config().with_retry_policy(fast_policy),
        in_band_broker.clone(),
    )
    .unwrap();
    let (tx_ib, _rx_ib) = mpsc::channel(16);
    let ib_res = in_band_provider
        .stream_turn_typed(user_text_plan("inband"), tx_ib)
        .await
        .expect("in-band UNAVAILABLE must retry");
    assert_eq!(in_band_broker.attempts(), 2);
    assert_eq!(ib_res.response_id.as_deref(), Some("vtx_inband_ok"));

    // 3. Empty STOP completion with thoughtsTokenCount > 0 (and candidatesTokenCount == 0)
    //    still qualifies as a benign empty completion and retries cleanly.
    let thoughts_empty = format!(
        "data: {}\n\n",
        json!({
            "responseId": "vtx_thoughts_only_empty",
            "candidates": [{
                "content": { "role": "model", "parts": [] },
                "finishReason": "STOP"
            }],
            "usageMetadata": {
                "promptTokenCount": 20,
                "candidatesTokenCount": 0,
                "thoughtsTokenCount": 148,
                "totalTokenCount": 168
            }
        })
    );
    let thoughts_broker = Arc::new(QueuedHttpBroker::new(vec![
        Ok(HttpBrokerResponse {
            status: 200,
            headers: BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]),
            body: thoughts_empty.into_bytes(),
            final_url: "https://aiplatform.googleapis.com".to_owned(),
            redirect_count: 0,
        }),
        Ok(HttpBrokerResponse {
            status: 200,
            headers: BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]),
            body: sse_text_reply("vtx_after_thoughts_empty", "Visible answer").into_bytes(),
            final_url: "https://aiplatform.googleapis.com".to_owned(),
            redirect_count: 0,
        }),
    ]));
    let thoughts_provider = VertexGeminiProvider::new(
        mock_config().with_retry_policy(fast_policy),
        thoughts_broker.clone(),
    )
    .unwrap();
    let (tx_th, _rx_th) = mpsc::channel(16);
    let th_res = thoughts_provider
        .stream_turn_typed(user_text_plan("thoughts empty"), tx_th)
        .await
        .expect("thoughts-only empty completion must retry and recover");
    assert_eq!(thoughts_broker.attempts(), 2);
    assert_eq!(
        th_res.response_id.as_deref(),
        Some("vtx_after_thoughts_empty")
    );
}
