//! Behavior-named regression tests for `oms-provider-vertex` pre-delta retry and error mapping:
//! - Pre-delta transient HTTP retries (`408`/`424`/`429`/`500`/`502`/`503`/`504`/`529`),
//!   `Retry-After`, in-band transient errors (including `google.rpc.RetryInfo`), premature EOF,
//!   non-retry of `TimedOut`, and `ScopedHttpCredentialBroker` & `RedirectPolicy::DenyAll`
//! - Immediate first `RequestAcknowledged` delivery and strict non-retry post-delta (`R9`, `R13`)
//! - Benign empty-completion retries via `is_benign_empty_completion` (including `thoughtsTokenCount`)
//! - `SdkError::ProviderRejected` mapping for HTTP 429/503 fallback, HTTP 400 context overflow
//!   compaction, and in-band stream errors (`UNAVAILABLE` / `INVALID_ARGUMENT`)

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
    AttemptId, AuthorizationDomain, BranchId, CanonicalMessage, CapabilityEpoch, ContentBlock,
    ContentDigest, HttpBrokerRequest, HttpBrokerResponse, LeaseEpoch, MessageRole, PolicyEpoch,
    ProviderAccountAffinity, ProviderEvent, ProviderFinishReason, ProviderRequestPlan,
    RedirectPolicy, RunId, SecretHandleId, SessionId, TurnId,
};
use oms_provider_vertex::{
    AtomicEpochProvider, EpochProvider, EpochSnapshot, FixedClock, RetryPolicy, VertexError,
    VertexGeminiConfig, VertexGeminiProvider, VertexLocation,
};
use oms_sdk::{HttpBrokerStreamResponse, HttpCredentialBroker, Provider, SdkError};
use oms_security_runtime::{
    BrokerSecretEntry, LiveEpochFence, ProtectedSecret, ScopedHttpCredentialBroker,
    StreamingLiteralRedactor, canonical_origin,
};
use serde_json::json;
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
    if content_length > already_read {
        let remaining = content_length - already_read;
        let mut rest = vec![0u8; remaining];
        stream
            .read_exact(&mut rest)
            .await
            .expect("read HTTP request body");
    }

    CapturedHttpRequest {
        request_line,
        headers,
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
        authorization_domain: AuthorizationDomain::new("domain-vertex-retry").unwrap(),
        plan_digest: ContentDigest::sha256_of(format!("vertex-retry-{turn_id}").as_bytes()),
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

/// Refuses every request with HTTP 503 and replaces the lease of the session meanwhile.
struct LeaseReplacingBroker {
    epochs: Arc<AtomicEpochProvider>,
    seen: Mutex<Vec<LeaseEpoch>>,
}

#[async_trait]
impl HttpCredentialBroker for LeaseReplacingBroker {
    async fn execute_http(&self, req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        self.seen.lock().unwrap().push(req.lease_epoch);

        let current = self.epochs.current_epochs();
        self.epochs.set(EpochSnapshot {
            lease_epoch: LeaseEpoch::new(current.lease_epoch.as_u64() + 1),
            ..current
        });
        Ok(HttpBrokerResponse {
            status: 503,
            headers: BTreeMap::new(),
            body: Vec::new(),
            final_url: req.url,
            redirect_count: 0,
        })
    }
}

fn two_fast_attempts() -> RetryPolicy {
    RetryPolicy::default()
        .with_max_attempts(2)
        .with_base_delay(Duration::from_millis(1))
}

#[tokio::test]
async fn a_retry_keeps_the_epochs_of_the_turn() {
    let epochs = Arc::new(AtomicEpochProvider::new(EpochSnapshot {
        lease_epoch: LeaseEpoch::new(10),
        policy_epoch: PolicyEpoch::new(3),
        capability_epoch: CapabilityEpoch::new(7),
    }));
    let broker = Arc::new(LeaseReplacingBroker {
        epochs: epochs.clone(),
        seen: Mutex::default(),
    });
    let config = mock_config().with_retry_policy(two_fast_attempts());
    let provider = VertexGeminiProvider::new(config, broker.clone())
        .unwrap()
        .with_epoch_provider(epochs);

    let (tx, _rx) = mpsc::channel(8);
    provider
        .stream_turn_typed(user_text_plan("retry"), tx)
        .await
        .unwrap_err();
    assert_eq!(*broker.seen.lock().unwrap(), [LeaseEpoch::new(10); 2]);
}

#[tokio::test]
async fn a_too_long_prompt_is_not_retried_even_when_a_header_asks_for_it() {
    let overflow = HttpBrokerResponse {
        status: 400,
        headers: BTreeMap::from([("x-should-retry".to_owned(), "true".to_owned())]),
        body: json!({
            "error": {
                "status": "INVALID_ARGUMENT",
                "message": "The input token count (1500000) exceeds the maximum number of tokens allowed (1048576)."
            }
        })
        .to_string()
        .into_bytes(),
        final_url: "https://aiplatform.googleapis.com".to_owned(),
        redirect_count: 0,
    };
    let broker = Arc::new(QueuedHttpBroker::new(vec![
        Ok(overflow.clone()),
        Ok(overflow),
    ]));
    let config = mock_config().with_retry_policy(two_fast_attempts());
    let provider = VertexGeminiProvider::new(config, broker.clone()).unwrap();

    let (tx, _rx) = mpsc::channel(8);
    let error = provider
        .stream_turn(user_text_plan("too long"), tx)
        .await
        .unwrap_err();
    assert!(
        matches!(
            error,
            SdkError::ProviderRejected {
                status: 400,
                retryable: false,
                context_overflow: true,
                ..
            }
        ),
        "{error:?}"
    );
    assert_eq!(broker.attempts(), 1);
}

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
async fn pre_response_connection_loss_retries_before_any_output() {
    let broker = Arc::new(QueuedHttpBroker::new(vec![
        Err(SdkError::connection_lost("connection refused")),
        Ok(HttpBrokerResponse {
            status: 200,
            headers: BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]),
            body: sse_text_reply("vtx_after_refusal", "Recovered").into_bytes(),
            final_url: "https://aiplatform.googleapis.com".to_owned(),
            redirect_count: 0,
        }),
    ]));
    let provider = VertexGeminiProvider::new(
        mock_config().with_retry_policy(
            RetryPolicy::default()
                .with_max_attempts(2)
                .with_base_delay(Duration::from_millis(1)),
        ),
        broker.clone(),
    )
    .unwrap();

    let (tx, rx) = mpsc::channel(16);
    let result = provider
        .stream_turn_typed(user_text_plan("retry refused connection"), tx)
        .await
        .expect("pre-response connection loss should retry");
    let events = drain_events(rx).await;

    assert_eq!(broker.attempts(), 2);
    assert_eq!(result.response_id.as_deref(), Some("vtx_after_refusal"));
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, ProviderEvent::RequestAcknowledged { .. }))
            .count(),
        1
    );
}

#[tokio::test]
async fn done_without_finish_reason_retries_pre_delta() {
    let incomplete = format!(
        "data: {}\n\ndata: [DONE]\n\n",
        json!({ "responseId": "vtx_missing_finish", "candidates": [] })
    );
    let headers = BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]);
    let broker = Arc::new(QueuedHttpBroker::new(vec![
        Ok(HttpBrokerResponse {
            status: 200,
            headers: headers.clone(),
            body: incomplete.into_bytes(),
            final_url: "https://aiplatform.googleapis.com".to_owned(),
            redirect_count: 0,
        }),
        Ok(HttpBrokerResponse {
            status: 200,
            headers,
            body: sse_text_reply("vtx_finish_retry", "Complete").into_bytes(),
            final_url: "https://aiplatform.googleapis.com".to_owned(),
            redirect_count: 0,
        }),
    ]));
    let provider = VertexGeminiProvider::new(
        mock_config().with_retry_policy(
            RetryPolicy::default()
                .with_max_attempts(2)
                .with_base_delay(Duration::from_millis(1)),
        ),
        broker.clone(),
    )
    .unwrap();

    let (tx, rx) = mpsc::channel(16);
    let result = provider
        .stream_turn_typed(user_text_plan("retry incomplete stream"), tx)
        .await
        .expect("incomplete pre-delta stream should retry");
    let events = drain_events(rx).await;

    assert_eq!(broker.attempts(), 2);
    assert_eq!(result.response_id.as_deref(), Some("vtx_finish_retry"));
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, ProviderEvent::RequestAcknowledged { .. }))
            .count(),
        1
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

#[tokio::test]
async fn benign_empty_completion_retries_and_falls_back_cleanly_when_budget_exhausted() {
    let fast_policy = RetryPolicy::default()
        .with_max_attempts(2)
        .with_base_delay(Duration::from_millis(1))
        .with_max_delay(Duration::from_millis(10))
        .with_max_total_wait(Duration::from_secs(1))
        .with_empty_completion_retries(2);

    let sse_headers = BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]);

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

#[tokio::test(start_paused = true)]
async fn in_band_stream_error_honors_google_retry_info_delay_deterministically() {
    let sse_headers = BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]);
    let in_band_retry_info = format!(
        "data: {}\n\n",
        json!({
            "error": {
                "code": 503,
                "status": "UNAVAILABLE",
                "message": "Model temporarily overloaded",
                "details": [{
                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                    "retryDelay": "14.4s"
                }]
            }
        })
    );

    let broker = Arc::new(QueuedHttpBroker::new(vec![
        Ok(HttpBrokerResponse {
            status: 200,
            headers: sse_headers.clone(),
            body: in_band_retry_info.into_bytes(),
            final_url: "https://aiplatform.googleapis.com".to_owned(),
            redirect_count: 0,
        }),
        Ok(HttpBrokerResponse {
            status: 200,
            headers: sse_headers,
            body: sse_text_reply("vtx_inband_retryinfo_ok", "Recovered after RetryInfo")
                .into_bytes(),
            final_url: "https://aiplatform.googleapis.com".to_owned(),
            redirect_count: 0,
        }),
    ]));

    let policy = RetryPolicy::default()
        .with_max_attempts(3)
        .with_base_delay(Duration::from_millis(50))
        .with_max_delay(Duration::from_secs(30))
        .with_max_total_wait(Duration::from_secs(60));
    let provider =
        VertexGeminiProvider::new(mock_config().with_retry_policy(policy), broker.clone()).unwrap();

    let start = tokio::time::Instant::now();
    let (tx, _rx) = mpsc::channel(16);
    let res = provider
        .stream_turn_typed(user_text_plan("retry info in stream"), tx)
        .await
        .expect("in-band UNAVAILABLE with RetryInfo must retry after 14.4s");
    let elapsed = start.elapsed();

    assert_eq!(broker.attempts(), 2);
    assert_eq!(res.response_id.as_deref(), Some("vtx_inband_retryinfo_ok"));
    assert_eq!(elapsed, Duration::from_millis(14_400));
}

#[tokio::test]
async fn http_status_and_in_band_errors_convert_to_provider_rejected_for_fallback_and_compaction() {
    let no_retry = RetryPolicy::no_retry();

    // 1. HTTP 429 preserves retryable=true and Retry-After for fallback scheduling.
    let broker_429 = Arc::new(QueuedHttpBroker::new(vec![Ok(HttpBrokerResponse {
        status: 429,
        headers: BTreeMap::from([("Retry-After".to_owned(), "7".to_owned())]),
        body: json!({
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "message": "Quota exceeded"
            }
        })
        .to_string()
        .into_bytes(),
        final_url: "https://aiplatform.googleapis.com".to_owned(),
        redirect_count: 0,
    })]));
    let provider_429 =
        VertexGeminiProvider::new(mock_config().with_retry_policy(no_retry), broker_429).unwrap();
    let (tx, _rx) = mpsc::channel(8);
    let err_429 = provider_429
        .stream_turn(user_text_plan("429 fallback"), tx)
        .await
        .expect_err("429 must fail via Provider::stream_turn");
    assert!(
        matches!(
            err_429,
            SdkError::ProviderRejected {
                status: 429,
                retryable: true,
                retry_after: Some(delay),
                context_overflow: false,
                ..
            } if delay == Duration::from_secs(7)
        ),
        "expected retryable ProviderRejected(429, 7s), got {err_429:?}"
    );

    // 2. HTTP 503 with google.rpc.RetryInfo preserves retryable=true and RetryInfo delay.
    let broker_503 = Arc::new(QueuedHttpBroker::new(vec![Ok(HttpBrokerResponse {
        status: 503,
        headers: BTreeMap::new(),
        body: json!({
            "error": {
                "code": 503,
                "status": "UNAVAILABLE",
                "message": "Service temporarily unavailable",
                "details": [{
                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                    "retryDelay": "14.4s"
                }]
            }
        })
        .to_string()
        .into_bytes(),
        final_url: "https://aiplatform.googleapis.com".to_owned(),
        redirect_count: 0,
    })]));
    let provider_503 =
        VertexGeminiProvider::new(mock_config().with_retry_policy(no_retry), broker_503).unwrap();
    let (tx, _rx) = mpsc::channel(8);
    let err_503 = provider_503
        .stream_turn(user_text_plan("503 fallback"), tx)
        .await
        .expect_err("503 must fail via Provider::stream_turn");
    assert!(
        matches!(
            err_503,
            SdkError::ProviderRejected {
                status: 503,
                retryable: true,
                retry_after: Some(delay),
                context_overflow: false,
                ..
            } if delay == Duration::from_millis(14_400)
        ),
        "expected retryable ProviderRejected(503, 14.4s), got {err_503:?}"
    );

    // 3. HTTP 400 token-limit error sets context_overflow=true so runtime triggers compaction.
    let broker_overflow = Arc::new(QueuedHttpBroker::new(vec![Ok(HttpBrokerResponse {
        status: 400,
        headers: BTreeMap::new(),
        body: json!({
            "error": {
                "code": 400,
                "status": "INVALID_ARGUMENT",
                "message": "The input token count (1500000) exceeds the maximum number of tokens allowed (1048576)."
            }
        })
        .to_string()
        .into_bytes(),
        final_url: "https://aiplatform.googleapis.com".to_owned(),
        redirect_count: 0,
    })]));
    let provider_overflow =
        VertexGeminiProvider::new(mock_config().with_retry_policy(no_retry), broker_overflow)
            .unwrap();
    let (tx, _rx) = mpsc::channel(8);
    let err_overflow = provider_overflow
        .stream_turn(user_text_plan("400 overflow"), tx)
        .await
        .expect_err("400 overflow must fail");
    assert!(
        matches!(
            err_overflow,
            SdkError::ProviderRejected {
                status: 400,
                retryable: false,
                retry_after: None,
                context_overflow: true,
                ..
            }
        ),
        "expected context_overflow=true ProviderRejected(400), got {err_overflow:?}"
    );

    // 4. Non-overflow HTTP 400 keeps context_overflow=false.
    let broker_bad_req = Arc::new(QueuedHttpBroker::new(vec![Ok(HttpBrokerResponse {
        status: 400,
        headers: BTreeMap::new(),
        body: json!({
            "error": {
                "code": 400,
                "status": "INVALID_ARGUMENT",
                "message": "Invalid JSON payload received at contents[0]"
            }
        })
        .to_string()
        .into_bytes(),
        final_url: "https://aiplatform.googleapis.com".to_owned(),
        redirect_count: 0,
    })]));
    let provider_bad_req =
        VertexGeminiProvider::new(mock_config().with_retry_policy(no_retry), broker_bad_req)
            .unwrap();
    let (tx, _rx) = mpsc::channel(8);
    let err_bad_req = provider_bad_req
        .stream_turn(user_text_plan("400 bad request"), tx)
        .await
        .expect_err("400 bad request must fail");
    assert!(
        matches!(
            err_bad_req,
            SdkError::ProviderRejected {
                status: 400,
                retryable: false,
                retry_after: None,
                context_overflow: false,
                ..
            }
        ),
        "expected context_overflow=false ProviderRejected(400), got {err_bad_req:?}"
    );

    // 5. In-band SSE UNAVAILABLE error converts to retryable ProviderRejected(503) with RetryInfo.
    let sse_headers = BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]);
    let in_band_unavail = format!(
        "data: {}\n\n",
        json!({
            "error": {
                "status": "UNAVAILABLE",
                "message": "Transient backend error",
                "details": [{
                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                    "retryDelay": "3.5s"
                }]
            }
        })
    );
    let broker_inband_503 = Arc::new(QueuedHttpBroker::new(vec![Ok(HttpBrokerResponse {
        status: 200,
        headers: sse_headers.clone(),
        body: in_band_unavail.into_bytes(),
        final_url: "https://aiplatform.googleapis.com".to_owned(),
        redirect_count: 0,
    })]));
    let provider_inband_503 =
        VertexGeminiProvider::new(mock_config().with_retry_policy(no_retry), broker_inband_503)
            .unwrap();
    let (tx, _rx) = mpsc::channel(8);
    let err_inband_503 = provider_inband_503
        .stream_turn(user_text_plan("in-band UNAVAILABLE"), tx)
        .await
        .expect_err("in-band UNAVAILABLE must fail");
    assert!(
        matches!(
            err_inband_503,
            SdkError::ProviderRejected {
                status: 503,
                retryable: true,
                retry_after: Some(delay),
                context_overflow: false,
                ..
            } if delay == Duration::from_millis(3_500)
        ),
        "expected retryable ProviderRejected(503, 3.5s) for in-band error, got {err_inband_503:?}"
    );

    // 6. In-band SSE INVALID_ARGUMENT overflow error converts to ProviderRejected(400, context_overflow=true).
    let in_band_overflow = format!(
        "data: {}\n\n",
        json!({
            "error": {
                "status": "INVALID_ARGUMENT",
                "message": "Input token count exceeds model context window"
            }
        })
    );
    let broker_inband_overflow = Arc::new(QueuedHttpBroker::new(vec![Ok(HttpBrokerResponse {
        status: 200,
        headers: sse_headers,
        body: in_band_overflow.into_bytes(),
        final_url: "https://aiplatform.googleapis.com".to_owned(),
        redirect_count: 0,
    })]));
    let provider_inband_overflow = VertexGeminiProvider::new(
        mock_config().with_retry_policy(no_retry),
        broker_inband_overflow,
    )
    .unwrap();
    let (tx, _rx) = mpsc::channel(8);
    let err_inband_overflow = provider_inband_overflow
        .stream_turn(user_text_plan("in-band overflow"), tx)
        .await
        .expect_err("in-band overflow must fail");
    assert!(
        matches!(
            err_inband_overflow,
            SdkError::ProviderRejected {
                status: 400,
                retryable: false,
                retry_after: None,
                context_overflow: true,
                ..
            }
        ),
        "expected context_overflow=true ProviderRejected(400) for in-band error, got {err_inband_overflow:?}"
    );
}

#[test]
fn in_band_error_names_have_the_http_status_of_the_google_api() {
    for (code, expected) in [
        ("FAILED_PRECONDITION", 400),
        ("OUT_OF_RANGE", 400),
        ("ABORTED", 409),
        ("ALREADY_EXISTS", 409),
        ("CANCELLED", 499),
        ("UNIMPLEMENTED", 501),
        ("INTERNAL", 500),
    ] {
        let error = SdkError::from(VertexError::ProviderResponseFailed {
            code: Some(code.to_owned()),
            message: "refused".to_owned(),
            retry_after: None,
        });
        assert!(
            matches!(error, SdkError::ProviderRejected { status, .. } if status == expected),
            "{code}: {error:?}"
        );
    }
}

#[tokio::test]
async fn only_unterminated_truncated_frames_retry_before_output() {
    for (tail, retry) in [
        (&b"data: {\"candidates\":[{\"con"[..], true),
        (b"data: {\"text\":\"\xe2\x82", true),
        (b"data: {\"candidates\":[{\"con\n\n", false),
        (b"data: {\"candidates\":[{\"con\r\r", false),
        (b"data: {\"candidates\":[{\"con\r\n\r", false),
        (b"data: \xff", false),
        (b"data: {\"text\":\"\xe2\x82\r", false),
        (b"data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"visible\"}]}}]}\n\ndata: {", false),
        (
            b"data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"visible\"}]}}]}\n\ndata: \xe2\x82",
            false,
        ),
        (b"data: {bad}", false),
        (
            b"data: {\"candidates\":[{\"finishReason\":\"STOP\"}]}\n\ndata: {",
            false,
        ),
        (
            b"data: {\"candidates\":[{\"finishReason\":\"STOP\"}]}\n\ndata: \xe2\x82",
            false,
        ),
    ] {
        let stream = |body: Vec<u8>| ScriptedStream {
            status: 200,
            headers: BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]),
            chunks: vec![Ok(body)],
        };
        let broker = Arc::new(QueuedStreamBroker::new(vec![
            stream(tail.to_vec()),
            stream(sse_text_reply("recovered", "done").into_bytes()),
        ]));
        let policy = RetryPolicy::default()
            .with_max_attempts(2)
            .with_base_delay(Duration::from_millis(1));
        let provider =
            VertexGeminiProvider::new(mock_config().with_retry_policy(policy), broker.clone())
                .unwrap();
        let (tx, _rx) = mpsc::channel(32);
        let result = provider
            .stream_turn_typed(user_text_plan("cut frame"), tx)
            .await;

        assert_eq!(result.is_ok(), retry, "{tail:?}: {result:?}");
        assert_eq!(broker.attempts(), if retry { 2 } else { 1 });
        let complete_cr_frame = tail.ends_with(b"\r\r") || tail.ends_with(b"\r\n\r");
        if complete_cr_frame {
            assert!(
                matches!(&result, Err(VertexError::MalformedResponse(_))),
                "{tail:?}: {result:?}"
            );
        }
    }
}
