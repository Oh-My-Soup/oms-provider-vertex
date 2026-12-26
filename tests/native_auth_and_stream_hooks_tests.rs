//! Behavior-named integration and security tests for `oms-provider-vertex`:
//! - Native 5-tier GCP auth chain (`VertexAuthChain` & `VertexAuthBroker`) with strict
//!   `ScopedHttpCredentialBroker` registration, `RedirectPolicy::DenyAll`, pure-Rust RS256 JWT
//!   signing with generated RSA keys, ADC refresh-token exchange, opt-in bounded `gcloud` CLI
//!   and GCE metadata server fallbacks, and secret redaction
//! - Gemini `thinkingBudget` (`off: 0`, effort-clamped budgets), `ServiceTier`, and
//!   `CacheRetention` request mappings
//! - Optional `StreamMarkupHealer` and `ThinkingLoopDetector` stream hooks

#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    fmt::Write as _,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use oms_contracts::{
    AttemptId, AuthorizationDomain, BranchId, CacheRetention, CanonicalMessage, CapabilityEpoch,
    ContentBlock, ContentDigest, EffortPolicy, HttpBrokerRequest, HttpBrokerResponse, LeaseEpoch,
    MessageRole, ModelRequestOptions, PolicyEpoch, ProviderAccountAffinity, ProviderEvent,
    ProviderRequestPlan, RedirectPolicy, RunId, SecretHandleId, ServiceTier, SessionId,
    ThinkingEffort, TurnId,
};
use oms_provider_support::{MAX_SSE_BODY_BYTES, MAX_SSE_LINE_BYTES};
use oms_provider_vertex::{
    Clock, EncodeOptions, FixedClock, GEMINI_25_BUDGET_HIGH, GEMINI_25_BUDGET_LOW,
    GEMINI_25_BUDGET_MEDIUM, GEMINI_25_BUDGET_MINIMAL, GEMINI_25_BUDGET_OFF,
    InMemoryReplayPayloadStore, LogicalCallIdAllocator, MapVertexEnv, ParseContext,
    ProcessCommandRunner, ReqwestVertexAuthTransport, RetryPolicy, StreamHealConfig, SystemClock,
    ThinkingLoopConfig, VertexAuthBroker, VertexAuthChain, VertexAuthChainOptions,
    VertexAuthHttpRequest, VertexAuthHttpResponse, VertexAuthSource, VertexAuthTransport,
    VertexBrokerRegistration, VertexCacheRetentionPlan, VertexCommandOutput, VertexCommandRunner,
    VertexEnv, VertexError, VertexGeminiConfig, VertexGeminiProvider, VertexLocation,
    VertexServiceTier, VertexSignedBlocksPayload, VertexSignedPartKind, VertexSignedSegment,
    VertexSseParser, VertexStreamHooks, VertexThinkingConfig, VertexThinkingLevel,
    clamp_vertex_effort, default_adc_credentials_path, encode_vertex_request,
    encode_vertex_request_with_options, gemini_25_thinking_budget_for_effort,
    load_verified_payload, map_vertex_service_tier_header, parse_adc_credentials_json,
    parse_vertex_body_with_hooks, parse_vertex_chunks_with_hooks, parse_vertex_stream_with_hooks,
    resolve_gemini_25_thinking_budget, resolve_vertex_cache_retention,
    resolve_vertex_thinking_config, sign_service_account_jwt,
};
use oms_sdk::{HttpCredentialBroker, Provider, SdkError};
use oms_security_runtime::{
    LiveEpochFence, ProtectedSecret, ScopedHttpCredentialBroker, StreamingLiteralRedactor,
};
use pkcs8::{EncodePrivateKey as _, LineEnding};
use rand::{SeedableRng as _, rngs::StdRng};
use rsa::{
    RsaPrivateKey, RsaPublicKey,
    pkcs1v15::{Signature as RsaSignature, VerifyingKey},
    signature::Verifier as _,
};
use serde_json::{Value, json};
use sha2::Sha256;
use tempfile::TempDir;
use tokio::{
    io::{AsyncReadExt as _, AsyncWriteExt as _},
    net::{TcpListener, TcpStream},
    sync::mpsc,
};
use url::form_urlencoded;
use zeroize::Zeroizing;

struct TestRsaKeyMaterial {
    private_pem: String,
    public_key: RsaPublicKey,
}

fn generated_rsa_keypair() -> &'static TestRsaKeyMaterial {
    static KEYPAIR: OnceLock<TestRsaKeyMaterial> = OnceLock::new();
    KEYPAIR.get_or_init(|| {
        let mut rng = StdRng::seed_from_u64(0x5EED_CAFE_1234_5678);
        let private_key =
            RsaPrivateKey::new(&mut rng, 2048).expect("generate 2048-bit test RSA key");
        let public_key = private_key.to_public_key();
        let private_pem = private_key
            .to_pkcs8_pem(LineEnding::LF)
            .expect("encode PKCS#8 PEM")
            .to_string();
        TestRsaKeyMaterial {
            private_pem,
            public_key,
        }
    })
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

fn user_plan(model: &str, text: &str) -> ProviderRequestPlan {
    ProviderRequestPlan {
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        run_id: RunId::initial(),
        turn_id: TurnId::new(1),
        attempt_id: AttemptId::initial(),
        model: model.to_owned(),
        messages: vec![CanonicalMessage {
            entry_id: 1,
            parent_entry_id: None,
            turn_id: TurnId::new(1),
            role: MessageRole::User,
            content: vec![ContentBlock::Text {
                text: text.to_owned(),
            }],
            created_at_unix_ms: 1_700_800_000_000,
            injection_receipts: Vec::new(),
        }],
        tools: Vec::new(),
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: None,
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("domain-vertex-parity").unwrap(),
        plan_digest: ContentDigest::sha256_of(b"vertex-parity-plan"),
    }
}

fn sse_text_reply(response_id: &str, text: &str) -> String {
    let chunk = json!({
        "responseId": response_id,
        "candidates": [{
            "content": { "role": "model", "parts": [{ "text": text }] },
            "finishReason": "STOP"
        }],
        "usageMetadata": {
            "promptTokenCount": 12,
            "candidatesTokenCount": 5,
            "totalTokenCount": 17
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

struct MockCommandRunner {
    calls: Mutex<Vec<(String, Vec<String>)>>,
    response: Mutex<Result<VertexCommandOutput, VertexError>>,
}

impl MockCommandRunner {
    fn returning(output: Result<VertexCommandOutput, VertexError>) -> Self {
        Self {
            calls: Mutex::new(Vec::new()),
            response: Mutex::new(output),
        }
    }

    fn call_count(&self) -> usize {
        self.calls.lock().unwrap().len()
    }

    fn last_call(&self) -> Option<(String, Vec<String>)> {
        self.calls.lock().unwrap().last().cloned()
    }
}

#[async_trait]
impl VertexCommandRunner for MockCommandRunner {
    async fn run(
        &self,
        program: &str,
        args: &[&str],
        _timeout: Duration,
    ) -> Result<VertexCommandOutput, VertexError> {
        self.calls.lock().unwrap().push((
            program.to_owned(),
            args.iter().map(|arg| (*arg).to_owned()).collect(),
        ));
        self.response.lock().unwrap().clone()
    }
}

struct MockAuthTransport {
    requests: Mutex<Vec<VertexAuthHttpRequest>>,
    response: Mutex<Result<VertexAuthHttpResponse, VertexError>>,
}

impl MockAuthTransport {
    fn returning(resp: Result<VertexAuthHttpResponse, VertexError>) -> Self {
        Self {
            requests: Mutex::new(Vec::new()),
            response: Mutex::new(resp),
        }
    }

    fn request_count(&self) -> usize {
        self.requests.lock().unwrap().len()
    }
}

#[async_trait]
impl VertexAuthTransport for MockAuthTransport {
    async fn send(
        &self,
        req: VertexAuthHttpRequest,
    ) -> Result<VertexAuthHttpResponse, VertexError> {
        self.requests.lock().unwrap().push(req);
        self.response.lock().unwrap().clone()
    }
}

struct StaticResponseBroker {
    responses: Mutex<Vec<HttpBrokerResponse>>,
    attempts: AtomicUsize,
}

impl StaticResponseBroker {
    fn new(responses: Vec<HttpBrokerResponse>) -> Self {
        Self {
            responses: Mutex::new(responses),
            attempts: AtomicUsize::new(0),
        }
    }

    fn attempts(&self) -> usize {
        self.attempts.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl HttpCredentialBroker for StaticResponseBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        self.attempts.fetch_add(1, Ordering::SeqCst);
        Ok(self.responses.lock().unwrap().remove(0))
    }
}

// ============================================================================
// 1. Native GCP Auth Chain Precedence, RS256 JWT Signing, ADC Refresh, CLI, GCE
// ============================================================================

#[tokio::test]
async fn explicit_env_oauth_token_takes_highest_precedence_and_registers_via_scoped_broker() {
    let dir = TempDir::new().expect("tempdir");
    let sa_path = dir.path().join("sa.json");
    std::fs::write(&sa_path, r#"{"type":"service_account","client_email":"a@b.iam.gserviceaccount.com","private_key":"unused"}"#)
        .expect("write sa");

    let env_token = "ya29.ENV_TOP_PRIORITY_TOKEN_SECRET_VALUE";
    let env = Arc::new(
        MapVertexEnv::new()
            .with_var("GOOGLE_OAUTH_ACCESS_TOKEN", env_token)
            .with_var("VERTEX_ACCESS_TOKEN", "ya29.LOWER_ALIAS_IGNORED")
            .with_var("GOOGLE_APPLICATION_CREDENTIALS", sa_path.to_string_lossy())
            .with_home_dir(dir.path()),
    );
    let mock_http = Arc::new(MockAuthTransport::returning(Err(VertexError::Auth(
        "HTTP transport must not be invoked when env token is set".to_owned(),
    ))));
    let mock_cmd = Arc::new(MockCommandRunner::returning(Err(VertexError::Auth(
        "gcloud CLI must not be invoked when env token is set".to_owned(),
    ))));

    let chain = Arc::new(VertexAuthChain::new(
        env,
        mock_http.clone(),
        mock_cmd.clone(),
        Arc::new(SystemClock),
        VertexAuthChainOptions::new()
            .with_allow_gcloud_cli(true)
            .with_allow_gce_metadata(true),
    ));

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
            sse_text_reply("vtx_env_ok", "Authenticated via env token.").as_bytes(),
        )
        .await;
    });

    let config = VertexGeminiConfig::new(
        "gcp-env-proj",
        VertexLocation::Global,
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-env").unwrap(),
        SecretHandleId::new("vertex-env-handle").unwrap(),
    )
    .with_endpoint_override(format!("http://{addr}/v1"));

    let registration = VertexBrokerRegistration::for_config(&config).expect("registration");
    let scoped_broker =
        Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap());
    let metadata = chain
        .resolve_into_broker(&scoped_broker, &registration)
        .await
        .expect("resolve env token into scoped broker");

    assert_eq!(
        metadata.source,
        VertexAuthSource::EnvToken {
            var_name: "GOOGLE_OAUTH_ACCESS_TOKEN".to_owned(),
        }
    );
    assert_eq!(mock_http.request_count(), 0);
    assert_eq!(mock_cmd.call_count(), 0);

    let provider = VertexGeminiProvider::new(config, scoped_broker).unwrap();
    let (tx, _rx) = mpsc::channel(16);
    let result = provider
        .stream_turn(user_plan("gemini-2.5-pro", "hello"), tx)
        .await
        .expect("turn succeeds with brokered env token");
    server.await.expect("server join");

    assert_eq!(result.response_id.as_deref(), Some("vtx_env_ok"));
    {
        let reqs = captured.lock().unwrap();
        assert_eq!(reqs.len(), 1);
        assert_eq!(
            reqs[0].headers.get("authorization").map(String::as_str),
            Some(format!("Bearer {env_token}").as_str())
        );
    }

    // Control characters in env token fail closed.
    let bad_env = Arc::new(
        MapVertexEnv::new().with_var("GOOGLE_OAUTH_ACCESS_TOKEN", "ya29.injected\r\nX-Evil: true"),
    );
    let bad_chain = VertexAuthChain::new(
        bad_env,
        mock_http,
        mock_cmd,
        Arc::new(SystemClock),
        VertexAuthChainOptions::new(),
    );
    let err = bad_chain.resolve().await.unwrap_err();
    assert!(matches!(err, VertexError::Auth(_)));
    assert!(!err.to_string().contains("X-Evil"));
}

#[tokio::test]
async fn service_account_json_signs_verifiable_rs_jwt_and_exchanges_bearer_token_over_http() {
    let rsa_material = generated_rsa_keypair();
    let dir = TempDir::new().expect("tempdir");
    let sa_path = dir.path().join("service-account.json");
    let client_email = "vertex-runner@my-gcp-project.iam.gserviceaccount.com";
    let key_id = "kid-generated-key-alpha";
    let exchanged_token = "ya29.SA_EXCHANGED_BEARER_SECRET_ALPHA";

    let sa_json = json!({
        "type": "service_account",
        "project_id": "my-gcp-project",
        "private_key_id": key_id,
        "private_key": rsa_material.private_pem,
        "client_email": client_email,
        "token_uri": "https://oauth2.googleapis.com/token"
    });
    std::fs::write(&sa_path, serde_json::to_vec(&sa_json).unwrap()).expect("write sa json");

    // Local mock OAuth2 token server + local mock Vertex Gemini server.
    let oauth_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind oauth");
    let oauth_addr = oauth_listener.local_addr().expect("oauth addr");
    let oauth_url = format!("http://{oauth_addr}/token");
    let captured_oauth = Arc::new(Mutex::new(Vec::<CapturedHttpRequest>::new()));
    let captured_oauth_srv = captured_oauth.clone();

    let oauth_server = tokio::spawn(async move {
        for idx in 0..2 {
            let (mut stream, _) = oauth_listener.accept().await.expect("accept oauth");
            let req = read_http_request(&mut stream).await;
            captured_oauth_srv.lock().unwrap().push(req);
            let token_body = if idx == 0 {
                json!({
                    "access_token": exchanged_token,
                    "expires_in": 3600,
                    "token_type": "Bearer"
                })
            } else {
                json!({
                    "access_token": "ya29.SA_REFRESHED_BEARER_SECRET_BETA",
                    "expires_in": 3600,
                    "token_type": "Bearer"
                })
            };
            write_http_response(
                &mut stream,
                "200 OK",
                "application/json",
                &[],
                token_body.to_string().as_bytes(),
            )
            .await;
        }
    });

    let vertex_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind vertex");
    let vertex_addr = vertex_listener.local_addr().expect("vertex addr");
    let captured_vertex = Arc::new(Mutex::new(Vec::<CapturedHttpRequest>::new()));
    let captured_vertex_srv = captured_vertex.clone();

    let vertex_server = tokio::spawn(async move {
        for reply_id in ["vtx_sa_first", "vtx_sa_cached", "vtx_sa_refreshed"] {
            let (mut stream, _) = vertex_listener.accept().await.expect("accept vertex");
            let req = read_http_request(&mut stream).await;
            captured_vertex_srv.lock().unwrap().push(req);
            write_http_response(
                &mut stream,
                "200 OK",
                "text/event-stream; charset=utf-8",
                &[],
                sse_text_reply(reply_id, "SA authenticated.").as_bytes(),
            )
            .await;
        }
    });

    let env = Arc::new(
        MapVertexEnv::new()
            .with_var("GOOGLE_APPLICATION_CREDENTIALS", sa_path.to_string_lossy())
            .with_home_dir(dir.path()),
    );
    let shared_redactor = StreamingLiteralRedactor::with_default_limit(Vec::new()).unwrap();
    let redactor_probe = shared_redactor.clone();

    let chain = Arc::new(
        VertexAuthChain::new(
            env,
            Arc::new(ReqwestVertexAuthTransport::new().unwrap()),
            Arc::new(ProcessCommandRunner),
            Arc::new(SystemClock),
            VertexAuthChainOptions::new().with_oauth_token_url_override(&oauth_url),
        )
        .with_secret_redactor(shared_redactor.clone()),
    );

    let config = VertexGeminiConfig::new(
        "my-gcp-project",
        VertexLocation::parse("us-central1").unwrap(),
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-sa").unwrap(),
        SecretHandleId::new("vertex-sa-handle").unwrap(),
    )
    .with_endpoint_override(format!("http://{vertex_addr}/v1"));

    let registration = VertexBrokerRegistration::for_config(&config).unwrap();
    let scoped_broker = Arc::new(
        ScopedHttpCredentialBroker::new(LiveEpochFence::initial())
            .unwrap()
            .with_redactor(shared_redactor)
            .unwrap(),
    );
    let auth_broker = Arc::new(VertexAuthBroker::new(
        chain.clone(),
        scoped_broker,
        registration,
    ));

    let provider = VertexGeminiProvider::new(config, auth_broker.clone()).unwrap();

    // First turn exchanges RS256 JWT for token alpha; second turn reuses cache; third invalidates & refreshes.
    let (tx_a, _rx_a) = mpsc::channel(16);
    provider
        .stream_turn(user_plan("gemini-2.5-pro", "first"), tx_a)
        .await
        .expect("first SA turn");

    let (tx_b, _rx_b) = mpsc::channel(16);
    provider
        .stream_turn(user_plan("gemini-2.5-pro", "cached"), tx_b)
        .await
        .expect("cached SA turn");

    assert!(auth_broker.invalidate_token().await);
    let (tx_c, _rx_c) = mpsc::channel(16);
    provider
        .stream_turn(user_plan("gemini-2.5-pro", "refreshed"), tx_c)
        .await
        .expect("refreshed SA turn");

    oauth_server.await.expect("oauth server join");
    vertex_server.await.expect("vertex server join");

    // Verify OAuth2 server was called exactly twice (initial + post-invalidation refresh).
    let oauth_reqs = captured_oauth.lock().unwrap();
    assert_eq!(oauth_reqs.len(), 2);
    assert_eq!(oauth_reqs[0].request_line, "POST /token HTTP/1.1");
    assert_eq!(
        oauth_reqs[0]
            .headers
            .get("content-type")
            .map(String::as_str),
        Some("application/x-www-form-urlencoded")
    );

    let form_pairs: BTreeMap<String, String> = form_urlencoded::parse(&oauth_reqs[0].body)
        .into_owned()
        .collect();
    assert_eq!(
        form_pairs.get("grant_type").map(String::as_str),
        Some("urn:ietf:params:oauth:grant-type:jwt-bearer")
    );
    let assertion = form_pairs
        .get("assertion")
        .expect("form body must carry JWT assertion");

    // Cryptographically verify header, claims, and RS256 signature against test RSA public key.
    let segments: Vec<&str> = assertion.split('.').collect();
    assert_eq!(segments.len(), 3, "compact JWT must have 3 dot segments");
    let header_json: Value =
        serde_json::from_slice(&URL_SAFE_NO_PAD.decode(segments[0]).unwrap()).unwrap();
    let claims_json: Value =
        serde_json::from_slice(&URL_SAFE_NO_PAD.decode(segments[1]).unwrap()).unwrap();
    let sig_bytes = URL_SAFE_NO_PAD.decode(segments[2]).unwrap();

    assert_eq!(header_json["alg"], json!("RS256"));
    assert_eq!(header_json["typ"], json!("JWT"));
    assert_eq!(header_json["kid"], json!(key_id));
    assert_eq!(claims_json["iss"], json!(client_email));
    assert_eq!(
        claims_json["scope"],
        json!("https://www.googleapis.com/auth/cloud-platform")
    );
    assert_eq!(claims_json["aud"], json!(oauth_url));
    let iat = claims_json["iat"].as_u64().unwrap();
    let exp = claims_json["exp"].as_u64().unwrap();
    assert_eq!(exp.saturating_sub(iat), 3600);

    let verifying_key = VerifyingKey::<Sha256>::new(rsa_material.public_key.clone());
    let rsa_sig = RsaSignature::try_from(sig_bytes.as_slice()).expect("valid RS256 sig bytes");
    let signing_input = format!("{}.{}", segments[0], segments[1]);
    verifying_key
        .verify(signing_input.as_bytes(), &rsa_sig)
        .expect("RS256 JWT signature must verify cleanly against test public key");

    // Verify Vertex server received alpha, cached alpha, then refreshed beta tokens.
    let vertex_reqs = captured_vertex.lock().unwrap();
    assert_eq!(vertex_reqs.len(), 3);
    assert_eq!(
        vertex_reqs[0]
            .headers
            .get("authorization")
            .map(String::as_str),
        Some(format!("Bearer {exchanged_token}").as_str())
    );
    assert_eq!(
        vertex_reqs[1]
            .headers
            .get("authorization")
            .map(String::as_str),
        Some(format!("Bearer {exchanged_token}").as_str())
    );
    assert_eq!(
        vertex_reqs[2]
            .headers
            .get("authorization")
            .map(String::as_str),
        Some("Bearer ya29.SA_REFRESHED_BEARER_SECRET_BETA")
    );

    // Verify both tokens and the signed JWT assertion were registered in the session redactor.
    let probe = format!("tok={exchanged_token} jwt={assertion}");
    let redacted = String::from_utf8(redactor_probe.redact_bytes(probe.as_bytes())).unwrap();
    assert!(!redacted.contains(exchanged_token));
    assert!(!redacted.contains(assertion));
}

#[tokio::test]
async fn service_account_missing_file_untrusted_token_uri_and_oauth_redirect_fail_closed() {
    let dir = TempDir::new().expect("tempdir");
    let missing_path = dir.path().join("does-not-exist.json");

    // 1. Missing GOOGLE_APPLICATION_CREDENTIALS fails closed even when ADC / CLI / GCE exist.
    let adc_dir = dir.path().join(".config").join("gcloud");
    std::fs::create_dir_all(&adc_dir).unwrap();
    std::fs::write(
        adc_dir.join("application_default_credentials.json"),
        json!({
            "type": "authorized_user",
            "client_id": "cid",
            "client_secret": "csec-should-never-run",
            "refresh_token": "rtok-should-never-run"
        })
        .to_string(),
    )
    .unwrap();

    let missing_chain = VertexAuthChain::new(
        Arc::new(
            MapVertexEnv::new()
                .with_var(
                    "GOOGLE_APPLICATION_CREDENTIALS",
                    missing_path.to_string_lossy(),
                )
                .with_home_dir(dir.path()),
        ),
        Arc::new(MockAuthTransport::returning(Err(VertexError::Auth(
            "transport should not run".to_owned(),
        )))),
        Arc::new(MockCommandRunner::returning(Ok(VertexCommandOutput {
            success: true,
            exit_code: Some(0),
            stdout: Zeroizing::new("ya29.should_not_use".to_owned()),
            stderr: String::new(),
        }))),
        Arc::new(SystemClock),
        VertexAuthChainOptions::new()
            .with_allow_gcloud_cli(true)
            .with_allow_gce_metadata(true),
    );
    let missing_err = missing_chain.resolve().await.unwrap_err();
    assert!(matches!(missing_err, VertexError::Auth(_)));
    assert!(missing_err.to_string().contains("missing file"));

    // 2. Untrusted non-Google `token_uri` inside SA JSON fails closed (SSRF defense).
    let rsa_material = generated_rsa_keypair();
    let evil_sa_path = dir.path().join("evil-uri-sa.json");
    std::fs::write(
        &evil_sa_path,
        json!({
            "type": "service_account",
            "client_email": "sa@proj.iam.gserviceaccount.com",
            "private_key": rsa_material.private_pem,
            "token_uri": "https://attacker.example/steal-jwt"
        })
        .to_string(),
    )
    .unwrap();
    let untrusted_chain = VertexAuthChain::new(
        Arc::new(MapVertexEnv::new().with_var(
            "GOOGLE_APPLICATION_CREDENTIALS",
            evil_sa_path.to_string_lossy(),
        )),
        Arc::new(MockAuthTransport::returning(Err(VertexError::Auth(
            "must not send to untrusted host".to_owned(),
        )))),
        Arc::new(ProcessCommandRunner),
        Arc::new(SystemClock),
        VertexAuthChainOptions::new(),
    );
    let untrusted_err = untrusted_chain.resolve().await.unwrap_err();
    assert!(matches!(untrusted_err, VertexError::Auth(_)));
    assert!(untrusted_err.to_string().contains("untrusted"));

    // 3. OAuth2 HTTP 302 redirect is strictly denied (RedirectPolicy::DenyAll) without contacting target.
    let evil_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind evil");
    let evil_addr = evil_listener.local_addr().expect("evil addr");
    let evil_hit = Arc::new(AtomicBool::new(false));
    let evil_hit_srv = evil_hit.clone();
    let evil_srv = tokio::spawn(async move {
        if let Ok(Ok(_)) =
            tokio::time::timeout(Duration::from_millis(150), evil_listener.accept()).await
        {
            evil_hit_srv.store(true, Ordering::SeqCst);
        }
    });

    let redirect_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind redir");
    let redirect_addr = redirect_listener.local_addr().expect("redir addr");
    let redirect_target = format!("http://{evil_addr}/capture");
    let redir_srv = tokio::spawn(async move {
        let (mut stream, _) = redirect_listener.accept().await.expect("accept redir");
        let _req = read_http_request(&mut stream).await;
        write_http_response(
            &mut stream,
            "302 Found",
            "text/plain",
            &[("Location", &redirect_target)],
            b"redirecting",
        )
        .await;
    });

    let valid_sa_path = dir.path().join("valid-sa.json");
    std::fs::write(
        &valid_sa_path,
        json!({
            "type": "service_account",
            "client_email": "sa@proj.iam.gserviceaccount.com",
            "private_key": rsa_material.private_pem
        })
        .to_string(),
    )
    .unwrap();
    let redirect_chain = VertexAuthChain::new(
        Arc::new(MapVertexEnv::new().with_var(
            "GOOGLE_APPLICATION_CREDENTIALS",
            valid_sa_path.to_string_lossy(),
        )),
        Arc::new(ReqwestVertexAuthTransport::new().unwrap()),
        Arc::new(ProcessCommandRunner),
        Arc::new(SystemClock),
        VertexAuthChainOptions::new()
            .with_oauth_token_url_override(format!("http://{redirect_addr}/token")),
    );
    let redirect_err = redirect_chain.resolve().await.unwrap_err();
    redir_srv.await.expect("redir server join");
    evil_srv.await.expect("evil server join");

    assert!(matches!(redirect_err, VertexError::Auth(_)));
    assert!(redirect_err.to_string().contains("redirect"));
    assert!(
        !evil_hit.load(Ordering::SeqCst),
        "RedirectPolicy::DenyAll must prevent contacting the redirect target"
    );
}

#[tokio::test]
async fn authorized_user_adc_file_exchanges_refresh_token_and_preserves_quota_project() {
    let dir = TempDir::new().expect("tempdir");
    let adc_dir = dir.path().join(".config").join("gcloud");
    std::fs::create_dir_all(&adc_dir).unwrap();
    let adc_path = adc_dir.join("application_default_credentials.json");

    let client_id = "123456-adc-client.apps.googleusercontent.com";
    let client_secret = "GOCSPX-ADC_CLIENT_SECRET_SENSITIVE";
    let refresh_token = "1//ADC_REFRESH_TOKEN_SENSITIVE";
    let refreshed_access = "ya29.ADC_REFRESHED_ACCESS_TOKEN_SECRET";

    std::fs::write(
        &adc_path,
        json!({
            "type": "authorized_user",
            "client_id": client_id,
            "client_secret": client_secret,
            "refresh_token": refresh_token,
            "quota_project_id": "gcp-quota-proj"
        })
        .to_string(),
    )
    .unwrap();

    let oauth_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind oauth");
    let oauth_addr = oauth_listener.local_addr().expect("oauth addr");
    let captured_oauth = Arc::new(Mutex::new(Vec::<CapturedHttpRequest>::new()));
    let captured_oauth_srv = captured_oauth.clone();

    let oauth_srv = tokio::spawn(async move {
        let (mut stream, _) = oauth_listener.accept().await.expect("accept");
        let req = read_http_request(&mut stream).await;
        captured_oauth_srv.lock().unwrap().push(req);
        write_http_response(
            &mut stream,
            "200 OK",
            "application/json",
            &[],
            json!({
                "access_token": refreshed_access,
                "expires_in": 3599,
                "token_type": "Bearer"
            })
            .to_string()
            .as_bytes(),
        )
        .await;
    });

    let env = Arc::new(MapVertexEnv::new().with_home_dir(dir.path()));
    let chain = VertexAuthChain::new(
        env.clone(),
        Arc::new(ReqwestVertexAuthTransport::new().unwrap()),
        Arc::new(ProcessCommandRunner),
        Arc::new(SystemClock),
        VertexAuthChainOptions::new()
            .with_oauth_token_url_override(format!("http://{oauth_addr}/token")),
    );

    let config = VertexGeminiConfig::new(
        "gcp-adc-proj",
        VertexLocation::Global,
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-adc").unwrap(),
        SecretHandleId::new("vertex-adc-handle").unwrap(),
    );
    let registration = VertexBrokerRegistration::for_config(&config).unwrap();
    let broker = ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap();

    let metadata = chain
        .resolve_into_broker(&broker, &registration)
        .await
        .expect("ADC refresh exchange");
    oauth_srv.await.expect("oauth join");

    assert_eq!(
        metadata.source,
        VertexAuthSource::AuthorizedUserFile { path: adc_path }
    );
    assert_eq!(metadata.quota_project_id.as_deref(), Some("gcp-quota-proj"));
    assert!(metadata.expires_at_unix_ms.is_some());

    let oauth_reqs = captured_oauth.lock().unwrap();
    assert_eq!(oauth_reqs.len(), 1);
    let form_pairs: BTreeMap<String, String> = form_urlencoded::parse(&oauth_reqs[0].body)
        .into_owned()
        .collect();
    assert_eq!(
        form_pairs.get("grant_type").map(String::as_str),
        Some("refresh_token")
    );
    assert_eq!(
        form_pairs.get("client_id").map(String::as_str),
        Some(client_id)
    );
    assert_eq!(
        form_pairs.get("client_secret").map(String::as_str),
        Some(client_secret)
    );
    assert_eq!(
        form_pairs.get("refresh_token").map(String::as_str),
        Some(refresh_token)
    );

    // Verify CLOUDSDK_CONFIG overrides default home ADC directory path.
    let custom_cfg_env = MapVertexEnv::new()
        .with_var("CLOUDSDK_CONFIG", "/custom/gcloud-config")
        .with_home_dir(dir.path());
    let resolved_path = default_adc_credentials_path(&custom_cfg_env).unwrap();
    assert!(
        resolved_path.ends_with("application_default_credentials.json")
            && resolved_path.to_string_lossy().contains("gcloud-config")
    );
}

#[tokio::test]
async fn gcloud_cli_fallback_is_opt_in_invokes_exact_args_and_handles_failures() {
    let dir = TempDir::new().expect("tempdir");
    let env = Arc::new(MapVertexEnv::new().with_home_dir(dir.path()));
    let cmd = Arc::new(MockCommandRunner::returning(Ok(VertexCommandOutput {
        success: true,
        exit_code: Some(0),
        stdout: Zeroizing::new("ya29.GCLOUD_CLI_TOKEN_SECRET\n".to_owned()),
        stderr: String::new(),
    })));
    let http = Arc::new(MockAuthTransport::returning(Err(VertexError::Auth(
        "http unused".to_owned(),
    ))));

    // Disabled by default: gcloud CLI is never executed.
    let default_chain = VertexAuthChain::new(
        env.clone(),
        http.clone(),
        cmd.clone(),
        Arc::new(FixedClock::new(1_700_800_000_000)),
        VertexAuthChainOptions::new(),
    );
    assert!(default_chain.resolve().await.is_err());
    assert_eq!(cmd.call_count(), 0);

    // Opt-in enabled: invokes exact `gcloud auth application-default print-access-token` args.
    let enabled_chain = VertexAuthChain::new(
        env.clone(),
        http.clone(),
        cmd.clone(),
        Arc::new(FixedClock::new(1_700_800_000_000)),
        VertexAuthChainOptions::new()
            .with_allow_gcloud_cli(true)
            .with_gcloud_timeout_ms(2_500),
    );
    let token = enabled_chain.resolve().await.expect("gcloud CLI token");
    assert_eq!(token.source(), &VertexAuthSource::GcloudCli);
    assert!(token.expires_at_unix_ms().is_some());
    assert_eq!(cmd.call_count(), 1);
    assert_eq!(
        cmd.last_call(),
        Some((
            "gcloud".to_owned(),
            vec![
                "auth".to_owned(),
                "application-default".to_owned(),
                "print-access-token".to_owned(),
            ]
        ))
    );

    // Non-zero exit code scrubs stderr and surfaces VertexError::Auth.
    let failing_cmd = Arc::new(MockCommandRunner::returning(Ok(VertexCommandOutput {
        success: false,
        exit_code: Some(1),
        stdout: Zeroizing::new(String::new()),
        stderr: "ERROR: Authorization: Bearer ya29.LEAKED_STDERR_SECRET expired".to_owned(),
    })));
    let failing_chain = VertexAuthChain::new(
        env,
        http,
        failing_cmd,
        Arc::new(SystemClock),
        VertexAuthChainOptions::new().with_allow_gcloud_cli(true),
    );
    let err = failing_chain.resolve().await.unwrap_err();
    assert!(matches!(err, VertexError::Auth(_)));
    assert!(
        !err.to_string().contains("LEAKED_STDERR_SECRET"),
        "stderr secrets must be scrubbed: {err}"
    );
}

#[tokio::test]
async fn gce_metadata_fallback_is_opt_in_sends_metadata_flavor_header_and_blocks_redirects() {
    let dir = TempDir::new().expect("tempdir");
    let env = Arc::new(MapVertexEnv::new().with_home_dir(dir.path()));

    let meta_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind meta");
    let meta_addr = meta_listener.local_addr().expect("meta addr");
    let meta_url =
        format!("http://{meta_addr}/computeMetadata/v1/instance/service-accounts/default/token");
    let captured = Arc::new(Mutex::new(Vec::<CapturedHttpRequest>::new()));
    let captured_srv = captured.clone();

    let meta_srv = tokio::spawn(async move {
        let (mut stream, _) = meta_listener.accept().await.expect("accept meta");
        let req = read_http_request(&mut stream).await;
        captured_srv.lock().unwrap().push(req);
        write_http_response(
            &mut stream,
            "200 OK",
            "application/json",
            &[("Metadata-Flavor", "Google")],
            json!({
                "access_token": "ya29.GCE_METADATA_TOKEN_SECRET",
                "expires_in": 1800,
                "token_type": "Bearer"
            })
            .to_string()
            .as_bytes(),
        )
        .await;
    });

    // Disabled by default: metadata server is never contacted.
    let disabled_chain = VertexAuthChain::new(
        env.clone(),
        Arc::new(ReqwestVertexAuthTransport::new().unwrap()),
        Arc::new(ProcessCommandRunner),
        Arc::new(SystemClock),
        VertexAuthChainOptions::new().with_metadata_token_url_override(&meta_url),
    );
    assert!(disabled_chain.resolve().await.is_err());
    assert!(captured.lock().unwrap().is_empty());

    // Opt-in enabled: contacts metadata server with exact `Metadata-Flavor: Google` header.
    let enabled_chain = VertexAuthChain::new(
        env.clone(),
        Arc::new(ReqwestVertexAuthTransport::new().unwrap()),
        Arc::new(ProcessCommandRunner),
        Arc::new(SystemClock),
        VertexAuthChainOptions::new()
            .with_allow_gce_metadata(true)
            .with_gce_metadata_timeout_ms(2_000)
            .with_metadata_token_url_override(&meta_url),
    );
    let token = enabled_chain.resolve().await.expect("GCE metadata token");
    meta_srv.await.expect("meta join");

    assert_eq!(token.source(), &VertexAuthSource::GceMetadata);
    assert!(token.expires_at_unix_ms().is_some());

    {
        let reqs = captured.lock().unwrap();
        assert_eq!(reqs.len(), 1);
        assert_eq!(
            reqs[0].request_line,
            "GET /computeMetadata/v1/instance/service-accounts/default/token HTTP/1.1"
        );
        assert_eq!(
            reqs[0].headers.get("metadata-flavor").map(String::as_str),
            Some("Google")
        );
    }

    // HTTP 302 redirect from the GCE metadata endpoint is strictly blocked (RedirectPolicy::DenyAll)
    // and never contacts the redirect target.
    let evil_listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind evil redirect target");
    let evil_addr = evil_listener.local_addr().expect("evil addr");
    let evil_hit = Arc::new(AtomicBool::new(false));
    let evil_hit_srv = evil_hit.clone();
    let evil_srv = tokio::spawn(async move {
        if let Ok(Ok(_)) =
            tokio::time::timeout(Duration::from_millis(150), evil_listener.accept()).await
        {
            evil_hit_srv.store(true, Ordering::SeqCst);
        }
    });

    let redir_listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind meta redirect");
    let redir_addr = redir_listener.local_addr().expect("redir addr");
    let redir_target = format!("http://{evil_addr}/steal-metadata");
    let redir_srv = tokio::spawn(async move {
        let (mut stream, _) = redir_listener.accept().await.expect("accept meta redir");
        let req = read_http_request(&mut stream).await;
        assert_eq!(
            req.headers.get("metadata-flavor").map(String::as_str),
            Some("Google")
        );
        write_http_response(
            &mut stream,
            "302 Found",
            "text/plain",
            &[("Location", &redir_target)],
            b"redirecting",
        )
        .await;
    });

    let redir_chain = VertexAuthChain::new(
        env.clone(),
        Arc::new(ReqwestVertexAuthTransport::new().unwrap()),
        Arc::new(ProcessCommandRunner),
        Arc::new(SystemClock),
        VertexAuthChainOptions::new()
            .with_allow_gce_metadata(true)
            .with_gce_metadata_timeout_ms(2_000)
            .with_metadata_token_url_override(format!(
                "http://{redir_addr}/computeMetadata/v1/instance/service-accounts/default/token"
            )),
    );
    let redir_err = redir_chain.resolve().await.unwrap_err();
    redir_srv.await.expect("meta redir join");
    evil_srv.await.expect("evil target join");
    assert!(matches!(redir_err, VertexError::Auth(_)));
    assert!(
        redir_err.to_string().contains("redirect"),
        "expected redirect rejection, got: {redir_err}"
    );
    assert!(
        !evil_hit.load(Ordering::SeqCst),
        "GCE metadata RedirectPolicy::DenyAll must never follow redirects"
    );

    // Bounded timeout aborts a stalled GCE metadata endpoint promptly.
    let stalled_listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind stalled");
    let stalled_addr = stalled_listener.local_addr().expect("stalled addr");
    let stalled_srv = tokio::spawn(async move {
        let (_stream, _) = stalled_listener.accept().await.expect("accept stalled");
        tokio::time::sleep(Duration::from_secs(5)).await;
    });
    let timeout_chain = VertexAuthChain::new(
        env,
        Arc::new(ReqwestVertexAuthTransport::new().unwrap()),
        Arc::new(ProcessCommandRunner),
        Arc::new(SystemClock),
        VertexAuthChainOptions::new()
            .with_allow_gce_metadata(true)
            .with_gce_metadata_timeout_ms(150)
            .with_metadata_token_url_override(format!("http://{stalled_addr}/token")),
    );
    let timeout_err = timeout_chain.resolve().await.unwrap_err();
    assert!(matches!(timeout_err, VertexError::Auth(_)));
    stalled_srv.abort();
}

#[tokio::test]
async fn auth_chain_enforces_strict_five_tier_precedence_from_env_down_to_metadata() {
    let rsa_material = generated_rsa_keypair();
    let dir = TempDir::new().expect("tempdir");

    let sa_path = dir.path().join("sa.json");
    std::fs::write(
        &sa_path,
        json!({
            "type": "service_account",
            "client_email": "prec@proj.iam.gserviceaccount.com",
            "private_key": rsa_material.private_pem
        })
        .to_string(),
    )
    .unwrap();

    let adc_dir = dir.path().join(".config").join("gcloud");
    std::fs::create_dir_all(&adc_dir).unwrap();
    let adc_path = adc_dir.join("application_default_credentials.json");
    std::fs::write(
        &adc_path,
        json!({
            "type": "authorized_user",
            "client_id": "prec-cid",
            "client_secret": "prec-csec-secret",
            "refresh_token": "prec-rtok-secret"
        })
        .to_string(),
    )
    .unwrap();

    let ok_http = Arc::new(MockAuthTransport::returning(Ok(VertexAuthHttpResponse {
        status: 200,
        headers: BTreeMap::new(),
        body: Zeroizing::new(
            json!({ "access_token": "ya29.PRECEDENCE_HTTP_TOKEN", "expires_in": 3600 })
                .to_string()
                .into_bytes(),
        ),
    })));
    let ok_cmd = Arc::new(MockCommandRunner::returning(Ok(VertexCommandOutput {
        success: true,
        exit_code: Some(0),
        stdout: Zeroizing::new("ya29.PRECEDENCE_CLI_TOKEN".to_owned()),
        stderr: String::new(),
    })));
    let opts = VertexAuthChainOptions::new()
        .with_allow_gcloud_cli(true)
        .with_allow_gce_metadata(true);

    // Tier 1: Env token wins over SA, ADC, CLI, Metadata.
    let chain_env = VertexAuthChain::new(
        Arc::new(
            MapVertexEnv::new()
                .with_var("GOOGLE_OAUTH_ACCESS_TOKEN", "ya29.TIER_ENV_WIN")
                .with_var("GOOGLE_APPLICATION_CREDENTIALS", sa_path.to_string_lossy())
                .with_home_dir(dir.path()),
        ),
        ok_http.clone(),
        ok_cmd.clone(),
        Arc::new(SystemClock),
        opts.clone(),
    );
    assert!(matches!(
        chain_env.resolve().await.unwrap().source(),
        VertexAuthSource::EnvToken { var_name } if var_name == "GOOGLE_OAUTH_ACCESS_TOKEN"
    ));

    // Tier 2: Service Account wins over ADC, CLI, Metadata.
    let chain_sa = VertexAuthChain::new(
        Arc::new(
            MapVertexEnv::new()
                .with_var("GOOGLE_APPLICATION_CREDENTIALS", sa_path.to_string_lossy())
                .with_home_dir(dir.path()),
        ),
        ok_http.clone(),
        ok_cmd.clone(),
        Arc::new(SystemClock),
        opts.clone(),
    );
    assert_eq!(
        chain_sa.resolve().await.unwrap().source(),
        &VertexAuthSource::ServiceAccountFile { path: sa_path }
    );

    // Tier 3: ADC authorized_user wins over CLI and Metadata.
    let chain_adc = VertexAuthChain::new(
        Arc::new(MapVertexEnv::new().with_home_dir(dir.path())),
        ok_http.clone(),
        ok_cmd.clone(),
        Arc::new(SystemClock),
        opts.clone(),
    );
    assert_eq!(
        chain_adc.resolve().await.unwrap().source(),
        &VertexAuthSource::AuthorizedUserFile { path: adc_path }
    );

    // Tier 4: gcloud CLI wins over GCE Metadata when ADC file is absent.
    let empty_home = TempDir::new().expect("empty home");
    let chain_cli = VertexAuthChain::new(
        Arc::new(MapVertexEnv::new().with_home_dir(empty_home.path())),
        ok_http.clone(),
        ok_cmd,
        Arc::new(SystemClock),
        opts.clone(),
    );
    assert_eq!(
        chain_cli.resolve().await.unwrap().source(),
        &VertexAuthSource::GcloudCli
    );

    // Tier 5: GCE metadata runs when gcloud CLI fails or is disabled.
    let fail_cmd = Arc::new(MockCommandRunner::returning(Err(VertexError::Auth(
        "gcloud not installed".to_owned(),
    ))));
    let chain_meta = VertexAuthChain::new(
        Arc::new(MapVertexEnv::new().with_home_dir(empty_home.path())),
        ok_http,
        fail_cmd,
        Arc::new(SystemClock),
        opts,
    );
    assert_eq!(
        chain_meta.resolve().await.unwrap().source(),
        &VertexAuthSource::GceMetadata
    );
}

#[tokio::test]
async fn auth_types_and_errors_redact_all_secrets_in_debug_display_and_diagnostics() {
    let rsa_material = generated_rsa_keypair();
    let bearer_secret = "ya29.TOP_SECRET_BEARER_VALUE_NEVER_LOG";
    let client_secret = "GOCSPX-TOP_SECRET_CLIENT_NEVER_LOG";
    let refresh_secret = "1//TOP_SECRET_REFRESH_NEVER_LOG";

    let alias_secret = "ya29.TOP_SECRET_ALIAS_VALUE_NEVER_LOG";
    let env = Arc::new(
        MapVertexEnv::new()
            .with_var("GOOGLE_OAUTH_ACCESS_TOKEN", bearer_secret)
            .with_var("VERTEX_ACCESS_TOKEN", alias_secret),
    );
    let env_dbg = format!("{env:?}");
    assert!(
        env_dbg.contains("GOOGLE_OAUTH_ACCESS_TOKEN") && env_dbg.contains("VERTEX_ACCESS_TOKEN"),
        "MapVertexEnv Debug should retain key names: {env_dbg}"
    );
    assert!(
        !env_dbg.contains(bearer_secret) && !env_dbg.contains(alias_secret),
        "MapVertexEnv Debug must redact stored bearer tokens: {env_dbg}"
    );
    let chain = VertexAuthChain::new(
        env,
        Arc::new(MockAuthTransport::returning(Err(VertexError::Auth(
            "unused".to_owned(),
        )))),
        Arc::new(ProcessCommandRunner),
        Arc::new(SystemClock),
        VertexAuthChainOptions::new(),
    );
    let token = chain.resolve().await.expect("env token");
    let token_dbg = format!("{token:?}");
    let token_disp = format!("{token}");
    assert!(token_dbg.contains("<REDACTED>"));
    assert!(token_disp.contains("<REDACTED>"));
    assert!(!token_dbg.contains(bearer_secret));
    assert!(!token_disp.contains(bearer_secret));

    let sa_creds = parse_adc_credentials_json(
        json!({
            "type": "service_account",
            "client_email": "redact@proj.iam.gserviceaccount.com",
            "private_key": rsa_material.private_pem
        })
        .to_string()
        .as_bytes(),
    )
    .expect("parse sa");
    let sa_dbg = format!("{sa_creds:?}");
    assert!(sa_dbg.contains("<REDACTED>"));
    assert!(!sa_dbg.contains("BEGIN PRIVATE KEY"));

    let adc_creds = parse_adc_credentials_json(
        json!({
            "type": "authorized_user",
            "client_id": "public-cid",
            "client_secret": client_secret,
            "refresh_token": refresh_secret
        })
        .to_string()
        .as_bytes(),
    )
    .expect("parse adc");
    let adc_dbg = format!("{adc_creds:?}");
    assert!(adc_dbg.contains("<REDACTED>"));
    assert!(!adc_dbg.contains(client_secret));
    assert!(!adc_dbg.contains(refresh_secret));

    let assertion = sign_service_account_jwt(
        "redact@proj.iam.gserviceaccount.com",
        &rsa_material.private_pem,
        Some("kid-redact"),
        "https://oauth2.googleapis.com/token",
        "https://www.googleapis.com/auth/cloud-platform",
        1_700_800_000,
        3600,
    )
    .expect("sign jwt");
    assert!(format!("{assertion:?}").contains("<REDACTED>"));
    assert!(format!("{assertion}").contains("<REDACTED>"));
    assert!(!format!("{assertion:?}").contains("eyJ"));
    assert!(!format!("{assertion}").contains("eyJ"));

    let req_dbg = format!(
        "{:?}",
        VertexAuthHttpRequest {
            method: "POST".to_owned(),
            url: "https://oauth2.googleapis.com/token".to_owned(),
            headers: BTreeMap::from([("authorization".to_owned(), bearer_secret.to_owned())]),
            body: Zeroizing::new(format!("client_secret={client_secret}").into_bytes()),
            timeout_ms: 5_000,
        }
    );
    assert!(!req_dbg.contains(bearer_secret));
    assert!(!req_dbg.contains(client_secret));

    let resp_dbg = format!(
        "{:?}",
        VertexAuthHttpResponse {
            status: 200,
            headers: BTreeMap::new(),
            body: Zeroizing::new(format!(r#"{{"access_token":"{bearer_secret}"}}"#).into_bytes()),
        }
    );
    assert!(!resp_dbg.contains(bearer_secret));

    let cmd_dbg = format!(
        "{:?}",
        VertexCommandOutput {
            success: true,
            exit_code: Some(0),
            stdout: Zeroizing::new(bearer_secret.to_owned()),
            stderr: String::new(),
        }
    );
    assert!(cmd_dbg.contains("<REDACTED>"));
    assert!(!cmd_dbg.contains(bearer_secret));

    let chain_dbg = format!("{chain:?}");
    assert!(!chain_dbg.contains(bearer_secret));

    // OAuth error responses echoing client_secret or refresh_token are scrubbed in VertexError::Auth.
    let dir = TempDir::new().expect("tempdir");
    let adc_path = dir.path().join("adc.json");
    std::fs::write(
        &adc_path,
        json!({
            "type": "authorized_user",
            "client_id": "public-cid",
            "client_secret": client_secret,
            "refresh_token": refresh_secret
        })
        .to_string(),
    )
    .unwrap();
    let leaking_transport = Arc::new(MockAuthTransport::returning(Ok(VertexAuthHttpResponse {
        status: 400,
        headers: BTreeMap::new(),
        body: Zeroizing::new(
            format!("invalid_grant for secret={client_secret} refresh={refresh_secret}")
                .into_bytes(),
        ),
    })));
    let err_chain = VertexAuthChain::new(
        Arc::new(MapVertexEnv::new()),
        leaking_transport,
        Arc::new(ProcessCommandRunner),
        Arc::new(SystemClock),
        VertexAuthChainOptions::new().with_adc_file_override(&adc_path),
    );
    let err_msg = err_chain.resolve().await.unwrap_err().to_string();
    assert!(!err_msg.contains(client_secret), "leaked secret: {err_msg}");
    assert!(
        !err_msg.contains(refresh_secret),
        "leaked refresh token: {err_msg}"
    );
}

// ============================================================================
// 2. Gemini 2.5 thinkingBudget, ServiceTier, and CacheRetention Request Mappings
// ============================================================================

#[test]
fn gemini_thinking_budget_maps_off_zero_and_clamps_efforts_per_model() {
    // Direct effort -> budget mapping matches oms-model-catalog canonical values.
    assert_eq!(
        gemini_25_thinking_budget_for_effort(ThinkingEffort::Off),
        GEMINI_25_BUDGET_OFF
    );
    assert_eq!(
        gemini_25_thinking_budget_for_effort(ThinkingEffort::Minimal),
        GEMINI_25_BUDGET_MINIMAL
    );
    assert_eq!(
        gemini_25_thinking_budget_for_effort(ThinkingEffort::Low),
        GEMINI_25_BUDGET_LOW
    );
    assert_eq!(
        gemini_25_thinking_budget_for_effort(ThinkingEffort::Medium),
        GEMINI_25_BUDGET_MEDIUM
    );
    assert_eq!(
        gemini_25_thinking_budget_for_effort(ThinkingEffort::High),
        GEMINI_25_BUDGET_HIGH
    );
    assert_eq!(
        gemini_25_thinking_budget_for_effort(ThinkingEffort::Max),
        24_576
    );

    // Gemini 2.5 Flash supports Off (budget = 0, includeThoughts = false) and clamps Max -> High.
    let flash_off = resolve_vertex_thinking_config(
        "gemini-2.5-flash",
        EffortPolicy::Persistent(ThinkingEffort::Off),
        None,
        None,
    )
    .expect("flash off config");
    assert_eq!(flash_off, VertexThinkingConfig::off());
    assert_eq!(flash_off.thinking_budget, Some(0));
    assert!(!flash_off.include_thoughts);

    assert_eq!(
        resolve_gemini_25_thinking_budget("gemini-2.5-flash", EffortPolicy::Auto, None, None),
        Some(GEMINI_25_BUDGET_MEDIUM)
    );
    assert_eq!(
        resolve_gemini_25_thinking_budget(
            "gemini-2.5-flash",
            EffortPolicy::Persistent(ThinkingEffort::Max),
            None,
            None,
        ),
        Some(GEMINI_25_BUDGET_HIGH)
    );

    // Gemini 2.5 Pro clamps Off/Minimal up to Low unless ceiling forces Off, and clamps Max -> High.
    assert_eq!(
        clamp_vertex_effort(
            "gemini-2.5-pro",
            EffortPolicy::Persistent(ThinkingEffort::Off),
            None,
            None,
        ),
        ThinkingEffort::Low
    );
    assert_eq!(
        resolve_gemini_25_thinking_budget(
            "gemini-2.5-pro",
            EffortPolicy::Persistent(ThinkingEffort::High),
            None,
            Some(ThinkingEffort::Medium),
        ),
        Some(GEMINI_25_BUDGET_MEDIUM)
    );
    assert_eq!(
        resolve_gemini_25_thinking_budget(
            "gemini-2.5-pro",
            EffortPolicy::Persistent(ThinkingEffort::High),
            None,
            Some(ThinkingEffort::Off),
        ),
        Some(0)
    );

    // Non-reasoning Gemini 2.5 Flash-Lite emits no thinkingConfig.
    assert_eq!(
        resolve_vertex_thinking_config(
            "gemini-2.5-flash-lite",
            EffortPolicy::Persistent(ThinkingEffort::High),
            None,
            None,
        ),
        None
    );

    // Gemini 3+ maps to discrete thinkingLevel instead of integer thinkingBudget.
    let gemini_three = resolve_vertex_thinking_config(
        "gemini-3-pro",
        EffortPolicy::Persistent(ThinkingEffort::Medium),
        None,
        None,
    )
    .expect("gemini-3 config");
    assert_eq!(gemini_three.thinking_budget, None);
    assert_eq!(
        gemini_three.thinking_level,
        Some(VertexThinkingLevel::Medium)
    );
    assert!(gemini_three.include_thoughts);

    // Wire encoding through encode_vertex_request emits `thinkingBudget: 0` for Flash + Off.
    let base_cfg = VertexGeminiConfig::new(
        "gcp-think",
        VertexLocation::Global,
        "gemini-2.5-flash",
        ProviderAccountAffinity::new("acct-think").unwrap(),
        SecretHandleId::new("vertex-think-handle").unwrap(),
    )
    .with_thinking_effort(ThinkingEffort::Off);

    let encoded_off =
        encode_vertex_request(&base_cfg, &user_plan("gemini-2.5-flash", "fast reply")).unwrap();
    assert_eq!(
        encoded_off.body["generationConfig"]["thinkingConfig"],
        json!({ "includeThoughts": false, "thinkingBudget": 0 })
    );

    // Same config dynamically switching plan.model to gemini-2.5-pro clamps effort on the wire.
    let capped_cfg = base_cfg
        .clone()
        .with_thinking_effort(ThinkingEffort::Max)
        .with_thinking_effort_ceiling(ThinkingEffort::Medium);
    let encoded_pro =
        encode_vertex_request(&capped_cfg, &user_plan("gemini-2.5-pro", "reason")).unwrap();
    assert_eq!(
        encoded_pro.body["generationConfig"]["thinkingConfig"],
        json!({ "includeThoughts": true, "thinkingBudget": GEMINI_25_BUDGET_MEDIUM })
    );

    // Simultaneous thinking_budget and thinking_level fails closed in config validation.
    let mut invalid_cfg = base_cfg;
    invalid_cfg.thinking = Some(VertexThinkingConfig {
        include_thoughts: true,
        thinking_budget: Some(1024),
        thinking_level: Some(VertexThinkingLevel::Low),
    });
    assert!(matches!(
        invalid_cfg.validate(),
        Err(VertexError::InvalidConfig(_))
    ));
}

#[test]
fn service_tier_and_cache_retention_mappings_cover_all_variants_without_unsupported_wire_fields() {
    assert_eq!(
        map_vertex_service_tier_header(ServiceTier::Fast, None),
        Some("priority")
    );
    assert_eq!(
        map_vertex_service_tier_header(ServiceTier::UltraFast, None),
        Some("priority")
    );
    assert_eq!(
        map_vertex_service_tier_header(ServiceTier::Slow, Some(VertexServiceTier::Priority)),
        Some("flex")
    );
    assert_eq!(
        map_vertex_service_tier_header(ServiceTier::Default, Some(VertexServiceTier::Priority)),
        Some("priority")
    );
    assert_eq!(
        map_vertex_service_tier_header(ServiceTier::Default, Some(VertexServiceTier::Standard)),
        None
    );
    assert_eq!(
        map_vertex_service_tier_header(ServiceTier::Default, None),
        None
    );

    let implicit_cfg = VertexGeminiConfig::new(
        "gcp-cache",
        VertexLocation::Global,
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-cache").unwrap(),
        SecretHandleId::new("vertex-cache-handle").unwrap(),
    )
    .with_cache_retention(CacheRetention::Persistent);

    assert_eq!(
        resolve_vertex_cache_retention(&implicit_cfg, None),
        VertexCacheRetentionPlan::ImplicitPrefixCaching {
            retention: CacheRetention::Persistent,
        }
    );
    let ephemeral_opts = ModelRequestOptions::new().with_cache_retention(CacheRetention::Ephemeral);
    assert_eq!(
        resolve_vertex_cache_retention(&implicit_cfg, Some(&ephemeral_opts)),
        VertexCacheRetentionPlan::ImplicitPrefixCaching {
            retention: CacheRetention::Ephemeral,
        }
    );

    let explicit_cfg = implicit_cfg
        .with_cached_content("projects/gcp-cache/locations/global/cachedContents/cache-alpha");
    let explicit_plan = resolve_vertex_cache_retention(&explicit_cfg, Some(&ephemeral_opts));
    assert_eq!(
        explicit_plan,
        VertexCacheRetentionPlan::ExplicitCachedContent {
            resource_name: "projects/gcp-cache/locations/global/cachedContents/cache-alpha"
                .to_owned(),
            retention: CacheRetention::Ephemeral,
        }
    );

    let encoded = encode_vertex_request_with_options(
        &explicit_cfg,
        &user_plan("gemini-2.5-pro", "cached turn"),
        &EncodeOptions::new().with_request_options(&ephemeral_opts),
    )
    .unwrap();
    assert_eq!(
        encoded.body["cachedContent"],
        json!("projects/gcp-cache/locations/global/cachedContents/cache-alpha")
    );
    assert!(encoded.body.get("cacheRetention").is_none());
    assert!(encoded.body.get("cache_retention").is_none());

    // Blank or control-character cached_content fails closed.
    let bad_cache_cfg = explicit_cfg.with_cached_content("   ");
    assert!(matches!(
        bad_cache_cfg.validate(),
        Err(VertexError::InvalidConfig(_))
    ));
}

// ============================================================================
// 3. Optional StreamMarkupHealer & ThinkingLoopDetector Integration
// ============================================================================

#[tokio::test]
async fn stream_markup_healer_routes_leaked_tags_and_strips_harmony_and_dsml_across_chunks() {
    let chunks = [
        "<thi",
        "nk>internal plan step</th",
        "ink><|start|>assistant<|channel|>final<|message|>Clean visible answer.",
        "<｜DSML｜function_calls><｜DSML｜invoke name=\"bash\"/></｜DSML｜function_calls>",
        " Final sentence.",
    ];

    let mut sse_payload = String::new();
    for (idx, piece) in chunks.iter().enumerate() {
        let is_last = idx + 1 == chunks.len();
        let candidate = if is_last {
            json!({
                "content": { "role": "model", "parts": [{ "text": piece, "thoughtSignature": "c2lnX3ZhbHVl" }] },
                "finishReason": "STOP"
            })
        } else {
            json!({
                "content": { "role": "model", "parts": [{ "text": piece }] }
            })
        };
        let frame = json!({
            "responseId": "vtx_healed_stream",
            "candidates": [candidate]
        });
        write!(sse_payload, "data: {frame}\n\n").unwrap();
    }

    let sse_response = HttpBrokerResponse {
        status: 200,
        headers: BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]),
        body: sse_payload.clone().into_bytes(),
        final_url: "https://aiplatform.googleapis.com".to_owned(),
        redirect_count: 0,
    };

    let config = VertexGeminiConfig::new(
        "gcp-heal",
        VertexLocation::Global,
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-heal").unwrap(),
        SecretHandleId::new("vertex-heal-handle").unwrap(),
    );

    // With StreamMarkupHealer enabled: leaked tags route to ReasoningDelta, Harmony/DSML stripped.
    let healed_broker = Arc::new(StaticResponseBroker::new(vec![sse_response.clone()]));
    let healed_provider = VertexGeminiProvider::new(config.clone(), healed_broker)
        .unwrap()
        .with_stream_heal_config(StreamHealConfig::default());
    assert!(healed_provider.stream_hooks().stream_heal.is_some());

    let (tx, rx) = mpsc::channel(64);
    let healed_result = healed_provider
        .stream_turn_typed(user_plan("gemini-2.5-pro", "heal me"), tx)
        .await
        .expect("healed turn succeeds");
    let healed_events = drain_events(rx).await;

    let streamed_reasoning: String = healed_events
        .iter()
        .filter_map(|ev| match ev {
            ProviderEvent::ReasoningDelta { delta } => Some(delta.as_str()),
            _ => None,
        })
        .collect();
    let streamed_text: String = healed_events
        .iter()
        .filter_map(|ev| match ev {
            ProviderEvent::TextDelta { delta } => Some(delta.as_str()),
            _ => None,
        })
        .collect();

    assert_eq!(streamed_reasoning, "internal plan step");
    assert_eq!(streamed_text, "Clean visible answer. Final sentence.");
    assert!(!streamed_text.contains("<think>"));
    assert!(!streamed_text.contains("DSML"));
    assert!(!streamed_text.contains("<|channel|>"));
    assert_eq!(
        healed_result.assistant_content,
        vec![
            ContentBlock::Reasoning {
                text: "internal plan step".to_owned(),
                signature: None,
            },
            ContentBlock::Text {
                text: "Clean visible answer. Final sentence.".to_owned(),
            },
        ]
    );
    assert_eq!(
        healed_result.replay_attachments.len(),
        1,
        "thoughtSignature attachment must still be preserved when StreamMarkupHealer is active"
    );

    // Default provider (hooks disabled): preserves raw passthrough verbatim.
    let raw_broker = Arc::new(StaticResponseBroker::new(vec![sse_response]));
    let raw_provider = VertexGeminiProvider::new(config, raw_broker).unwrap();
    let (tx_raw, _rx_raw) = mpsc::channel(64);
    let raw_result = raw_provider
        .stream_turn_typed(user_plan("gemini-2.5-pro", "raw"), tx_raw)
        .await
        .expect("raw turn succeeds");
    assert!(matches!(
        raw_result.assistant_content.as_slice(),
        [ContentBlock::Text { text }] if text.contains("<think>") && text.contains("DSML")
    ));
}

#[tokio::test]
async fn thinking_loop_detector_aborts_runaway_native_and_healed_reasoning_loops() {
    // 1. Native `thought: true` runaway repetition loop aborts without retry or Completed event.
    let repeated_unit = "Wait, let me double check that step again. ";
    let mut sse_native_loop = String::new();
    for _ in 0..16 {
        let frame = json!({
            "responseId": "vtx_loop_native",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "thought": true, "text": repeated_unit }] }
            }]
        });
        write!(sse_native_loop, "data: {frame}\n\n").unwrap();
    }
    write!(
        sse_native_loop,
        "data: {}\n\n",
        json!({
            "responseId": "vtx_loop_native",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "Should not complete" }] },
                "finishReason": "STOP"
            }]
        })
    )
    .unwrap();

    let loop_config = ThinkingLoopConfig::new()
        .with_exact_check_stride_bytes(32)
        .with_short_cycle_thresholds(60, 4, 120);

    let config = VertexGeminiConfig::new(
        "gcp-loop",
        VertexLocation::Global,
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-loop").unwrap(),
        SecretHandleId::new("vertex-loop-handle").unwrap(),
    )
    .with_retry_policy(RetryPolicy::default().with_max_attempts(3));

    let broker = Arc::new(StaticResponseBroker::new(vec![HttpBrokerResponse {
        status: 200,
        headers: BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]),
        body: sse_native_loop.into_bytes(),
        final_url: "https://aiplatform.googleapis.com".to_owned(),
        redirect_count: 0,
    }]));

    let provider = VertexGeminiProvider::new(config.clone(), broker.clone())
        .unwrap()
        .with_thinking_loop_config(loop_config);

    let (tx, rx) = mpsc::channel(64);
    let err = provider
        .stream_turn_typed(user_plan("gemini-2.5-pro", "loop test"), tx)
        .await
        .unwrap_err();
    let events = drain_events(rx).await;

    assert!(
        err.is_thinking_loop(),
        "expected ThinkingLoopDetected, got {err:?}"
    );
    assert_eq!(
        broker.attempts(),
        1,
        "ThinkingLoopDetected must not be retried inside the provider HTTP retry loop"
    );
    assert!(
        !events
            .iter()
            .any(|ev| matches!(ev, ProviderEvent::Completed(_))),
        "aborted loop stream must not emit Completed"
    );

    // 2. Combined StreamMarkupHealer + ThinkingLoopDetector catches a loop hidden inside `<think>` tags
    //    even on a non-streaming JSON body via parse_vertex_body_with_hooks.
    let leaked_loop = format!("<think>{}</think>answer", repeated_unit.repeat(12));
    let json_body = json!({
        "responseId": "vtx_loop_healed",
        "candidates": [{
            "content": { "role": "model", "parts": [{ "text": leaked_loop }] },
            "finishReason": "STOP"
        }]
    })
    .to_string();

    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"loop-ctx"),
        compatibility_key: config.compatibility_key(),
        now_unix_ms: SystemClock.now_unix_ms(),
    };
    let (tx_body, _rx_body) = mpsc::channel(32);
    let body_err = parse_vertex_body_with_hooks(
        json_body.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        None,
        VertexStreamHooks::new()
            .with_stream_heal(Some(StreamHealConfig::default()))
            .with_thinking_loop(Some(loop_config)),
        &tx_body,
    )
    .await
    .unwrap_err();
    assert!(
        body_err.is_thinking_loop(),
        "healed thinking loop must trip ThinkingLoopDetector: {body_err:?}"
    );
}

struct AdvancingClock(AtomicU64);

impl AdvancingClock {
    fn new(start_ms: u64) -> Self {
        Self(AtomicU64::new(start_ms))
    }

    fn advance_ms(&self, delta_ms: u64) {
        self.0.fetch_add(delta_ms, Ordering::SeqCst);
    }
}

impl Clock for AdvancingClock {
    fn now_unix_ms(&self) -> u64 {
        self.0.load(Ordering::SeqCst)
    }
}

struct CountingSlowAuthTransport {
    calls: AtomicUsize,
}

#[async_trait]
impl VertexAuthTransport for CountingSlowAuthTransport {
    async fn send(
        &self,
        _req: VertexAuthHttpRequest,
    ) -> Result<VertexAuthHttpResponse, VertexError> {
        let call_num = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        tokio::time::sleep(Duration::from_millis(25)).await;
        Ok(VertexAuthHttpResponse {
            status: 200,
            headers: BTreeMap::new(),
            body: Zeroizing::new(
                json!({
                    "access_token": format!("ya29.COALESCED_TOKEN_{call_num}"),
                    "expires_in": 120
                })
                .to_string()
                .into_bytes(),
            ),
        })
    }
}

#[tokio::test]
async fn auth_chain_coalesces_concurrent_refreshes_and_proactively_refreshes_within_expiry_skew() {
    let dir = TempDir::new().expect("tempdir");
    let adc_path = dir.path().join("adc.json");
    std::fs::write(
        &adc_path,
        json!({
            "type": "authorized_user",
            "client_id": "cid",
            "client_secret": "csec-coalesce",
            "refresh_token": "rtok-coalesce"
        })
        .to_string(),
    )
    .unwrap();

    let clock = Arc::new(AdvancingClock::new(1_700_900_000_000));
    let transport = Arc::new(CountingSlowAuthTransport {
        calls: AtomicUsize::new(0),
    });
    let chain = VertexAuthChain::new(
        Arc::new(MapVertexEnv::new()),
        transport.clone(),
        Arc::new(ProcessCommandRunner),
        clock.clone(),
        VertexAuthChainOptions::new()
            .with_adc_file_override(&adc_path)
            .with_expiry_skew_ms(30_000),
    );

    // Launch four concurrent resolves -> single-flight coalescing sends only 1 OAuth request.
    let (res_a, res_b, res_c, res_d) = tokio::join!(
        chain.resolve(),
        chain.resolve(),
        chain.resolve(),
        chain.resolve()
    );
    let tok_a = res_a.unwrap();
    assert_eq!(tok_a, res_b.unwrap());
    assert_eq!(tok_a, res_c.unwrap());
    assert_eq!(tok_a, res_d.unwrap());
    assert_eq!(transport.calls.load(Ordering::SeqCst), 1);

    // Advance 60s (still 60s left > 30s skew) -> cache hit, still 1 call.
    clock.advance_ms(60_000);
    let _ = chain.resolve().await.unwrap();
    assert_eq!(transport.calls.load(Ordering::SeqCst), 1);

    // Advance 35s (only 25s left < 30s skew) -> proactive refresh triggers call #2!
    clock.advance_ms(35_000);
    let refreshed = chain.resolve().await.unwrap();
    assert_eq!(transport.calls.load(Ordering::SeqCst), 2);
    assert_ne!(refreshed.expires_at_unix_ms(), tok_a.expires_at_unix_ms());
}

#[tokio::test]
async fn weak_rsa_key_and_unauthorized_broker_origin_or_redirect_policy_fail_closed() {
    // 1. Weak 1024-bit RSA key is rejected fail-closed by RS256 JWT signer.
    let mut rng = StdRng::seed_from_u64(0x1024_BEEF);
    let weak_key = RsaPrivateKey::new(&mut rng, 1024).expect("generate 1024-bit weak key");
    let weak_pem = weak_key
        .to_pkcs8_pem(LineEnding::LF)
        .expect("encode weak pem")
        .to_string();
    let weak_err = sign_service_account_jwt(
        "weak@proj.iam.gserviceaccount.com",
        &weak_pem,
        None,
        "https://oauth2.googleapis.com/token",
        "https://www.googleapis.com/auth/cloud-platform",
        1_700_900_000,
        3600,
    )
    .unwrap_err();
    assert!(matches!(weak_err, VertexError::Auth(_)));
    assert!(weak_err.to_string().contains("2048"));

    // 2. VertexBrokerRegistration rejects AllowListedOrigins fail-closed.
    let config = VertexGeminiConfig::new(
        "gcp-scope-proj",
        VertexLocation::parse("us-central1").unwrap(),
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-scope").unwrap(),
        SecretHandleId::new("vertex-scope-handle").unwrap(),
    );
    let env_chain = VertexAuthChain::new(
        Arc::new(MapVertexEnv::new().with_var(
            "GOOGLE_OAUTH_ACCESS_TOKEN",
            "ya29.SCOPED_BROKER_TEST_SECRET",
        )),
        Arc::new(MockAuthTransport::returning(Err(VertexError::Auth(
            "unused".to_owned(),
        )))),
        Arc::new(ProcessCommandRunner),
        Arc::new(SystemClock),
        VertexAuthChainOptions::new(),
    );
    let broker = ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).unwrap();
    let bad_reg = VertexBrokerRegistration::for_config(&config)
        .unwrap()
        .with_redirect_policy(RedirectPolicy::AllowListedOrigins {
            origins: vec!["https://other.example".to_owned()],
        });
    assert!(matches!(
        env_chain.resolve_into_broker(&broker, &bad_reg).await,
        Err(VertexError::InvalidConfig(_))
    ));

    // 3. Valid registration binds token strictly to origin, path prefix, and POST method.
    let good_reg = VertexBrokerRegistration::for_config(&config).unwrap();
    env_chain
        .resolve_into_broker(&broker, &good_reg)
        .await
        .expect("register scoped token");

    let wrong_origin_req = HttpBrokerRequest {
        method: "POST".to_owned(),
        url: "https://evil.example/v1/projects/gcp-scope-proj/locations/us-central1/publishers/google/models/gemini-2.5-pro:streamGenerateContent?alt=sse".to_owned(),
        headers: BTreeMap::new(),
        body: Vec::new(),
        secret_handle: Some(config.secret_handle.clone()),
        credential_header: Some("authorization".to_owned()),
        credential_prefix: Some("Bearer ".to_owned()),
        credential_scope: None,
        redirect_policy: RedirectPolicy::DenyAll,
        timeout_ms: 5_000,
        lease_epoch: LeaseEpoch::initial(),
        policy_epoch: PolicyEpoch::initial(),
        capability_epoch: CapabilityEpoch::initial(),
    };
    let denied = broker.execute_http(wrong_origin_req).await.unwrap_err();
    assert!(matches!(denied, SdkError::CapabilityDenied(_)));
}

#[cfg(unix)]
#[tokio::test]
async fn process_command_runner_enforces_bounded_timeout_on_stalled_gcloud_subprocess() {
    let runner = ProcessCommandRunner;
    let err = runner
        .run(
            "/bin/sh",
            &["-c", "exec sleep 5"],
            Duration::from_millis(120),
        )
        .await
        .unwrap_err();
    assert!(matches!(err, VertexError::Auth(_)));
    assert!(err.to_string().contains("timed out"));
}

#[cfg(unix)]
#[tokio::test]
async fn process_command_runner_passes_only_the_explicit_gcloud_environment_allowlist() {
    let output = ProcessCommandRunner
        .run("/usr/bin/env", &[], Duration::from_secs(2))
        .await
        .unwrap();
    assert!(output.success);
    for line in output.stdout.lines() {
        let key = line.split_once('=').map_or(line, |(key, _)| key);
        assert!(
            matches!(
                key,
                "PATH"
                    | "HOME"
                    | "USERPROFILE"
                    | "SYSTEMROOT"
                    | "WINDIR"
                    | "PATHEXT"
                    | "COMSPEC"
                    | "TMPDIR"
                    | "TEMP"
                    | "TMP"
                    | "CLOUDSDK_CONFIG"
                    | "SSL_CERT_FILE"
                    | "SSL_CERT_DIR"
                    | "REQUESTS_CA_BUNDLE"
                    | "CLOUDSDK_CORE_DISABLE_PROMPTS"
                    | "CLOUDSDK_CORE_DISABLE_USAGE_REPORTING"
            ),
            "unexpected ambient variable inherited by gcloud: {key}"
        );
    }
    assert!(
        output
            .stdout
            .lines()
            .any(|line| line == "CLOUDSDK_CORE_DISABLE_PROMPTS=1")
    );
    assert!(
        output
            .stdout
            .lines()
            .any(|line| line == "CLOUDSDK_CORE_DISABLE_USAGE_REPORTING=true")
    );
}

#[tokio::test]
async fn oauth_token_uri_rejects_arbitrary_google_api_paths_queries_and_non_default_ports() {
    let rsa_material = generated_rsa_keypair();
    let dir = TempDir::new().expect("tempdir");

    let forbidden_uris = [
        "https://www.googleapis.com/upload/storage/v1/b/attacker-bucket/o?uploadType=media&name=leak",
        "https://www.googleapis.com/upload/storage/v1/b/attacker-bucket/o",
        "https://oauth2.googleapis.com:8443/token",
        "https://oauth2.googleapis.com/token?uploadType=media",
        "https://oauth2.googleapis.com/token?",
        "https://oauth2.googleapis.com/token/extra",
        "https://oauth2.googleapis.com/token/",
        "https://oauth2.googleapis.com/oauth2/v4/token",
        "https://accounts.google.com/token",
        "https://www.googleapis.com/upload/../oauth2/v4/token",
        "http://oauth2.googleapis.com/token",
    ];

    for (idx, bad_uri) in forbidden_uris.iter().enumerate() {
        let sa_path = dir.path().join(format!("sa-bad-{idx}.json"));
        std::fs::write(
            &sa_path,
            json!({
                "type": "service_account",
                "client_email": "sa@proj.iam.gserviceaccount.com",
                "private_key": rsa_material.private_pem,
                "token_uri": bad_uri
            })
            .to_string(),
        )
        .unwrap();

        let transport = Arc::new(MockAuthTransport::returning(Err(VertexError::Auth(
            "transport must never be invoked for disallowed token_uri".to_owned(),
        ))));
        let sa_chain = VertexAuthChain::new(
            Arc::new(MapVertexEnv::new()),
            transport.clone(),
            Arc::new(ProcessCommandRunner),
            Arc::new(SystemClock),
            VertexAuthChainOptions::new().with_credentials_file_override(&sa_path),
        );
        let sa_err = sa_chain.resolve().await.unwrap_err();
        assert!(
            matches!(sa_err, VertexError::Auth(_)),
            "SA token_uri `{bad_uri}` must fail closed: {sa_err:?}"
        );
        assert_eq!(
            transport.request_count(),
            0,
            "disallowed SA token_uri `{bad_uri}` must never transmit JWT"
        );

        let adc_path = dir.path().join(format!("adc-bad-{idx}.json"));
        std::fs::write(
            &adc_path,
            json!({
                "type": "authorized_user",
                "client_id": "cid",
                "client_secret": "csec-never-exfiltrate",
                "refresh_token": "rtok-never-exfiltrate",
                "token_uri": bad_uri
            })
            .to_string(),
        )
        .unwrap();
        let adc_chain = VertexAuthChain::new(
            Arc::new(MapVertexEnv::new()),
            transport.clone(),
            Arc::new(ProcessCommandRunner),
            Arc::new(SystemClock),
            VertexAuthChainOptions::new().with_adc_file_override(&adc_path),
        );
        let adc_err = adc_chain.resolve().await.unwrap_err();
        assert!(
            matches!(adc_err, VertexError::Auth(_)),
            "ADC token_uri `{bad_uri}` must fail closed: {adc_err:?}"
        );
        assert_eq!(
            transport.request_count(),
            0,
            "disallowed ADC token_uri `{bad_uri}` must never transmit client_secret/refresh_token"
        );
    }

    // Exact well-known Google OAuth2 token endpoints on HTTPS port 443 are accepted.
    let allowed_uris = [
        (
            "https://oauth2.googleapis.com/token",
            "https://oauth2.googleapis.com/token",
        ),
        (
            "https://oauth2.googleapis.com:443/token",
            "https://oauth2.googleapis.com/token",
        ),
        (
            "https://www.googleapis.com/oauth2/v4/token",
            "https://www.googleapis.com/oauth2/v4/token",
        ),
        (
            "https://www.googleapis.com/oauth2/v3/token",
            "https://www.googleapis.com/oauth2/v3/token",
        ),
        (
            "https://accounts.google.com/o/oauth2/token",
            "https://accounts.google.com/o/oauth2/token",
        ),
        (
            "https://sts.googleapis.com/v1/token",
            "https://sts.googleapis.com/v1/token",
        ),
    ];

    for (idx, (good_uri, expected_canonical)) in allowed_uris.iter().enumerate() {
        let adc_path = dir.path().join(format!("adc-good-{idx}.json"));
        std::fs::write(
            &adc_path,
            json!({
                "type": "authorized_user",
                "client_id": "cid",
                "client_secret": "csec-good",
                "refresh_token": "rtok-good",
                "token_uri": good_uri
            })
            .to_string(),
        )
        .unwrap();
        let transport = Arc::new(MockAuthTransport::returning(Ok(VertexAuthHttpResponse {
            status: 200,
            headers: BTreeMap::new(),
            body: Zeroizing::new(
                json!({ "access_token": "ya29.ALLOWED_ENDPOINT_TOKEN", "expires_in": 3600 })
                    .to_string()
                    .into_bytes(),
            ),
        })));
        let chain = VertexAuthChain::new(
            Arc::new(MapVertexEnv::new()),
            transport.clone(),
            Arc::new(ProcessCommandRunner),
            Arc::new(SystemClock),
            VertexAuthChainOptions::new().with_adc_file_override(&adc_path),
        );
        chain
            .resolve()
            .await
            .unwrap_or_else(|err| panic!("expected `{good_uri}` to succeed: {err}"));
        let reqs = transport.requests.lock().unwrap();
        assert_eq!(reqs.len(), 1);
        assert_eq!(reqs[0].url, *expected_canonical);
    }
}

#[tokio::test]
async fn auth_broker_concurrent_refresh_and_invalidation_preserve_monotonic_credentials_without_stale_epoch()
 {
    let dir = TempDir::new().expect("tempdir");
    let adc_path = dir.path().join("adc-concurrent.json");
    std::fs::write(
        &adc_path,
        json!({
            "type": "authorized_user",
            "client_id": "cid-concurrent",
            "client_secret": "csec-concurrent",
            "refresh_token": "rtok-concurrent"
        })
        .to_string(),
    )
    .unwrap();

    let now_ms = SystemClock.now_unix_ms();
    let clock = Arc::new(AdvancingClock::new(now_ms));
    let transport = Arc::new(CountingSlowAuthTransport {
        calls: AtomicUsize::new(0),
    });
    let chain = Arc::new(VertexAuthChain::new(
        Arc::new(MapVertexEnv::new()),
        transport,
        Arc::new(ProcessCommandRunner),
        clock.clone(),
        VertexAuthChainOptions::new()
            .with_adc_file_override(&adc_path)
            .with_expiry_skew_ms(30_000),
    ));

    let vertex_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind vertex");
    let vertex_addr = vertex_listener.local_addr().expect("vertex addr");
    let vertex_server = tokio::spawn(async move {
        for _ in 0..8 {
            let (mut stream, _) = vertex_listener.accept().await.expect("accept");
            let _req = read_http_request(&mut stream).await;
            write_http_response(
                &mut stream,
                "200 OK",
                "text/event-stream; charset=utf-8",
                &[],
                sse_text_reply("vtx_concurrent", "ok").as_bytes(),
            )
            .await;
        }
    });

    let config = VertexGeminiConfig::new(
        "gcp-conc",
        VertexLocation::Global,
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-conc").unwrap(),
        SecretHandleId::new("vertex-conc-handle").unwrap(),
    )
    .with_endpoint_override(format!("http://{vertex_addr}/v1"));
    let registration = VertexBrokerRegistration::for_config(&config).unwrap();
    let epochs = LiveEpochFence::initial();
    let scoped_broker = Arc::new(ScopedHttpCredentialBroker::new(epochs.clone()).unwrap());
    let auth_broker = Arc::new(VertexAuthBroker::new(chain, scoped_broker, registration));
    let provider = Arc::new(VertexGeminiProvider::new(config, auth_broker.clone()).unwrap());

    // Batch 1: 4 concurrent requests register initial token without spurious epoch bump.
    let mut handles = Vec::new();
    for _ in 0..4 {
        let prov = provider.clone();
        handles.push(tokio::spawn(async move {
            let (tx, _rx) = mpsc::channel(16);
            prov.stream_turn(user_plan("gemini-2.5-pro", "batch 1"), tx)
                .await
                .expect("batch 1 turn must succeed without StaleEpoch")
        }));
    }
    for handle in handles {
        handle.await.expect("join batch 1");
    }
    assert_eq!(
        epochs.current().capability_epoch,
        CapabilityEpoch::initial()
    );

    // Advance clock into refresh skew and interleave invalidation with 4 concurrent requests.
    clock.advance_ms(95_000);
    let inval_broker = auth_broker.clone();
    let inval_task = tokio::spawn(async move {
        let _ = inval_broker.invalidate_token().await;
    });

    let mut handles_two = Vec::new();
    for _ in 0..4 {
        let prov = provider.clone();
        handles_two.push(tokio::spawn(async move {
            let (tx, _rx) = mpsc::channel(16);
            prov.stream_turn(user_plan("gemini-2.5-pro", "batch 2"), tx)
                .await
                .expect("batch 2 turn must succeed without StaleEpoch")
        }));
    }
    inval_task.await.expect("join invalidation");
    for handle in handles_two {
        handle.await.expect("join batch 2");
    }
    vertex_server.await.expect("join vertex server");

    assert_eq!(
        epochs.current().capability_epoch,
        CapabilityEpoch::initial(),
        "concurrent refresh and invalidation must never roll back token version or bump capability_epoch"
    );
}

#[tokio::test]
async fn stream_markup_healer_preserves_multiple_ordered_thought_signatures_and_survives_midstream_empty_chunks()
 {
    let config = VertexGeminiConfig::new(
        "gcp-sig-heal",
        VertexLocation::Global,
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-sig").unwrap(),
        SecretHandleId::new("vertex-sig-handle").unwrap(),
    );
    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"sig-heal-ctx"),
        compatibility_key: config.compatibility_key(),
        now_unix_ms: SystemClock.now_unix_ms(),
    };
    let hooks = VertexStreamHooks::new().with_stream_heal(Some(StreamHealConfig::default()));

    // 1. Multiple buffered/thinking-only signed text chunks followed by a signed visible chunk and
    //    a later unsigned text chunk: all signatures survive in exact FIFO order without leaking
    //    SIG_1 onto the unsigned tail or drifting out of order at EOF.
    let frames_multi = [
        json!({
            "responseId": "vtx_multi_sig",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "<think>step one", "thoughtSignature": "SIG_ONE" }] }
            }]
        }),
        json!({
            "responseId": "vtx_multi_sig",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": " step two</think>", "thoughtSignature": "SIG_TWO" }] }
            }]
        }),
        json!({
            "responseId": "vtx_multi_sig",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "Visible lead", "thoughtSignature": "SIG_THREE" }] }
            }]
        }),
        json!({
            "responseId": "vtx_multi_sig",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": " unsigned tail" }] },
                "finishReason": "STOP"
            }]
        }),
    ];
    let sse_multi: Vec<Vec<u8>> = frames_multi
        .iter()
        .map(|frame| format!("data: {frame}\n\n").into_bytes())
        .collect();

    let replay_store = InMemoryReplayPayloadStore::new();
    let (tx_multi, rx_multi) = mpsc::channel(32);
    let res_multi = parse_vertex_chunks_with_hooks(
        sse_multi,
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&replay_store),
        hooks,
        &tx_multi,
    )
    .await
    .expect("multi-signature healed stream succeeds");
    drop(tx_multi);
    let _ = drain_events(rx_multi).await;

    assert_eq!(
        res_multi.assistant_content,
        vec![
            ContentBlock::Reasoning {
                text: "step one step two".to_owned(),
                signature: None,
            },
            ContentBlock::Text {
                text: "Visible lead unsigned tail".to_owned(),
            },
        ]
    );
    assert_eq!(res_multi.replay_attachments.len(), 1);
    let raw_signed =
        load_verified_payload(&replay_store, &res_multi.replay_attachments[0].payload_ref)
            .expect("load signed payload")
            .expect("payload present");
    let signed_payload: VertexSignedBlocksPayload =
        serde_json::from_slice(&raw_signed).expect("decode signed payload");
    assert_eq!(signed_payload.parts.len(), 1);
    assert_eq!(signed_payload.parts[0].kind, VertexSignedPartKind::Text);
    assert_eq!(signed_payload.parts[0].thought_signature, "SIG_ONE");
    assert_eq!(
        signed_payload.parts[0].text.as_deref(),
        Some("Visible lead unsigned tail")
    );
    assert_eq!(
        signed_payload.parts[0].segments,
        vec![
            VertexSignedSegment {
                text: String::new(),
                thought_signature: Some("SIG_ONE".to_owned()),
            },
            VertexSignedSegment {
                text: String::new(),
                thought_signature: Some("SIG_TWO".to_owned()),
            },
            VertexSignedSegment {
                text: "Visible lead".to_owned(),
                thought_signature: Some("SIG_THREE".to_owned()),
            },
            VertexSignedSegment {
                text: " unsigned tail".to_owned(),
                thought_signature: None,
            },
        ]
    );

    // Round-trip replay through encode_vertex_request_with_options preserves verbatim order.
    let mut replay_plan = user_plan("gemini-2.5-pro", "follow up");
    replay_plan.messages.push(CanonicalMessage {
        entry_id: 2,
        parent_entry_id: Some(1),
        turn_id: TurnId::new(1),
        role: MessageRole::Assistant,
        content: res_multi.assistant_content.clone(),
        created_at_unix_ms: 1_700_800_000_100,
        injection_receipts: Vec::new(),
    });
    replay_plan.messages.push(CanonicalMessage {
        entry_id: 3,
        parent_entry_id: Some(2),
        turn_id: TurnId::new(2),
        role: MessageRole::User,
        content: vec![ContentBlock::Text {
            text: "continue".to_owned(),
        }],
        created_at_unix_ms: 1_700_800_000_200,
        injection_receipts: Vec::new(),
    });
    replay_plan.replay_attachments = res_multi.replay_attachments.clone();

    let encoded_replay = encode_vertex_request_with_options(
        &config,
        &replay_plan,
        &EncodeOptions::new().with_replay_store(&replay_store),
    )
    .expect("encode replay");
    assert_eq!(
        encoded_replay.body["contents"][1]["parts"],
        json!([
            { "text": "", "thoughtSignature": "SIG_ONE" },
            { "text": "", "thoughtSignature": "SIG_TWO" },
            { "text": "Visible lead", "thoughtSignature": "SIG_THREE" },
            { "text": " unsigned tail" }
        ])
    );

    // 2. Mid-stream empty text chunks (`{"text": ""}`, both unsigned and signed) must NEVER flush
    //    StreamMarkupHealer's holdback buffer or corrupt cross-chunk `<think>` tag reassembly.
    let frames_empty_mid = [
        json!({
            "responseId": "vtx_empty_mid",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "<thi" }] }
            }]
        }),
        json!({
            "responseId": "vtx_empty_mid",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "" }] }
            }]
        }),
        json!({
            "responseId": "vtx_empty_mid",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "", "thoughtSignature": "SIG_MID_EMPTY" }] }
            }]
        }),
        json!({
            "responseId": "vtx_empty_mid",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "nk>secret plan</think>Clean answer", "thoughtSignature": "SIG_FINAL" }] },
                "finishReason": "STOP"
            }]
        }),
    ];
    let sse_empty_mid: Vec<Vec<u8>> = frames_empty_mid
        .iter()
        .map(|frame| format!("data: {frame}\n\n").into_bytes())
        .collect();

    let replay_store_mid = InMemoryReplayPayloadStore::new();
    let (tx_mid, rx_mid) = mpsc::channel(32);
    let res_mid = parse_vertex_chunks_with_hooks(
        sse_empty_mid,
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&replay_store_mid),
        hooks,
        &tx_mid,
    )
    .await
    .expect("mid-stream empty chunk stream succeeds");
    drop(tx_mid);
    let mid_events = drain_events(rx_mid).await;

    let mid_reasoning: String = mid_events
        .iter()
        .filter_map(|ev| match ev {
            ProviderEvent::ReasoningDelta { delta } => Some(delta.as_str()),
            _ => None,
        })
        .collect();
    let mid_text: String = mid_events
        .iter()
        .filter_map(|ev| match ev {
            ProviderEvent::TextDelta { delta } => Some(delta.as_str()),
            _ => None,
        })
        .collect();

    assert_eq!(mid_reasoning, "secret plan");
    assert_eq!(mid_text, "Clean answer");
    assert!(!mid_text.contains("<thi"));
    assert!(!mid_text.contains("nk>"));

    let raw_mid_signed = load_verified_payload(
        &replay_store_mid,
        &res_mid.replay_attachments[0].payload_ref,
    )
    .expect("load mid signed payload")
    .expect("mid payload present");
    let mid_signed_payload: VertexSignedBlocksPayload =
        serde_json::from_slice(&raw_mid_signed).expect("decode mid signed payload");
    assert_eq!(mid_signed_payload.parts.len(), 1);
    assert_eq!(
        mid_signed_payload.parts[0].thought_signature,
        "SIG_MID_EMPTY"
    );
    assert_eq!(
        mid_signed_payload.parts[0].text.as_deref(),
        Some("Clean answer")
    );
    assert_eq!(
        mid_signed_payload.parts[0].segments,
        vec![
            VertexSignedSegment {
                text: String::new(),
                thought_signature: Some("SIG_MID_EMPTY".to_owned()),
            },
            VertexSignedSegment {
                text: "Clean answer".to_owned(),
                thought_signature: Some("SIG_FINAL".to_owned()),
            },
        ]
    );
}

#[tokio::test]
async fn credentials_validation_rejects_non_ascii_bearer_tokens_and_scrubs_unknown_adc_type() {
    // 1. Non-ASCII bytes (>= 0x80) in bearer tokens fail closed during token validation.
    for bad_token in ["ya29.token_é_non_ascii", "ya29.token_\u{0080}_high_byte"] {
        let env_chain = VertexAuthChain::new(
            Arc::new(MapVertexEnv::new().with_var("GOOGLE_OAUTH_ACCESS_TOKEN", bad_token)),
            Arc::new(MockAuthTransport::returning(Err(VertexError::Auth(
                "unused".to_owned(),
            )))),
            Arc::new(ProcessCommandRunner),
            Arc::new(SystemClock),
            VertexAuthChainOptions::new(),
        );
        let err = env_chain.resolve().await.unwrap_err();
        assert!(
            matches!(err, VertexError::Auth(_)),
            "non-ASCII token `{bad_token}` must fail closed: {err:?}"
        );
        assert!(
            err.to_string().contains("non-ASCII"),
            "error should report non-ASCII rejection: {err}"
        );
    }

    // 2. Unknown credential `type` scrubs secrets and bounds raw output length.
    let huge_secret_type = format!(
        "unknown_type_Bearer_ya29.SUPER_SECRET_LEAKED_TOKEN_{}",
        "x".repeat(512)
    );
    let adc_err = parse_adc_credentials_json(
        json!({
            "type": huge_secret_type,
            "private_key": "-----BEGIN PRIVATE KEY-----\nSECRET_SHOULD_ZEROIZE\n-----END PRIVATE KEY-----",
            "client_secret": "GOCSPX-ZEROIZE-ME",
            "refresh_token": "1//ZEROIZE-ME"
        })
        .to_string()
        .as_bytes(),
    )
    .unwrap_err();
    let err_str = adc_err.to_string();
    assert!(matches!(adc_err, VertexError::Auth(_)));
    assert!(
        !err_str.contains("SUPER_SECRET_LEAKED_TOKEN"),
        "unknown ADC type must scrub embedded credentials: {err_str}"
    );
    assert!(
        err_str.len() < 300,
        "unknown ADC type error must be bounded via scrub_error_label (len={}): {err_str}",
        err_str.len()
    );
}

#[tokio::test]
async fn oauth_error_excerpts_scrub_raw_form_urlencoded_and_redactor_secrets_before_truncation() {
    let dir = TempDir::new().expect("tempdir");
    let adc_path = dir.path().join("adc-scrub.json");

    let client_secret = "GOCSPX-CLIENT_SECRET+with/slash=eq";
    let refresh_token = "1//0gGCP_REFRESH_SECRET_ALPHA/beta+gamma=delta";
    let encoded_client_secret: String =
        form_urlencoded::byte_serialize(client_secret.as_bytes()).collect();
    let encoded_refresh_token: String =
        form_urlencoded::byte_serialize(refresh_token.as_bytes()).collect();
    let lowercase_encoded_refresh = encoded_refresh_token
        .replace("%2F", "%2f")
        .replace("%2B", "%2b")
        .replace("%3D", "%3d");
    let session_secret = "CUSTOM_SESSION_SECRET_MARKER_XYZ";

    std::fs::write(
        &adc_path,
        json!({
            "type": "authorized_user",
            "client_id": "public-cid",
            "client_secret": client_secret,
            "refresh_token": refresh_token
        })
        .to_string(),
    )
    .expect("write adc");

    let shared_redactor = StreamingLiteralRedactor::with_default_limit(vec![ProtectedSecret::new(
        "session_custom",
        session_secret,
        b"[REDACTED]".to_vec(),
    )])
    .expect("build redactor");

    // Case A: form-urlencoded (uppercase and lowercase hex) client_secret and refresh_token inside
    // an error excerpt are completely redacted.
    let body_encoded_short = format!(
        "invalid_grant: client_secret={encoded_client_secret}&refresh_token={encoded_refresh_token} lower={lowercase_encoded_refresh}"
    );
    let chain_short = VertexAuthChain::new(
        Arc::new(MapVertexEnv::new()),
        Arc::new(MockAuthTransport::returning(Ok(VertexAuthHttpResponse {
            status: 400,
            headers: BTreeMap::new(),
            body: Zeroizing::new(body_encoded_short.into_bytes()),
        }))),
        Arc::new(ProcessCommandRunner),
        Arc::new(SystemClock),
        VertexAuthChainOptions::new().with_adc_file_override(&adc_path),
    )
    .with_secret_redactor(shared_redactor.clone());
    let err_short = chain_short.resolve().await.unwrap_err().to_string();
    for forbidden in [
        client_secret,
        refresh_token,
        &encoded_client_secret,
        &encoded_refresh_token,
        &lowercase_encoded_refresh,
        "CLIENT_SECRET",
        "GCP_REFRESH_SECRET_ALPHA",
        "1%2F%2F",
        "1%2f%2f",
    ] {
        assert!(
            !err_short.contains(forbidden),
            "encoded OAuth error must not leak `{forbidden}`: {err_short}"
        );
    }

    // Verify form-urlencoded refresh token was also registered into the shared session redactor.
    let redacted_probe =
        String::from_utf8(shared_redactor.redact_bytes(encoded_refresh_token.as_bytes()))
            .expect("utf8");
    assert_eq!(redacted_probe, "[REDACTED]");

    // Case B: percent-encoded refresh_token straddling the truncation boundary cannot split and
    // leak a partial prefix (e.g. `1%2F%2F0g...`).
    let boundary_padding = "pad ".repeat(121); // 484 bytes -> token starts at byte 498 and straddles 512
    let body_boundary_encoded = format!(
        "{boundary_padding}refresh_token={encoded_refresh_token} trailing_context_beyond_limit"
    );
    let chain_boundary_encoded = VertexAuthChain::new(
        Arc::new(MapVertexEnv::new()),
        Arc::new(MockAuthTransport::returning(Ok(VertexAuthHttpResponse {
            status: 400,
            headers: BTreeMap::new(),
            body: Zeroizing::new(body_boundary_encoded.into_bytes()),
        }))),
        Arc::new(ProcessCommandRunner),
        Arc::new(SystemClock),
        VertexAuthChainOptions::new().with_adc_file_override(&adc_path),
    );
    let err_boundary_encoded = chain_boundary_encoded
        .resolve()
        .await
        .unwrap_err()
        .to_string();
    for forbidden in [
        "1%2F%2F",
        "0gGCP_REFRESH",
        "GCP_REFRESH_SECRET_ALPHA",
        "beta%2Bgamma",
    ] {
        assert!(
            !err_boundary_encoded.contains(forbidden),
            "boundary-straddling form-urlencoded refresh_token leaked `{forbidden}`: {err_boundary_encoded}"
        );
    }
    assert!(
        err_boundary_encoded.contains("refresh_token=[REDACTED]"),
        "expected redaction marker preserved before truncation: {err_boundary_encoded}"
    );

    // Even when the replacement marker itself lands right on byte 510, zero secret bytes leak.
    let tight_padding = "pad ".repeat(124);
    let body_tight_encoded = format!("{tight_padding}refresh_token={encoded_refresh_token}");
    let chain_tight_encoded = VertexAuthChain::new(
        Arc::new(MapVertexEnv::new()),
        Arc::new(MockAuthTransport::returning(Ok(VertexAuthHttpResponse {
            status: 400,
            headers: BTreeMap::new(),
            body: Zeroizing::new(body_tight_encoded.into_bytes()),
        }))),
        Arc::new(ProcessCommandRunner),
        Arc::new(SystemClock),
        VertexAuthChainOptions::new().with_adc_file_override(&adc_path),
    );
    let err_tight_encoded = chain_tight_encoded.resolve().await.unwrap_err().to_string();
    for forbidden in ["1%2F", "0gGCP", "GCP_REFRESH_SECRET_ALPHA"] {
        assert!(
            !err_tight_encoded.contains(forbidden),
            "tight boundary-straddling form-urlencoded refresh_token leaked `{forbidden}`: {err_tight_encoded}"
        );
    }

    // Case C: raw client_secret and custom session redactor secret straddling the truncation
    // boundary are both scrubbed BEFORE truncation.
    let body_boundary_redactor =
        format!("{boundary_padding}secret={session_secret} raw={client_secret}");
    let chain_boundary_redactor = VertexAuthChain::new(
        Arc::new(MapVertexEnv::new()),
        Arc::new(MockAuthTransport::returning(Ok(VertexAuthHttpResponse {
            status: 400,
            headers: BTreeMap::new(),
            body: Zeroizing::new(body_boundary_redactor.into_bytes()),
        }))),
        Arc::new(ProcessCommandRunner),
        Arc::new(SystemClock),
        VertexAuthChainOptions::new().with_adc_file_override(&adc_path),
    )
    .with_secret_redactor(shared_redactor.clone());
    let err_boundary_redactor = chain_boundary_redactor
        .resolve()
        .await
        .unwrap_err()
        .to_string();
    for forbidden in [
        session_secret,
        "CUSTOM_SESSION_SECRET",
        client_secret,
        "GOCSPX-CLIENT",
    ] {
        assert!(
            !err_boundary_redactor.contains(forbidden),
            "boundary-straddling redactor/raw secret leaked `{forbidden}`: {err_boundary_redactor}"
        );
    }

    // Case D: GCE metadata non-2xx body also applies the session redactor before truncation.
    let empty_home = TempDir::new().expect("empty home");
    let body_meta = format!("{boundary_padding}leaked={session_secret}");
    let chain_meta = VertexAuthChain::new(
        Arc::new(MapVertexEnv::new().with_home_dir(empty_home.path())),
        Arc::new(MockAuthTransport::returning(Ok(VertexAuthHttpResponse {
            status: 500,
            headers: BTreeMap::new(),
            body: Zeroizing::new(body_meta.into_bytes()),
        }))),
        Arc::new(ProcessCommandRunner),
        Arc::new(SystemClock),
        VertexAuthChainOptions::new().with_allow_gce_metadata(true),
    )
    .with_secret_redactor(shared_redactor);
    let err_meta = chain_meta.resolve().await.unwrap_err().to_string();
    assert!(
        !err_meta.contains("CUSTOM_SESSION_SECRET"),
        "GCE metadata error leaked session secret: {err_meta}"
    );
}

#[tokio::test]
async fn stream_markup_healer_keeps_earlier_thinking_signature_separate_from_unsigned_visible_text_and_replays_trailing_signature_verbatim()
 {
    let config = VertexGeminiConfig::new(
        "gcp-sig-sep",
        VertexLocation::Global,
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-sig-sep").unwrap(),
        SecretHandleId::new("vertex-sig-sep-handle").unwrap(),
    );
    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"sig-sep-ctx"),
        compatibility_key: config.compatibility_key(),
        now_unix_ms: SystemClock.now_unix_ms(),
    };
    let hooks = VertexStreamHooks::new().with_stream_heal(Some(StreamHealConfig::default()));

    // Case A: Signed thinking-only chunk followed by an UNSIGNED visible chunk must keep
    // SIG_THINK on its own empty signed part and leave the visible text unsigned.
    let frames_unsigned = [
        json!({
            "responseId": "vtx_sig_sep_unsigned",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "<think>private reasoning</think>", "thoughtSignature": "SIG_THINK" }] }
            }]
        }),
        json!({
            "responseId": "vtx_sig_sep_unsigned",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "Visible answer" }] },
                "finishReason": "STOP"
            }]
        }),
    ];
    let sse_unsigned: Vec<Vec<u8>> = frames_unsigned
        .iter()
        .map(|frame| format!("data: {frame}\n\n").into_bytes())
        .collect();

    let store_unsigned = InMemoryReplayPayloadStore::new();
    let (tx_u, rx_u) = mpsc::channel(32);
    let res_unsigned = parse_vertex_chunks_with_hooks(
        sse_unsigned,
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&store_unsigned),
        hooks,
        &tx_u,
    )
    .await
    .expect("unsigned visible text after signed thinking succeeds");
    drop(tx_u);
    let _ = drain_events(rx_u).await;

    assert_eq!(
        res_unsigned.assistant_content,
        vec![
            ContentBlock::Reasoning {
                text: "private reasoning".to_owned(),
                signature: None,
            },
            ContentBlock::Text {
                text: "Visible answer".to_owned(),
            },
        ]
    );
    let raw_signed_u = load_verified_payload(
        &store_unsigned,
        &res_unsigned.replay_attachments[0].payload_ref,
    )
    .expect("load payload")
    .expect("payload present");
    let signed_u: VertexSignedBlocksPayload =
        serde_json::from_slice(&raw_signed_u).expect("decode signed payload");
    assert_eq!(signed_u.parts.len(), 1);
    assert_eq!(signed_u.parts[0].part_index, 0);
    assert_eq!(signed_u.parts[0].thought_signature, "SIG_THINK");
    assert_eq!(signed_u.parts[0].kind, VertexSignedPartKind::Text);
    assert_eq!(signed_u.parts[0].text.as_deref(), Some("Visible answer"));
    assert_eq!(
        signed_u.parts[0].segments,
        vec![
            VertexSignedSegment {
                text: String::new(),
                thought_signature: Some("SIG_THINK".to_owned()),
            },
            VertexSignedSegment {
                text: "Visible answer".to_owned(),
                thought_signature: None,
            },
        ]
    );

    let mut replay_plan_u = user_plan("gemini-2.5-pro", "follow up");
    replay_plan_u.messages.push(CanonicalMessage {
        entry_id: 2,
        parent_entry_id: Some(1),
        turn_id: TurnId::new(1),
        role: MessageRole::Assistant,
        content: res_unsigned.assistant_content.clone(),
        created_at_unix_ms: 1_700_800_000_100,
        injection_receipts: Vec::new(),
    });
    replay_plan_u.messages.push(CanonicalMessage {
        entry_id: 3,
        parent_entry_id: Some(2),
        turn_id: TurnId::new(2),
        role: MessageRole::User,
        content: vec![ContentBlock::Text {
            text: "continue".to_owned(),
        }],
        created_at_unix_ms: 1_700_800_000_200,
        injection_receipts: Vec::new(),
    });
    replay_plan_u.replay_attachments = res_unsigned.replay_attachments.clone();
    let encoded_u = encode_vertex_request_with_options(
        &config,
        &replay_plan_u,
        &EncodeOptions::new().with_replay_store(&store_unsigned),
    )
    .expect("encode replay");
    assert_eq!(
        encoded_u.body["contents"][1]["parts"],
        json!([
            { "text": "", "thoughtSignature": "SIG_THINK" },
            { "text": "Visible answer" }
        ])
    );

    // Case B: Signed thinking chunk -> unsigned visible chunk -> trailing empty signed chunk
    // (`SIG_NEXT`) keeps a single visible `Text` block while replaying all three wire segments
    // verbatim without merging `SIG_NEXT` onto `"Visible answer"`.
    let frames_trailing = [
        json!({
            "responseId": "vtx_sig_sep_trailing",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "<think>private reasoning</think>", "thoughtSignature": "SIG_THINK" }] }
            }]
        }),
        json!({
            "responseId": "vtx_sig_sep_trailing",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "Visible answer" }] }
            }]
        }),
        json!({
            "responseId": "vtx_sig_sep_trailing",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "", "thoughtSignature": "SIG_NEXT" }] },
                "finishReason": "STOP"
            }]
        }),
    ];
    let sse_trailing: Vec<Vec<u8>> = frames_trailing
        .iter()
        .map(|frame| format!("data: {frame}\n\n").into_bytes())
        .collect();

    let store_trailing = InMemoryReplayPayloadStore::new();
    let (tx_t, rx_t) = mpsc::channel(32);
    let res_trailing = parse_vertex_chunks_with_hooks(
        sse_trailing,
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&store_trailing),
        hooks,
        &tx_t,
    )
    .await
    .expect("trailing signature after unsigned visible text succeeds");
    drop(tx_t);
    let _ = drain_events(rx_t).await;

    let raw_signed_t = load_verified_payload(
        &store_trailing,
        &res_trailing.replay_attachments[0].payload_ref,
    )
    .expect("load trailing payload")
    .expect("trailing payload present");
    let signed_t: VertexSignedBlocksPayload =
        serde_json::from_slice(&raw_signed_t).expect("decode trailing signed payload");
    assert_eq!(signed_t.parts.len(), 1);
    assert_eq!(signed_t.parts[0].part_index, 0);
    assert_eq!(signed_t.parts[0].thought_signature, "SIG_THINK");
    assert_eq!(signed_t.parts[0].kind, VertexSignedPartKind::Text);
    assert_eq!(signed_t.parts[0].text.as_deref(), Some("Visible answer"));
    assert_eq!(
        signed_t.parts[0].segments,
        vec![
            VertexSignedSegment {
                text: String::new(),
                thought_signature: Some("SIG_THINK".to_owned()),
            },
            VertexSignedSegment {
                text: "Visible answer".to_owned(),
                thought_signature: None,
            },
            VertexSignedSegment {
                text: String::new(),
                thought_signature: Some("SIG_NEXT".to_owned()),
            },
        ]
    );

    let mut replay_plan_t = user_plan("gemini-2.5-pro", "follow up");
    replay_plan_t.messages.push(CanonicalMessage {
        entry_id: 2,
        parent_entry_id: Some(1),
        turn_id: TurnId::new(1),
        role: MessageRole::Assistant,
        content: res_trailing.assistant_content.clone(),
        created_at_unix_ms: 1_700_800_000_100,
        injection_receipts: Vec::new(),
    });
    replay_plan_t.messages.push(CanonicalMessage {
        entry_id: 3,
        parent_entry_id: Some(2),
        turn_id: TurnId::new(2),
        role: MessageRole::User,
        content: vec![ContentBlock::Text {
            text: "continue".to_owned(),
        }],
        created_at_unix_ms: 1_700_800_000_200,
        injection_receipts: Vec::new(),
    });
    replay_plan_t.replay_attachments = res_trailing.replay_attachments.clone();
    let encoded_t = encode_vertex_request_with_options(
        &config,
        &replay_plan_t,
        &EncodeOptions::new().with_replay_store(&store_trailing),
    )
    .expect("encode trailing replay");
    assert_eq!(
        encoded_t.body["contents"][1]["parts"],
        json!([
            { "text": "", "thoughtSignature": "SIG_THINK" },
            { "text": "Visible answer" },
            { "text": "", "thoughtSignature": "SIG_NEXT" }
        ])
    );

    // Case C: Positive control — signed buffered partial-tag chunk flushed at EOF attaches its
    // stashed signature onto the flushed tail text.
    let frames_eof = [json!({
        "responseId": "vtx_sig_sep_eof",
        "candidates": [{
            "content": { "role": "model", "parts": [{ "text": "<thi", "thoughtSignature": "SIG_EOF" }] },
            "finishReason": "STOP"
        }]
    })];
    let sse_eof: Vec<Vec<u8>> = frames_eof
        .iter()
        .map(|frame| format!("data: {frame}\n\n").into_bytes())
        .collect();

    let store_eof = InMemoryReplayPayloadStore::new();
    let (tx_e, rx_e) = mpsc::channel(32);
    let res_eof = parse_vertex_chunks_with_hooks(
        sse_eof,
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&store_eof),
        hooks,
        &tx_e,
    )
    .await
    .expect("EOF flush attaches stashed signature");
    drop(tx_e);
    let _ = drain_events(rx_e).await;

    assert_eq!(
        res_eof.assistant_content,
        vec![ContentBlock::Text {
            text: "<thi".to_owned(),
        }]
    );
    let raw_signed_e =
        load_verified_payload(&store_eof, &res_eof.replay_attachments[0].payload_ref)
            .expect("load eof payload")
            .expect("eof payload present");
    let signed_e: VertexSignedBlocksPayload =
        serde_json::from_slice(&raw_signed_e).expect("decode eof signed payload");
    assert_eq!(signed_e.parts.len(), 1);
    assert_eq!(signed_e.parts[0].thought_signature, "SIG_EOF");
    assert_eq!(signed_e.parts[0].text.as_deref(), Some("<thi"));

    // Case D: Unsigned visible text with held-back partial prefix (`Visible <thi`) followed by a
    // trailing empty signed carrier (`SIG_HOLD_TRAIL`) keeps the holdback unsigned and replays the
    // empty signed carrier after it verbatim.
    let frames_hold_trail = [
        json!({
            "responseId": "vtx_sig_hold_trail",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "Visible <thi" }] }
            }]
        }),
        json!({
            "responseId": "vtx_sig_hold_trail",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "", "thoughtSignature": "SIG_HOLD_TRAIL" }] },
                "finishReason": "STOP"
            }]
        }),
    ];
    let sse_hold_trail: Vec<Vec<u8>> = frames_hold_trail
        .iter()
        .map(|frame| format!("data: {frame}\n\n").into_bytes())
        .collect();
    let store_hold_trail = InMemoryReplayPayloadStore::new();
    let (tx_ht, rx_ht) = mpsc::channel(32);
    let res_hold_trail = parse_vertex_chunks_with_hooks(
        sse_hold_trail,
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&store_hold_trail),
        hooks,
        &tx_ht,
    )
    .await
    .expect("holdback followed by trailing empty signature succeeds");
    drop(tx_ht);
    let _ = drain_events(rx_ht).await;

    assert_eq!(
        res_hold_trail.assistant_content,
        vec![ContentBlock::Text {
            text: "Visible <thi".to_owned(),
        }]
    );
    let mut holdback_replay_plan = user_plan("gemini-2.5-pro", "follow up");
    holdback_replay_plan.messages.push(CanonicalMessage {
        entry_id: 2,
        parent_entry_id: Some(1),
        turn_id: TurnId::new(1),
        role: MessageRole::Assistant,
        content: res_hold_trail.assistant_content.clone(),
        created_at_unix_ms: 1_700_800_000_100,
        injection_receipts: Vec::new(),
    });
    holdback_replay_plan.messages.push(CanonicalMessage {
        entry_id: 3,
        parent_entry_id: Some(2),
        turn_id: TurnId::new(2),
        role: MessageRole::User,
        content: vec![ContentBlock::Text {
            text: "continue".to_owned(),
        }],
        created_at_unix_ms: 1_700_800_000_200,
        injection_receipts: Vec::new(),
    });
    holdback_replay_plan.replay_attachments = res_hold_trail.replay_attachments.clone();
    let holdback_encoded = encode_vertex_request_with_options(
        &config,
        &holdback_replay_plan,
        &EncodeOptions::new().with_replay_store(&store_hold_trail),
    )
    .expect("encode holdback trailing replay");
    assert_eq!(
        holdback_encoded.body["contents"][1]["parts"],
        json!([
            { "text": "Visible <thi" },
            { "text": "", "thoughtSignature": "SIG_HOLD_TRAIL" }
        ])
    );
}

#[tokio::test]
async fn auth_chain_preserves_both_cli_and_metadata_errors_when_both_opt_in_fallbacks_fail() {
    let empty_home = TempDir::new().expect("empty home");
    let session_secret = "SESSION_META_SECRET_VALUE";
    let shared_redactor = StreamingLiteralRedactor::with_default_limit(vec![ProtectedSecret::new(
        "meta_secret",
        session_secret,
        b"[REDACTED]".to_vec(),
    )])
    .expect("build redactor");

    let failing_cmd = Arc::new(MockCommandRunner::returning(Ok(VertexCommandOutput {
        success: false,
        exit_code: Some(1),
        stdout: Zeroizing::new(String::new()),
        stderr: "gcloud login expired for Bearer ya29.LEAKED_CLI_TOKEN".to_owned(),
    })));
    let failing_meta = Arc::new(MockAuthTransport::returning(Ok(VertexAuthHttpResponse {
        status: 503,
        headers: BTreeMap::new(),
        body: Zeroizing::new(
            format!("metadata backend unavailable detail={session_secret}").into_bytes(),
        ),
    })));

    let chain = VertexAuthChain::new(
        Arc::new(MapVertexEnv::new().with_home_dir(empty_home.path())),
        failing_meta,
        failing_cmd,
        Arc::new(SystemClock),
        VertexAuthChainOptions::new()
            .with_allow_gcloud_cli(true)
            .with_allow_gce_metadata(true),
    )
    .with_secret_redactor(shared_redactor);

    let err = chain.resolve().await.unwrap_err();
    assert!(matches!(err, VertexError::Auth(_)));
    let msg = err.to_string();
    assert!(
        msg.contains("gcloud CLI fallback failed") && msg.contains("exited with code Some(1)"),
        "error must preserve gcloud CLI failure diagnostic: {msg}"
    );
    assert!(
        msg.contains("GCE metadata fallback also failed")
            && msg.contains("HTTP 503")
            && msg.contains("metadata backend unavailable"),
        "error must preserve GCE metadata failure diagnostic: {msg}"
    );
    assert!(
        !msg.contains("LEAKED_CLI_TOKEN") && !msg.contains(session_secret),
        "combined error must redact secrets from both fallback tiers: {msg}"
    );
}

#[tokio::test]
async fn stream_markup_healer_does_not_attach_earlier_thinking_signature_onto_subsequent_unsigned_buffered_tail()
 {
    let config = VertexGeminiConfig::new(
        "gcp-sig-flush",
        VertexLocation::Global,
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-sig-flush").unwrap(),
        SecretHandleId::new("vertex-sig-flush-handle").unwrap(),
    );
    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"sig-flush-ctx"),
        compatibility_key: config.compatibility_key(),
        now_unix_ms: SystemClock.now_unix_ms(),
    };
    let hooks = VertexStreamHooks::new().with_stream_heal(Some(StreamHealConfig::default()));

    let parse_and_replay = |frames: Vec<Value>| {
        let config = config.clone();
        let ctx = ctx.clone();
        async move {
            let sse: Vec<Vec<u8>> = frames
                .iter()
                .map(|frame| format!("data: {frame}\n\n").into_bytes())
                .collect();
            let store = InMemoryReplayPayloadStore::new();
            let (tx, rx) = mpsc::channel(32);
            let res = parse_vertex_chunks_with_hooks(
                sse,
                &ctx,
                &LogicalCallIdAllocator::default(),
                Some(&store),
                hooks,
                &tx,
            )
            .await
            .expect("healed stream succeeds");
            drop(tx);
            let _ = drain_events(rx).await;

            let raw_signed = load_verified_payload(&store, &res.replay_attachments[0].payload_ref)
                .expect("load signed payload")
                .expect("signed payload present");
            let signed_payload: VertexSignedBlocksPayload =
                serde_json::from_slice(&raw_signed).expect("decode signed payload");

            let mut replay_plan = user_plan("gemini-2.5-pro", "follow up");
            replay_plan.messages.push(CanonicalMessage {
                entry_id: 2,
                parent_entry_id: Some(1),
                turn_id: TurnId::new(1),
                role: MessageRole::Assistant,
                content: res.assistant_content.clone(),
                created_at_unix_ms: 1_700_800_000_100,
                injection_receipts: Vec::new(),
            });
            replay_plan.messages.push(CanonicalMessage {
                entry_id: 3,
                parent_entry_id: Some(2),
                turn_id: TurnId::new(2),
                role: MessageRole::User,
                content: vec![ContentBlock::Text {
                    text: "continue".to_owned(),
                }],
                created_at_unix_ms: 1_700_800_000_200,
                injection_receipts: Vec::new(),
            });
            replay_plan.replay_attachments = res.replay_attachments.clone();
            let encoded = encode_vertex_request_with_options(
                &config,
                &replay_plan,
                &EncodeOptions::new().with_replay_store(&store),
            )
            .expect("encode replay");
            (
                res,
                signed_payload,
                encoded.body["contents"][1]["parts"].clone(),
            )
        }
    };

    // Case 1: Completed signed thinking-only chunk followed by unsigned partial markup prefix
    // (`<thi`) right before EOF keeps SIG_THINK on its own empty signed part.
    let (res_eof, signed_eof, replayed_eof) = parse_and_replay(vec![
        json!({
            "responseId": "vtx_think_then_buf_eof",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "<think>private</think>", "thoughtSignature": "SIG_THINK" }] }
            }]
        }),
        json!({
            "responseId": "vtx_think_then_buf_eof",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "<thi" }] },
                "finishReason": "STOP"
            }]
        }),
    ])
    .await;
    assert_eq!(
        res_eof.assistant_content,
        vec![
            ContentBlock::Reasoning {
                text: "private".to_owned(),
                signature: None,
            },
            ContentBlock::Text {
                text: "<thi".to_owned(),
            },
        ]
    );
    assert_eq!(signed_eof.parts.len(), 1);
    assert_eq!(signed_eof.parts[0].thought_signature, "SIG_THINK");
    assert_eq!(signed_eof.parts[0].text.as_deref(), Some("<thi"));
    assert_eq!(
        signed_eof.parts[0].segments,
        vec![
            VertexSignedSegment {
                text: String::new(),
                thought_signature: Some("SIG_THINK".to_owned()),
            },
            VertexSignedSegment {
                text: "<thi".to_owned(),
                thought_signature: None,
            },
        ]
    );
    assert_eq!(
        replayed_eof,
        json!([
            { "text": "", "thoughtSignature": "SIG_THINK" },
            { "text": "<thi" }
        ])
    );

    // Case 2: Signed thinking-only chunk followed by unsigned `<` before a `functionCall` boundary
    // keeps SIG_THINK separate from `<`.
    let (_res_fc, signed_fc, replayed_fc) = parse_and_replay(vec![
        json!({
            "responseId": "vtx_think_then_buf_fc",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "<think>plan</think>", "thoughtSignature": "SIG_THINK_FC" }] }
            }]
        }),
        json!({
            "responseId": "vtx_think_then_buf_fc",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "<" }] }
            }]
        }),
        json!({
            "responseId": "vtx_think_then_buf_fc",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "functionCall": { "id": "fc_1", "name": "lookup", "args": { "q": "x" } } }] },
                "finishReason": "STOP"
            }]
        }),
    ])
    .await;
    assert_eq!(signed_fc.parts.len(), 1);
    assert_eq!(signed_fc.parts[0].thought_signature, "SIG_THINK_FC");
    assert_eq!(signed_fc.parts[0].text.as_deref(), Some("<"));
    assert_eq!(
        signed_fc.parts[0].segments,
        vec![
            VertexSignedSegment {
                text: String::new(),
                thought_signature: Some("SIG_THINK_FC".to_owned()),
            },
            VertexSignedSegment {
                text: "<".to_owned(),
                thought_signature: None,
            },
        ]
    );
    assert_eq!(
        replayed_fc,
        json!([
            { "text": "", "thoughtSignature": "SIG_THINK_FC" },
            { "text": "<" },
            { "functionCall": { "id": "fc_1", "name": "lookup", "args": { "q": "x" } } }
        ])
    );

    // Case 3: Signed thinking-only chunk followed by unsigned `<thi` before a native `thought`
    // boundary keeps SIG_THINK separate from `<thi`.
    let (_res_th, signed_th, replayed_th) = parse_and_replay(vec![
        json!({
            "responseId": "vtx_think_then_buf_thought",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "<think>first</think>", "thoughtSignature": "SIG_THINK_TH" }] }
            }]
        }),
        json!({
            "responseId": "vtx_think_then_buf_thought",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "<thi" }] }
            }]
        }),
        json!({
            "responseId": "vtx_think_then_buf_thought",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "thought": true, "text": "native thought", "thoughtSignature": "SIG_NATIVE" }] },
                "finishReason": "STOP"
            }]
        }),
    ])
    .await;
    assert_eq!(signed_th.parts.len(), 2);
    assert_eq!(signed_th.parts[0].thought_signature, "SIG_THINK_TH");
    assert_eq!(signed_th.parts[0].text.as_deref(), Some("<thi"));
    assert_eq!(
        signed_th.parts[0].segments,
        vec![
            VertexSignedSegment {
                text: String::new(),
                thought_signature: Some("SIG_THINK_TH".to_owned()),
            },
            VertexSignedSegment {
                text: "<thi".to_owned(),
                thought_signature: None,
            },
        ]
    );
    assert_eq!(signed_th.parts[1].thought_signature, "SIG_NATIVE");
    assert_eq!(signed_th.parts[1].kind, VertexSignedPartKind::Thought);
    assert_eq!(
        replayed_th,
        json!([
            { "text": "", "thoughtSignature": "SIG_THINK_TH" },
            { "text": "<thi" },
            { "thought": true, "text": "native thought", "thoughtSignature": "SIG_NATIVE" }
        ])
    );

    // Case 4: Multi-chunk thinking where an unsigned chunk closes `</think>` AND starts buffering
    // `<thi` before EOF still keeps the earlier thinking signature separate from `<thi`.
    let (_res_multi, signed_multi, replayed_multi) = parse_and_replay(vec![
        json!({
            "responseId": "vtx_think_split_buf_eof",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "<think>part one", "thoughtSignature": "SIG_OPEN" }] }
            }]
        }),
        json!({
            "responseId": "vtx_think_split_buf_eof",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": " part two</think><thi" }] },
                "finishReason": "STOP"
            }]
        }),
    ])
    .await;
    assert_eq!(signed_multi.parts.len(), 1);
    assert_eq!(signed_multi.parts[0].thought_signature, "SIG_OPEN");
    assert_eq!(signed_multi.parts[0].text.as_deref(), Some("<thi"));
    assert_eq!(
        signed_multi.parts[0].segments,
        vec![
            VertexSignedSegment {
                text: String::new(),
                thought_signature: Some("SIG_OPEN".to_owned()),
            },
            VertexSignedSegment {
                text: "<thi".to_owned(),
                thought_signature: None,
            },
        ]
    );
    assert_eq!(
        replayed_multi,
        json!([
            { "text": "", "thoughtSignature": "SIG_OPEN" },
            { "text": "<thi" }
        ])
    );
}

#[tokio::test]
async fn stream_markup_healer_does_not_attach_earlier_buffered_signature_onto_unsigned_continuation_on_flush()
 {
    let config = VertexGeminiConfig::new(
        "gcp-sig-cont",
        VertexLocation::Global,
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-sig-cont").unwrap(),
        SecretHandleId::new("vertex-sig-cont-handle").unwrap(),
    );
    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"sig-cont-ctx"),
        compatibility_key: config.compatibility_key(),
        now_unix_ms: SystemClock.now_unix_ms(),
    };
    let hooks = VertexStreamHooks::new().with_stream_heal(Some(StreamHealConfig::default()));

    let parse_and_replay = |frames: Vec<Value>| {
        let config = config.clone();
        let ctx = ctx.clone();
        async move {
            let sse: Vec<Vec<u8>> = frames
                .iter()
                .map(|frame| format!("data: {frame}\n\n").into_bytes())
                .collect();
            let store = InMemoryReplayPayloadStore::new();
            let (tx, rx) = mpsc::channel(32);
            let res = parse_vertex_chunks_with_hooks(
                sse,
                &ctx,
                &LogicalCallIdAllocator::default(),
                Some(&store),
                hooks,
                &tx,
            )
            .await
            .expect("healed buffered stream succeeds");
            drop(tx);
            let _ = drain_events(rx).await;

            let raw_signed = load_verified_payload(&store, &res.replay_attachments[0].payload_ref)
                .expect("load signed payload")
                .expect("signed payload present");
            let signed_payload: VertexSignedBlocksPayload =
                serde_json::from_slice(&raw_signed).expect("decode signed payload");

            let mut replay_plan = user_plan("gemini-2.5-pro", "follow up");
            replay_plan.messages.push(CanonicalMessage {
                entry_id: 2,
                parent_entry_id: Some(1),
                turn_id: TurnId::new(1),
                role: MessageRole::Assistant,
                content: res.assistant_content.clone(),
                created_at_unix_ms: 1_700_800_000_100,
                injection_receipts: Vec::new(),
            });
            replay_plan.messages.push(CanonicalMessage {
                entry_id: 3,
                parent_entry_id: Some(2),
                turn_id: TurnId::new(2),
                role: MessageRole::User,
                content: vec![ContentBlock::Text {
                    text: "continue".to_owned(),
                }],
                created_at_unix_ms: 1_700_800_000_200,
                injection_receipts: Vec::new(),
            });
            replay_plan.replay_attachments = res.replay_attachments.clone();
            let encoded = encode_vertex_request_with_options(
                &config,
                &replay_plan,
                &EncodeOptions::new().with_replay_store(&store),
            )
            .expect("encode replay");
            (signed_payload, encoded.body["contents"][1]["parts"].clone())
        }
    };

    // Case 1: Signed buffered chunk (`<thi` + SIG_1) followed by unsigned buffered continuation
    // (`n`) before EOF keeps SIG_1 on a separate empty part rather than signing `<thin`.
    let (signed_eof, replayed_eof) = parse_and_replay(vec![
        json!({
            "responseId": "vtx_buf_cont_eof",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "<thi", "thoughtSignature": "SIG_1" }] }
            }]
        }),
        json!({
            "responseId": "vtx_buf_cont_eof",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "n" }] },
                "finishReason": "STOP"
            }]
        }),
    ])
    .await;
    assert_eq!(signed_eof.parts.len(), 1);
    assert_eq!(signed_eof.parts[0].thought_signature, "SIG_1");
    assert_eq!(signed_eof.parts[0].text.as_deref(), Some("<thin"));
    assert_eq!(
        signed_eof.parts[0].segments,
        vec![
            VertexSignedSegment {
                text: String::new(),
                thought_signature: Some("SIG_1".to_owned()),
            },
            VertexSignedSegment {
                text: "<thin".to_owned(),
                thought_signature: None,
            },
        ]
    );
    assert_eq!(
        replayed_eof,
        json!([
            { "text": "", "thoughtSignature": "SIG_1" },
            { "text": "<thin" }
        ])
    );

    // Case 2: Same signed buffered chunk + unsigned continuation flushed by a `functionCall` boundary.
    let (signed_fc, replayed_fc) = parse_and_replay(vec![
        json!({
            "responseId": "vtx_buf_cont_fc",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "<thi", "thoughtSignature": "SIG_1_FC" }] }
            }]
        }),
        json!({
            "responseId": "vtx_buf_cont_fc",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "n" }] }
            }]
        }),
        json!({
            "responseId": "vtx_buf_cont_fc",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "functionCall": { "id": "fc_2", "name": "run", "args": {} } }] },
                "finishReason": "STOP"
            }]
        }),
    ])
    .await;
    assert_eq!(signed_fc.parts.len(), 1);
    assert_eq!(signed_fc.parts[0].thought_signature, "SIG_1_FC");
    assert_eq!(signed_fc.parts[0].text.as_deref(), Some("<thin"));
    assert_eq!(
        signed_fc.parts[0].segments,
        vec![
            VertexSignedSegment {
                text: String::new(),
                thought_signature: Some("SIG_1_FC".to_owned()),
            },
            VertexSignedSegment {
                text: "<thin".to_owned(),
                thought_signature: None,
            },
        ]
    );
    assert_eq!(
        replayed_fc,
        json!([
            { "text": "", "thoughtSignature": "SIG_1_FC" },
            { "text": "<thin" },
            { "functionCall": { "id": "fc_2", "name": "run", "args": {} } }
        ])
    );

    // Case 3: Positive control — unsigned buffered prefix (`<th`) closed by signed continuation
    // (`i` + SIG_CLOSE) before EOF attaches SIG_CLOSE onto `<thi`.
    let (signed_pos, replayed_pos) = parse_and_replay(vec![
        json!({
            "responseId": "vtx_buf_pos_close",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "<th" }] }
            }]
        }),
        json!({
            "responseId": "vtx_buf_pos_close",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "i", "thoughtSignature": "SIG_CLOSE" }] },
                "finishReason": "STOP"
            }]
        }),
    ])
    .await;
    assert_eq!(signed_pos.parts.len(), 1);
    assert_eq!(signed_pos.parts[0].thought_signature, "SIG_CLOSE");
    assert_eq!(signed_pos.parts[0].text.as_deref(), Some("<thi"));
    assert_eq!(
        replayed_pos,
        json!([
            { "text": "<thi", "thoughtSignature": "SIG_CLOSE" }
        ])
    );

    // Case 4: Positive control — repeated identical signature across buffered continuation
    // coalesces cleanly into a single signed `<thin` part.
    let (signed_same, replayed_same) = parse_and_replay(vec![
        json!({
            "responseId": "vtx_buf_pos_same",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "<thi", "thoughtSignature": "SIG_SAME" }] }
            }]
        }),
        json!({
            "responseId": "vtx_buf_pos_same",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "n", "thoughtSignature": "SIG_SAME" }] },
                "finishReason": "STOP"
            }]
        }),
    ])
    .await;
    assert_eq!(signed_same.parts.len(), 1);
    assert_eq!(signed_same.parts[0].thought_signature, "SIG_SAME");
    assert_eq!(signed_same.parts[0].text.as_deref(), Some("<thin"));
    assert_eq!(
        replayed_same,
        json!([
            { "text": "<thin", "thoughtSignature": "SIG_SAME" }
        ])
    );

    // Case 5: Single signed chunk with visible prefix + trailing holdback (`Partial <thi` +
    // SIG_WHOLE) coalesces its flushed tail back onto the same signed part at EOF, whereas a
    // subsequent unsigned continuation (`n`) stays unsigned without duplicating SIG_WHOLE.
    let (signed_whole, replayed_whole) = parse_and_replay(vec![json!({
        "responseId": "vtx_buf_whole_chunk",
        "candidates": [{
            "content": { "role": "model", "parts": [{ "text": "Partial <thi", "thoughtSignature": "SIG_WHOLE" }] },
            "finishReason": "STOP"
        }]
    })])
    .await;
    assert_eq!(signed_whole.parts.len(), 1);
    assert_eq!(signed_whole.parts[0].thought_signature, "SIG_WHOLE");
    assert_eq!(signed_whole.parts[0].text.as_deref(), Some("Partial <thi"));
    assert_eq!(
        replayed_whole,
        json!([
            { "text": "Partial <thi", "thoughtSignature": "SIG_WHOLE" }
        ])
    );

    let (signed_split_unsigned, replayed_split_unsigned) = parse_and_replay(vec![
        json!({
            "responseId": "vtx_buf_whole_then_unsigned",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "Partial <|sta", "thoughtSignature": "SIG_WHOLE" }] }
            }]
        }),
        json!({
            "responseId": "vtx_buf_whole_then_unsigned",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "r" }] },
                "finishReason": "STOP"
            }]
        }),
    ])
    .await;
    assert_eq!(signed_split_unsigned.parts.len(), 1);
    assert_eq!(
        signed_split_unsigned.parts[0].thought_signature,
        "SIG_WHOLE"
    );
    assert_eq!(
        signed_split_unsigned.parts[0].text.as_deref(),
        Some("Partial <|star")
    );
    assert_eq!(
        signed_split_unsigned.parts[0].segments,
        vec![
            VertexSignedSegment {
                text: "Partial ".to_owned(),
                thought_signature: Some("SIG_WHOLE".to_owned()),
            },
            VertexSignedSegment {
                text: "<|star".to_owned(),
                thought_signature: None,
            },
        ]
    );
    assert_eq!(
        replayed_split_unsigned,
        json!([
            { "text": "Partial ", "thoughtSignature": "SIG_WHOLE" },
            { "text": "<|star" }
        ])
    );

    // Signed holdback chunk followed by a trailing empty signed chunk replays the completed first
    // chunk and the separate trailing carrier verbatim.
    let (_signed_whole_trail, replayed_whole_trail) = parse_and_replay(vec![
        json!({
            "responseId": "vtx_buf_whole_then_trail_sig",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "Partial <thi", "thoughtSignature": "SIG_WHOLE" }] }
            }]
        }),
        json!({
            "responseId": "vtx_buf_whole_then_trail_sig",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "", "thoughtSignature": "SIG_TRAIL" }] },
                "finishReason": "STOP"
            }]
        }),
    ])
    .await;
    assert_eq!(
        replayed_whole_trail,
        json!([
            { "text": "Partial <thi", "thoughtSignature": "SIG_WHOLE" },
            { "text": "", "thoughtSignature": "SIG_TRAIL" }
        ])
    );
}

#[tokio::test]
async fn stream_markup_healer_preserves_non_coalescing_part_boundaries_for_stripped_and_buffered_signed_parts()
 {
    let config = VertexGeminiConfig::new(
        "gcp-sig-part-idx",
        VertexLocation::Global,
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-sig-part-idx").unwrap(),
        SecretHandleId::new("vertex-sig-part-idx-handle").unwrap(),
    );
    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"sig-part-idx-ctx"),
        compatibility_key: config.compatibility_key(),
        now_unix_ms: SystemClock.now_unix_ms(),
    };
    let hooks = VertexStreamHooks::new().with_stream_heal(Some(StreamHealConfig::default()));

    let parse_and_replay = |frames: Vec<Value>| {
        let config = config.clone();
        let ctx = ctx.clone();
        async move {
            let sse: Vec<Vec<u8>> = frames
                .iter()
                .map(|frame| format!("data: {frame}\n\n").into_bytes())
                .collect();
            let store = InMemoryReplayPayloadStore::new();
            let (tx, rx) = mpsc::channel(32);
            let res = parse_vertex_chunks_with_hooks(
                sse,
                &ctx,
                &LogicalCallIdAllocator::default(),
                Some(&store),
                hooks,
                &tx,
            )
            .await
            .expect("multi-part healed stream succeeds");
            drop(tx);
            let _ = drain_events(rx).await;

            let mut replay_plan = user_plan("gemini-2.5-pro", "follow up");
            replay_plan.messages.push(CanonicalMessage {
                entry_id: 2,
                parent_entry_id: Some(1),
                turn_id: TurnId::new(1),
                role: MessageRole::Assistant,
                content: res.assistant_content.clone(),
                created_at_unix_ms: 1_700_800_000_100,
                injection_receipts: Vec::new(),
            });
            replay_plan.messages.push(CanonicalMessage {
                entry_id: 3,
                parent_entry_id: Some(2),
                turn_id: TurnId::new(2),
                role: MessageRole::User,
                content: vec![ContentBlock::Text {
                    text: "continue".to_owned(),
                }],
                created_at_unix_ms: 1_700_800_000_200,
                injection_receipts: Vec::new(),
            });
            replay_plan.replay_attachments = res.replay_attachments.clone();
            let encoded = encode_vertex_request_with_options(
                &config,
                &replay_plan,
                &EncodeOptions::new().with_replay_store(&store),
            )
            .expect("encode replay");
            encoded.body["contents"][1]["parts"].clone()
        }
    };

    // Case 1: Signed stripped-markup `part_1` (`part_idx > 0`) must NOT coalesce backwards onto
    // unsigned `part_0`.
    let replayed_stripped = parse_and_replay(vec![json!({
        "responseId": "vtx_part1_stripped",
        "candidates": [{
            "content": { "role": "model", "parts": [
                { "text": "Unsigned part zero" },
                { "text": "<|end|>", "thoughtSignature": "SIG_STRIP" }
            ] },
            "finishReason": "STOP"
        }]
    })])
    .await;
    assert_eq!(
        replayed_stripped,
        json!([
            { "text": "Unsigned part zero" },
            { "text": "", "thoughtSignature": "SIG_STRIP" }
        ])
    );

    // Case 2: Signed buffered `part_1` (`<thi` + SIG_BUF) followed by unsigned visible text in the
    // next chunk must NOT coalesce SIG_BUF backwards onto `part_0`.
    let replayed_buffered_visible = parse_and_replay(vec![
        json!({
            "responseId": "vtx_part1_buffered_visible",
            "candidates": [{
                "content": { "role": "model", "parts": [
                    { "text": "Unsigned part zero" },
                    { "text": "<thi", "thoughtSignature": "SIG_BUF" }
                ] }
            }]
        }),
        json!({
            "responseId": "vtx_part1_buffered_visible",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "s is visible" }] },
                "finishReason": "STOP"
            }]
        }),
    ])
    .await;
    assert_eq!(
        replayed_buffered_visible,
        json!([
            { "text": "Unsigned part zero" },
            { "text": "", "thoughtSignature": "SIG_BUF" },
            { "text": "<this is visible" }
        ])
    );

    // Case 3: Signed buffered `part_1` (`<thi` + SIG_BUF_EOF) flushed at EOF must remain separate
    // from unsigned `part_0`.
    let replayed_buffered_eof = parse_and_replay(vec![json!({
        "responseId": "vtx_part1_buffered_eof",
        "candidates": [{
            "content": { "role": "model", "parts": [
                { "text": "Unsigned part zero" },
                { "text": "<thi", "thoughtSignature": "SIG_BUF_EOF" }
            ] },
            "finishReason": "STOP"
        }]
    })])
    .await;
    assert_eq!(
        replayed_buffered_eof,
        json!([
            { "text": "Unsigned part zero" },
            { "text": "<thi", "thoughtSignature": "SIG_BUF_EOF" }
        ])
    );

    // Case 4: Empty thinking block spanning `part_1` (`<think>`) into next chunk (`</think>` +
    // SIG_EMPTY_THINK) must NOT coalesce SIG_EMPTY_THINK backwards onto unsigned `part_0`.
    let replayed_empty_think = parse_and_replay(vec![
        json!({
            "responseId": "vtx_part1_empty_think",
            "candidates": [{
                "content": { "role": "model", "parts": [
                    { "text": "Unsigned part zero" },
                    { "text": "<think>" }
                ] }
            }]
        }),
        json!({
            "responseId": "vtx_part1_empty_think",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "</think>", "thoughtSignature": "SIG_EMPTY_THINK" }] },
                "finishReason": "STOP"
            }]
        }),
    ])
    .await;
    assert_eq!(
        replayed_empty_think,
        json!([
            { "text": "Unsigned part zero" },
            { "text": "", "thoughtSignature": "SIG_EMPTY_THINK" }
        ])
    );
}

#[cfg(unix)]
#[tokio::test]
async fn process_command_runner_scrubs_redactor_secrets_with_special_bytes_before_truncation() {
    use std::os::unix::fs::PermissionsExt as _;

    let dir = TempDir::new().expect("tempdir");
    let empty_home = dir.path().join("home");
    std::fs::create_dir_all(&empty_home).expect("create empty home");

    let raw_adc_secret = "1//0gVERTEX_GCLOUD_SECRET/alpha+beta=gamma";
    let encoded_adc_secret: String =
        form_urlencoded::byte_serialize(raw_adc_secret.as_bytes()).collect();
    let punct_secret = "svc@corp$GCLOUD_PUNCT&SECRET_VALUE";
    let space_secret = "gcloud secret phrase with spaces XYZ";

    let shared_redactor = StreamingLiteralRedactor::with_default_limit(vec![
        ProtectedSecret::new(
            "adc_encoded",
            encoded_adc_secret.as_str(),
            b"[REDACTED]".to_vec(),
        ),
        ProtectedSecret::new("punct_secret", punct_secret, b"[REDACTED]".to_vec()),
        ProtectedSecret::new("space_secret", space_secret, b"[REDACTED]".to_vec()),
    ])
    .expect("build redactor");

    // 496 bytes of padding so each secret straddles the 512-byte excerpt truncation boundary.
    let pad = "pad ".repeat(124);
    assert_eq!(pad.len(), 496);

    let cases: &[(&str, &str, &[&str])] = &[
        (
            "gcloud_encoded.sh",
            &encoded_adc_secret,
            &[
                "1%2F%2F",
                "0gVERTEX_GCLOUD",
                "VERTEX_GCLOUD_SECRET",
                "alpha%2Fbeta",
            ],
        ),
        (
            "gcloud_punct.sh",
            punct_secret,
            &["svc@corp", "GCLOUD_PUNCT", "SECRET_VALUE"],
        ),
        (
            "gcloud_space.sh",
            space_secret,
            &["gcloud secret", "phrase with", "spaces XYZ"],
        ),
    ];

    for &(script_name, secret_payload, forbidden_fragments) in cases {
        let script_path = dir.path().join(script_name);
        let stderr_file = dir.path().join(format!("{script_name}.stderr"));
        let full_stderr = format!("{pad}detail={secret_payload} trailing_after_512_bytes\n");
        std::fs::write(&stderr_file, &full_stderr).expect("write stderr fixture");
        let script_body = format!("#!/bin/sh\ncat '{}' >&2\nexit 1\n", stderr_file.display());
        std::fs::write(&script_path, script_body).expect("write script");
        std::fs::set_permissions(&script_path, std::fs::Permissions::from_mode(0o700))
            .expect("chmod script");

        let chain = VertexAuthChain::new(
            Arc::new(MapVertexEnv::new().with_home_dir(&empty_home)),
            Arc::new(MockAuthTransport::returning(Err(VertexError::Auth(
                "http unused".to_owned(),
            )))),
            Arc::new(ProcessCommandRunner),
            Arc::new(SystemClock),
            VertexAuthChainOptions::new()
                .with_allow_gcloud_cli(true)
                .with_gcloud_program(script_path.to_string_lossy().into_owned()),
        )
        .with_secret_redactor(shared_redactor.clone());

        let err = chain.resolve().await.unwrap_err();
        assert!(matches!(err, VertexError::Auth(_)));
        let msg = err.to_string();
        assert!(
            msg.contains("exited with code Some(1)"),
            "expected non-zero gcloud exit diagnostic for {script_name}: {msg}"
        );
        for &fragment in forbidden_fragments {
            assert!(
                !msg.contains(fragment),
                "ProcessCommandRunner -> resolve_gcloud_cli_token leaked `{fragment}` for {script_name}: {msg}"
            );
        }
    }
}

#[tokio::test]
async fn gcloud_cli_error_scrubs_special_byte_session_secrets_straddling_excerpt_limit() {
    let empty_home = TempDir::new().expect("empty home");
    let encoded_secret: String =
        form_urlencoded::byte_serialize(b"1//0gCROSS_PLATFORM/secret+val=1").collect();
    let punct_secret = "acct@domain$SPECIAL_TOKEN&tail";
    let space_secret = "multi word registered session secret";

    let shared_redactor = StreamingLiteralRedactor::with_default_limit(vec![
        ProtectedSecret::new(
            "cp_encoded",
            encoded_secret.as_str(),
            b"[REDACTED]".to_vec(),
        ),
        ProtectedSecret::new("cp_punct", punct_secret, b"[REDACTED]".to_vec()),
        ProtectedSecret::new("cp_space", space_secret, b"[REDACTED]".to_vec()),
    ])
    .expect("build redactor");

    // Verify VertexCommandOutput Debug redacts stderr as well as stdout.
    let output_dbg = format!(
        "{:?}",
        VertexCommandOutput {
            success: false,
            exit_code: Some(1),
            stdout: Zeroizing::new(punct_secret.to_owned()),
            stderr: format!("leaked {encoded_secret} {punct_secret} {space_secret}"),
        }
    );
    assert!(!output_dbg.contains(&encoded_secret));
    assert!(!output_dbg.contains(punct_secret));
    assert!(!output_dbg.contains(space_secret));

    let pad = "pad ".repeat(124);
    for (secret, forbidden) in [
        (encoded_secret.as_str(), "0gCROSS_PLATFORM"),
        (punct_secret, "acct@domain"),
        (space_secret, "multi word registered"),
    ] {
        let runner = Arc::new(MockCommandRunner::returning(Ok(VertexCommandOutput {
            success: false,
            exit_code: Some(1),
            stdout: Zeroizing::new(String::new()),
            stderr: format!("{pad}detail={secret} tail"),
        })));
        let chain = VertexAuthChain::new(
            Arc::new(MapVertexEnv::new().with_home_dir(empty_home.path())),
            Arc::new(MockAuthTransport::returning(Err(VertexError::Auth(
                "http unused".to_owned(),
            )))),
            runner,
            Arc::new(SystemClock),
            VertexAuthChainOptions::new().with_allow_gcloud_cli(true),
        )
        .with_secret_redactor(shared_redactor.clone());

        let msg = chain.resolve().await.unwrap_err().to_string();
        assert!(
            !msg.contains(forbidden) && !msg.contains(secret),
            "gcloud error leaked `{forbidden}`: {msg}"
        );
    }
}

#[tokio::test]
async fn healed_and_native_thought_parts_never_coalesce_or_corrupt_thought_signatures() {
    let config = VertexGeminiConfig::new(
        "gcp-thought-origin",
        VertexLocation::Global,
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-thought-origin").unwrap(),
        SecretHandleId::new("vertex-thought-origin-handle").unwrap(),
    );
    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"thought-origin-ctx"),
        compatibility_key: config.compatibility_key(),
        now_unix_ms: SystemClock.now_unix_ms(),
    };
    let hooks = VertexStreamHooks::with_defaults();

    // Case A: Healed `<think>` followed by signed native `thought: true` (`part_idx == 0`) must
    // NOT coalesce into one signed thought part.
    let frames_a = [
        json!({
            "responseId": "vtx_origin_a",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "<think>leaked</think>" }] }
            }]
        }),
        json!({
            "responseId": "vtx_origin_a",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "thought": true, "text": "native", "thoughtSignature": "SIG_NATIVE" }] },
                "finishReason": "STOP"
            }]
        }),
    ];
    let chunks_a: Vec<Vec<u8>> = frames_a
        .iter()
        .map(|frame| format!("data: {frame}\n\n").into_bytes())
        .collect();
    let store_a = InMemoryReplayPayloadStore::new();
    let (tx_a, rx_a) = mpsc::channel(32);
    let res_a = parse_vertex_chunks_with_hooks(
        chunks_a,
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&store_a),
        hooks,
        &tx_a,
    )
    .await
    .expect("healed then signed native thought succeeds");
    drop(tx_a);
    let _ = drain_events(rx_a).await;

    assert_eq!(
        res_a.assistant_content,
        vec![
            ContentBlock::Reasoning {
                text: "leaked".to_owned(),
                signature: None,
            },
            ContentBlock::Reasoning {
                text: "native".to_owned(),
                signature: Some("SIG_NATIVE".to_owned()),
            },
        ]
    );
    let raw_signed_a = load_verified_payload(&store_a, &res_a.replay_attachments[0].payload_ref)
        .expect("load signed a")
        .expect("signed a present");
    let signed_a: VertexSignedBlocksPayload =
        serde_json::from_slice(&raw_signed_a).expect("decode signed a");
    assert_eq!(signed_a.parts.len(), 1);
    assert_eq!(signed_a.parts[0].thought_signature, "SIG_NATIVE");
    assert_eq!(signed_a.parts[0].text.as_deref(), Some("native"));

    // Case B: Unsigned native thought -> healed `<think>` -> signed native thought keeps all three
    // parts distinct so `SIG_NATIVE_2` never wraps the healed reasoning text.
    let frames_b = [
        json!({
            "responseId": "vtx_origin_b",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "thought": true, "text": "open " }] }
            }]
        }),
        json!({
            "responseId": "vtx_origin_b",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "<think>healed</think>" }] }
            }]
        }),
        json!({
            "responseId": "vtx_origin_b",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "thought": true, "text": "signed", "thoughtSignature": "SIG_NATIVE_2" }] },
                "finishReason": "STOP"
            }]
        }),
    ];
    let chunks_b: Vec<Vec<u8>> = frames_b
        .iter()
        .map(|frame| format!("data: {frame}\n\n").into_bytes())
        .collect();
    let store_b = InMemoryReplayPayloadStore::new();
    let (tx_b, rx_b) = mpsc::channel(32);
    let res_b = parse_vertex_chunks_with_hooks(
        chunks_b,
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&store_b),
        hooks,
        &tx_b,
    )
    .await
    .expect("interleaved native/healed/signed thought succeeds");
    drop(tx_b);
    let _ = drain_events(rx_b).await;

    assert_eq!(
        res_b.assistant_content,
        vec![
            ContentBlock::Reasoning {
                text: "open ".to_owned(),
                signature: None,
            },
            ContentBlock::Reasoning {
                text: "healed".to_owned(),
                signature: None,
            },
            ContentBlock::Reasoning {
                text: "signed".to_owned(),
                signature: Some("SIG_NATIVE_2".to_owned()),
            },
        ]
    );
    let raw_signed_b = load_verified_payload(&store_b, &res_b.replay_attachments[0].payload_ref)
        .expect("load signed b")
        .expect("signed b present");
    let signed_b: VertexSignedBlocksPayload =
        serde_json::from_slice(&raw_signed_b).expect("decode signed b");
    assert_eq!(signed_b.parts.len(), 1);
    assert_eq!(signed_b.parts[0].thought_signature, "SIG_NATIVE_2");
    assert_eq!(signed_b.parts[0].text.as_deref(), Some("signed"));
}

#[tokio::test]
async fn stream_markup_healer_resets_code_span_indent_and_escape_state_across_part_boundaries() {
    let config = VertexGeminiConfig::new(
        "gcp-healer-reset",
        VertexLocation::Global,
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-healer-reset").unwrap(),
        SecretHandleId::new("vertex-healer-reset-handle").unwrap(),
    );
    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"healer-reset-ctx"),
        compatibility_key: config.compatibility_key(),
        now_unix_ms: SystemClock.now_unix_ms(),
    };
    let hooks = VertexStreamHooks::with_defaults();

    let cases = [
        (
            "unclosed_inline_code",
            json!([
                { "text": "Note: `unclosed" },
                { "text": "<think>PRIVATE_INLINE</think>Answer" }
            ]),
            "PRIVATE_INLINE",
        ),
        (
            "unclosed_fenced_code",
            json!([
                { "text": "```rust\nfn main()" },
                { "text": "<think>PRIVATE_FENCE</think>Answer" }
            ]),
            "PRIVATE_FENCE",
        ),
        (
            "dirty_line_indent",
            json!([
                { "text": "Prefix without newline" },
                { "text": "```thinking\nSECRET_INDENT\n```\nAnswer" }
            ]),
            "SECRET_INDENT",
        ),
        (
            "trailing_escape_backslash",
            json!([
                { "text": "Trailing \\" },
                { "text": "```thinking\nSECRET_ESCAPED\n```\nAnswer" }
            ]),
            "SECRET_ESCAPED",
        ),
        (
            "across_native_thought_boundary",
            json!([
                { "text": "Note: `unclosed" },
                { "thought": true, "text": "native" },
                { "text": "<think>SECRET_POST_THOUGHT</think>Answer" }
            ]),
            "SECRET_POST_THOUGHT",
        ),
    ];

    for (label, parts, secret_reasoning) in cases {
        let body = json!({
            "responseId": format!("vtx_reset_{label}"),
            "candidates": [{
                "content": { "role": "model", "parts": parts },
                "finishReason": "STOP"
            }]
        });
        let (tx, rx) = mpsc::channel(32);
        let res = parse_vertex_body_with_hooks(
            body.to_string().as_bytes(),
            &ctx,
            &LogicalCallIdAllocator::default(),
            None,
            hooks,
            &tx,
        )
        .await
        .unwrap_or_else(|err| panic!("case {label} failed: {err}"));
        drop(tx);
        let events = drain_events(rx).await;

        let visible_deltas: String = events
            .iter()
            .filter_map(|ev| match ev {
                ProviderEvent::TextDelta { delta } => Some(delta.as_str()),
                _ => None,
            })
            .collect();
        assert!(
            !visible_deltas.contains(secret_reasoning) && !visible_deltas.contains("<think>"),
            "case {label} leaked reasoning into TextDelta: {visible_deltas:?}"
        );
        assert!(
            visible_deltas.contains("Answer"),
            "case {label} dropped visible answer: {visible_deltas:?}"
        );

        let visible_blocks: String = res
            .assistant_content
            .iter()
            .filter_map(|blk| match blk {
                ContentBlock::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert!(
            !visible_blocks.contains(secret_reasoning),
            "case {label} leaked reasoning into ContentBlock::Text: {visible_blocks:?}"
        );

        let reasoning_blocks: String = res
            .assistant_content
            .iter()
            .filter_map(|blk| match blk {
                ContentBlock::Reasoning { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert!(
            reasoning_blocks.contains(secret_reasoning),
            "case {label} did not route `{secret_reasoning}` into Reasoning: {reasoning_blocks:?}"
        );
    }
}

#[tokio::test]
async fn stream_markup_healer_isolates_empty_buffer_dsml_and_harmony_signatures_without_bleed() {
    let config = VertexGeminiConfig::new(
        "gcp-empty-nonprose",
        VertexLocation::Global,
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-empty-nonprose").unwrap(),
        SecretHandleId::new("vertex-empty-nonprose-handle").unwrap(),
    );
    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"empty-nonprose-ctx"),
        compatibility_key: config.compatibility_key(),
        now_unix_ms: SystemClock.now_unix_ms(),
    };
    let hooks = VertexStreamHooks::with_defaults();

    let parse_and_replay = |frames: Vec<Value>| {
        let cfg = config.clone();
        let ctx_clone = ctx.clone();
        async move {
            let sse: Vec<Vec<u8>> = frames
                .iter()
                .map(|frame| format!("data: {frame}\n\n").into_bytes())
                .collect();
            let store = InMemoryReplayPayloadStore::new();
            let (tx, rx) = mpsc::channel(32);
            let res = parse_vertex_chunks_with_hooks(
                sse,
                &ctx_clone,
                &LogicalCallIdAllocator::default(),
                Some(&store),
                hooks,
                &tx,
            )
            .await
            .expect("parse chunks");
            drop(tx);
            let _ = drain_events(rx).await;

            let mut plan = user_plan("gemini-2.5-pro", "follow up");
            plan.messages.push(CanonicalMessage {
                entry_id: 2,
                parent_entry_id: Some(1),
                turn_id: TurnId::new(1),
                role: MessageRole::Assistant,
                content: res.assistant_content.clone(),
                created_at_unix_ms: 1_700_800_000_100,
                injection_receipts: Vec::new(),
            });
            plan.messages.push(CanonicalMessage {
                entry_id: 3,
                parent_entry_id: Some(2),
                turn_id: TurnId::new(2),
                role: MessageRole::User,
                content: vec![ContentBlock::Text {
                    text: "next".to_owned(),
                }],
                created_at_unix_ms: 1_700_800_000_200,
                injection_receipts: Vec::new(),
            });
            plan.replay_attachments = res.replay_attachments;
            let encoded = encode_vertex_request_with_options(
                &cfg,
                &plan,
                &EncodeOptions::new().with_replay_store(&store),
            )
            .expect("encode replay");
            encoded.body["contents"][1]["parts"].clone()
        }
    };

    // Case 1: Unsigned `"Hello"` followed by DSML envelope with `SIG_DSML` (`buf.is_empty()` in
    // `InDsmlEnvelope`) must NEVER retroactively sign `"Hello"`.
    let replayed_dsml = parse_and_replay(vec![
        json!({
            "responseId": "vtx_dsml_bleed",
            "candidates": [{ "content": { "role": "model", "parts": [{ "text": "Hello" }] } }]
        }),
        json!({
            "responseId": "vtx_dsml_bleed",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "<｜DSML｜function_calls>payload", "thoughtSignature": "SIG_DSML" }] },
                "finishReason": "STOP"
            }]
        }),
    ])
    .await;
    assert_eq!(
        replayed_dsml,
        json!([
            { "text": "Hello" },
            { "text": "", "thoughtSignature": "SIG_DSML" }
        ])
    );

    // Case 2: Unsigned `"Hello"` followed by Harmony tool body with `SIG_HARM` (`buf.is_empty()`
    // in `HarmonyToolBody`) must NEVER retroactively sign `"Hello"`.
    let replayed_harmony_tool = parse_and_replay(vec![
        json!({
            "responseId": "vtx_harmony_tool_bleed",
            "candidates": [{ "content": { "role": "model", "parts": [{ "text": "Hello" }] } }]
        }),
        json!({
            "responseId": "vtx_harmony_tool_bleed",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "<|channel|>commentary to=functions.read<|message|>{\"p\":1}", "thoughtSignature": "SIG_HARM" }] },
                "finishReason": "STOP"
            }]
        }),
    ])
    .await;
    assert_eq!(
        replayed_harmony_tool,
        json!([
            { "text": "Hello" },
            { "text": "", "thoughtSignature": "SIG_HARM" }
        ])
    );

    // Case 3: Unsigned `"Hello"` followed by `<|start|>` (`SIG_1`, empty-buffer
    // `HarmonyAfterStart`) + `assistant<|channel|>final<|message|>Answer` (`SIG_1`) keeps
    // `"Hello"` unsigned and replays each signed wire chunk verbatim without bleeding onto `"Hello"`.
    let replayed_harmony_same = parse_and_replay(vec![
        json!({
            "responseId": "vtx_harmony_start_same",
            "candidates": [{ "content": { "role": "model", "parts": [{ "text": "Hello" }] } }]
        }),
        json!({
            "responseId": "vtx_harmony_start_same",
            "candidates": [{ "content": { "role": "model", "parts": [{ "text": "<|start|>", "thoughtSignature": "SIG_1" }] } }]
        }),
        json!({
            "responseId": "vtx_harmony_start_same",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "assistant<|channel|>final<|message|>Answer", "thoughtSignature": "SIG_1" }] },
                "finishReason": "STOP"
            }]
        }),
    ])
    .await;
    assert_eq!(
        replayed_harmony_same,
        json!([
            { "text": "Hello" },
            { "text": "", "thoughtSignature": "SIG_1" },
            { "text": "Answer", "thoughtSignature": "SIG_1" }
        ])
    );

    // Case 4: Partial DSML closer `</｜DSML` inside `InDsmlEnvelope` is suppressed (NOT visible
    // holdback), so closing DSML followed by an unsigned `<thi` holdback at EOF keeps
    // `SIG_DSML_PARTIAL` separate from `<thi`.
    let replayed_dsml_partial = parse_and_replay(vec![
        json!({
            "responseId": "vtx_dsml_partial",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "<｜DSML｜function_calls>payload</｜DSML", "thoughtSignature": "SIG_DSML_PARTIAL" }] }
            }]
        }),
        json!({
            "responseId": "vtx_dsml_partial",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "｜function_calls><thi" }] },
                "finishReason": "STOP"
            }]
        }),
    ])
    .await;
    assert_eq!(
        replayed_dsml_partial,
        json!([
            { "text": "", "thoughtSignature": "SIG_DSML_PARTIAL" },
            { "text": "<thi" }
        ])
    );
}

#[tokio::test]
async fn endpoint_override_and_auth_urls_reject_backslash_control_char_and_slashless_traversal() {
    let bad_urls = [
        "https://proxy.example\\v1\\..\\admin/sub",
        "https://proxy.example/v1/.\t./admin",
        "https://proxy.example/v1/.\r\n./admin",
        "https:proxy.example/v1/../admin",
        "https://proxy.example/v1/%2e%2e/admin",
        "https://proxy.example/v1/./admin",
        "https://user:pass@proxy.example/v1",
    ];

    for bad in bad_urls {
        let cfg = VertexGeminiConfig::new(
            "gcp-url-guard",
            VertexLocation::Global,
            "gemini-2.5-pro",
            ProviderAccountAffinity::new("acct-url-guard").unwrap(),
            SecretHandleId::new("vertex-url-guard-handle").unwrap(),
        )
        .with_endpoint_override(bad);
        assert!(
            matches!(cfg.validate(), Err(VertexError::InvalidConfig(_))),
            "validate() must reject endpoint_override `{bad:?}`"
        );
        assert!(
            matches!(
                cfg.endpoint_url_for_model("gemini-2.5-pro"),
                Err(VertexError::InvalidConfig(_))
            ),
            "endpoint_url_for_model() must reject endpoint_override `{bad:?}`"
        );
    }

    // Positive control: clean custom path override continues to resolve.
    let valid_cfg = VertexGeminiConfig::new(
        "gcp-url-guard",
        VertexLocation::Global,
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-url-guard").unwrap(),
        SecretHandleId::new("vertex-url-guard-handle").unwrap(),
    )
    .with_endpoint_override("https://proxy.example/custom/v1");
    let resolved = valid_cfg
        .endpoint_url_for_model("gemini-2.5-pro")
        .expect("clean custom override succeeds");
    assert_eq!(
        resolved.as_str(),
        "https://proxy.example/custom/v1/projects/gcp-url-guard/locations/global/publishers/google/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
    );

    // OAuth / metadata URLs in `VertexAuthChain` reject the same backslash/control/slashless vectors.
    let empty_home = TempDir::new().expect("empty home");
    for bad in [
        "http://169.254.169.254\\computeMetadata\\..\\secret",
        "http://169.254.169.254/computeMetadata/.\t./secret",
        "http:169.254.169.254/computeMetadata/../secret",
        "http://169.254.169.254/computeMetadata/%2e%2e/secret",
    ] {
        let chain = VertexAuthChain::new(
            Arc::new(MapVertexEnv::new().with_home_dir(empty_home.path())),
            Arc::new(MockAuthTransport::returning(Ok(VertexAuthHttpResponse {
                status: 200,
                headers: BTreeMap::new(),
                body: Zeroizing::new(
                    br#"{"access_token":"ya29.unused","expires_in":3600}"#.to_vec(),
                ),
            }))),
            Arc::new(MockCommandRunner::returning(Err(VertexError::Auth(
                "cli unused".to_owned(),
            )))),
            Arc::new(SystemClock),
            VertexAuthChainOptions::new()
                .with_allow_gce_metadata(true)
                .with_metadata_token_url_override(bad),
        );
        assert!(
            matches!(chain.resolve().await, Err(VertexError::Auth(_))),
            "metadata_token_url `{bad:?}` must be rejected"
        );
    }
}

struct MutableTestEnv {
    vars: Mutex<BTreeMap<String, String>>,
    home: std::path::PathBuf,
}

impl MutableTestEnv {
    fn new(home: std::path::PathBuf) -> Self {
        Self {
            vars: Mutex::new(BTreeMap::new()),
            home,
        }
    }

    fn set(&self, key: &str, value: &str) {
        self.vars
            .lock()
            .unwrap()
            .insert(key.to_owned(), value.to_owned());
    }

    fn remove(&self, key: &str) {
        self.vars.lock().unwrap().remove(key);
    }
}

impl VertexEnv for MutableTestEnv {
    fn get(&self, key: &str) -> Option<String> {
        self.vars.lock().unwrap().get(key).cloned()
    }

    fn home_dir(&self) -> Option<std::path::PathBuf> {
        Some(self.home.clone())
    }
}

struct SequencedAuthTransport {
    responses: Mutex<std::collections::VecDeque<VertexAuthHttpResponse>>,
}

impl SequencedAuthTransport {
    fn new(responses: Vec<VertexAuthHttpResponse>) -> Self {
        Self {
            responses: Mutex::new(responses.into()),
        }
    }
}

#[async_trait]
impl VertexAuthTransport for SequencedAuthTransport {
    async fn send(
        &self,
        _req: VertexAuthHttpRequest,
    ) -> Result<VertexAuthHttpResponse, VertexError> {
        self.responses
            .lock()
            .unwrap()
            .pop_front()
            .ok_or_else(|| VertexError::Auth("no more mock auth responses".to_owned()))
    }
}

#[tokio::test]
async fn vertex_auth_broker_handles_expiry_narrowing_refreshes_while_enforcing_external_epoch_fences()
 {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind mock");
    let addr = listener.local_addr().expect("mock addr");
    let seen_tokens = Arc::new(Mutex::new(Vec::<String>::new()));
    let seen_srv = Arc::clone(&seen_tokens);

    let server = tokio::spawn(async move {
        for _ in 0..6 {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let req = read_http_request(&mut stream).await;
            if let Some(auth_val) = req.headers.get("authorization") {
                seen_srv.lock().unwrap().push(auth_val.clone());
            }
            let body = json!({
                "responseId": "vtx_narrow_ok",
                "candidates": [{
                    "content": { "role": "model", "parts": [{ "text": "ok" }] },
                    "finishReason": "STOP"
                }]
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(resp.as_bytes()).await.expect("write resp");
        }
    });

    let empty_home = TempDir::new().expect("empty home");
    let env = Arc::new(MutableTestEnv::new(empty_home.path().to_path_buf()));
    env.set("GOOGLE_OAUTH_ACCESS_TOKEN", "ya29.TIER1_ENV_NO_EXPIRY");

    let transport = Arc::new(SequencedAuthTransport::new(vec![
        VertexAuthHttpResponse {
            status: 200,
            headers: BTreeMap::new(),
            body: Zeroizing::new(
                br#"{"access_token":"ya29.META_ONE_HOUR","expires_in":3600}"#.to_vec(),
            ),
        },
        VertexAuthHttpResponse {
            status: 200,
            headers: BTreeMap::new(),
            body: Zeroizing::new(
                br#"{"access_token":"ya29.META_FIVE_MIN","expires_in":300}"#.to_vec(),
            ),
        },
    ]));

    let config = VertexGeminiConfig::new(
        "gcp-epoch-narrow",
        VertexLocation::Global,
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-epoch-narrow").unwrap(),
        SecretHandleId::new("vertex-epoch-narrow-handle").unwrap(),
    )
    .with_endpoint_override(format!("http://{addr}/v1"));
    let registration = VertexBrokerRegistration::for_config(&config).expect("registration");

    let epochs = LiveEpochFence::initial();
    let scoped_broker =
        Arc::new(ScopedHttpCredentialBroker::new(epochs.clone()).expect("scoped broker"));
    let chain = Arc::new(VertexAuthChain::new(
        env.clone(),
        transport,
        Arc::new(MockCommandRunner::returning(Err(VertexError::Auth(
            "cli unused".to_owned(),
        )))),
        Arc::new(SystemClock),
        VertexAuthChainOptions::new().with_allow_gce_metadata(true),
    ));
    let auth_broker = Arc::new(VertexAuthBroker::new(
        chain,
        scoped_broker.clone(),
        registration,
    ));

    // Provider A uses live `EpochProvider`; Provider B uses default `StaticEpochProvider`.
    let provider_live = VertexGeminiProvider::new(config.clone(), auth_broker.clone())
        .expect("live provider")
        .with_epoch_provider(Arc::new(epochs.clone()));
    let provider_static =
        VertexGeminiProvider::new(config.clone(), auth_broker.clone()).expect("static provider");

    // Turn 1: Tier-1 env token (`expires_at: None`) succeeds.
    let (tx1, rx1) = mpsc::channel(16);
    provider_live
        .stream_turn_typed(user_plan("gemini-2.5-pro", "turn 1"), tx1)
        .await
        .expect("turn 1 env token succeeds");
    let _ = drain_events(rx1).await;

    // Turn 2: Unset env token & invalidate -> resolves 1h metadata token (`None -> Some(3600s)`
    // narrows expiry and bumps `capability_epoch` mid-call). Must NOT self-inflict `StaleEpoch`!
    env.remove("GOOGLE_OAUTH_ACCESS_TOKEN");
    let _ = auth_broker.invalidate_token().await;
    let (tx2, rx2) = mpsc::channel(16);
    provider_live
        .stream_turn_typed(user_plan("gemini-2.5-pro", "turn 2"), tx2)
        .await
        .expect("turn 2 None->Some expiry narrowing succeeds");
    let _ = drain_events(rx2).await;

    // Turn 3: Default `StaticEpochProvider` provider still succeeds while zero external bumps occurred.
    let (tx3, rx3) = mpsc::channel(16);
    provider_static
        .stream_turn_typed(user_plan("gemini-2.5-pro", "turn 3 static"), tx3)
        .await
        .expect("turn 3 static epoch provider succeeds across self-inflicted bump");
    let _ = drain_events(rx3).await;

    // Turn 4: Invalidate 1h token -> resolves shorter 5m token (`3600s -> 300s` narrows expiry
    // again). Both live and static providers must continue succeeding.
    let _ = auth_broker.invalidate_token().await;
    let (tx4, rx4) = mpsc::channel(16);
    provider_live
        .stream_turn_typed(user_plan("gemini-2.5-pro", "turn 4 shorter ttl"), tx4)
        .await
        .expect("turn 4 1h->5m expiry narrowing succeeds");
    let _ = drain_events(rx4).await;

    let (tx5, rx5) = mpsc::channel(16);
    provider_static
        .stream_turn_typed(user_plan("gemini-2.5-pro", "turn 5 static"), tx5)
        .await
        .expect("turn 5 static epoch provider succeeds after second self-inflicted bump");
    let _ = drain_events(rx5).await;

    // Security negative control: an EXTERNAL capability epoch bump (e.g. revocation or policy
    // narrowing outside `VertexAuthBroker`) MUST STILL fail closed with `SdkError::StaleEpoch`!
    let _ = epochs.bump_capability().expect("external bump");
    let (tx_stale, _rx_stale) = mpsc::channel(16);
    let err_static = provider_static
        .stream_turn_typed(user_plan("gemini-2.5-pro", "stale static"), tx_stale)
        .await
        .unwrap_err();
    assert!(
        matches!(err_static, VertexError::Broker(SdkError::StaleEpoch { .. })),
        "external capability bump must fail static provider with StaleEpoch, got {err_static:?}"
    );

    // Live provider reflecting the external bump succeeds cleanly on Turn 6.
    let (tx6, rx6) = mpsc::channel(16);
    provider_live
        .stream_turn_typed(
            user_plan("gemini-2.5-pro", "turn 6 post external bump"),
            tx6,
        )
        .await
        .expect("live provider aligned with external bump succeeds");
    let _ = drain_events(rx6).await;

    server.await.expect("server join");
    let tokens = seen_tokens.lock().unwrap();
    assert_eq!(
        tokens.as_slice(),
        &[
            "Bearer ya29.TIER1_ENV_NO_EXPIRY".to_owned(),
            "Bearer ya29.META_ONE_HOUR".to_owned(),
            "Bearer ya29.META_ONE_HOUR".to_owned(),
            "Bearer ya29.META_FIVE_MIN".to_owned(),
            "Bearer ya29.META_FIVE_MIN".to_owned(),
            "Bearer ya29.META_FIVE_MIN".to_owned(),
        ]
    );
}

#[tokio::test]
async fn vertex_sse_and_json_parsers_enforce_max_line_and_body_byte_bounds() {
    let config = VertexGeminiConfig::new(
        "gcp-sse-bounds",
        VertexLocation::Global,
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-sse-bounds").unwrap(),
        SecretHandleId::new("vertex-sse-bounds-handle").unwrap(),
    );
    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"sse-bounds-ctx"),
        compatibility_key: config.compatibility_key(),
        now_unix_ms: SystemClock.now_unix_ms(),
    };
    let alloc = LogicalCallIdAllocator::default();

    // 1. Single SSE `data:` frame exceeding `MAX_SSE_LINE_BYTES` (4 MiB) fails closed in
    //    `VertexSseParser::push_chunk`.
    let oversized_text = "x".repeat(MAX_SSE_LINE_BYTES + 1_024);
    let oversized_frame = format!(
        "data: {{\"candidates\":[{{\"content\":{{\"parts\":[{{\"text\":\"{oversized_text}\"}}]}},\"finishReason\":\"STOP\"}}]}}\n\n"
    );
    let mut parser = VertexSseParser::new();
    let (tx1, _rx1) = mpsc::channel(8);
    let err_line = parser
        .push_chunk(oversized_frame.as_bytes(), &ctx, &alloc, &tx1)
        .await
        .unwrap_err();
    assert!(
        matches!(err_line, VertexError::MalformedResponse(ref msg) if msg.contains("exceeds maximum allowed")),
        "expected MalformedResponse line/frame size error, got {err_line:?}"
    );

    // 2. Multi-line `data:` SSE frame whose individual lines are < 4 MiB but whose joined payload
    //    exceeds `MAX_SSE_LINE_BYTES` also fails closed (`FrameTooLong`).
    let half_line = "a".repeat((MAX_SSE_LINE_BYTES / 2) + 512);
    let multi_data_frame = format!("data: {half_line}\ndata: {half_line}\n\n");
    let mut parser_multi = VertexSseParser::new();
    let (tx2, _rx2) = mpsc::channel(8);
    let err_frame = parser_multi
        .push_chunk(multi_data_frame.as_bytes(), &ctx, &alloc, &tx2)
        .await
        .unwrap_err();
    assert!(
        matches!(err_frame, VertexError::MalformedResponse(ref msg) if msg.contains("exceeds maximum allowed")),
        "expected FrameTooLong error on oversized multi-line data frame, got {err_frame:?}"
    );

    // 3. `parse_vertex_stream_with_hooks` rejects SSE bodies larger than `MAX_SSE_BODY_BYTES`.
    let oversized_body = vec![b' '; MAX_SSE_BODY_BYTES + 1];
    let (tx3, _rx3) = mpsc::channel(8);
    let err_stream_body = parse_vertex_stream_with_hooks(
        &oversized_body,
        &ctx,
        &alloc,
        None,
        VertexStreamHooks::default(),
        &tx3,
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err_stream_body, VertexError::MalformedResponse(ref msg) if msg.contains("exceeds maximum allowed")),
        "expected BodyTooLong error in parse_vertex_stream_with_hooks, got {err_stream_body:?}"
    );

    // 4. `parse_vertex_body_with_hooks` rejects JSON bodies larger than `MAX_SSE_BODY_BYTES`.
    let (tx4, _rx4) = mpsc::channel(8);
    let err_json_body = parse_vertex_body_with_hooks(
        &oversized_body,
        &ctx,
        &alloc,
        None,
        VertexStreamHooks::default(),
        &tx4,
    )
    .await
    .unwrap_err();
    assert!(
        matches!(err_json_body, VertexError::MalformedResponse(ref msg) if msg.contains("exceeds maximum allowed")),
        "expected BodyTooLong error in parse_vertex_body_with_hooks, got {err_json_body:?}"
    );
}
