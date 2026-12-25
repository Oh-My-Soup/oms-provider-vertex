//! Behavior-named regression tests for `oms-provider-vertex` multimodal `ImageRef` encoding,
//! model capability rules, and per-request `ModelRequestOptions` (`SamplingParams`, 5-stop cap,
//! `ServiceTier` location/model/body-size gating, `CacheRetention`).

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, VecDeque},
    fmt::Write as _,
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use oms_contracts::{
    AttemptId, AuthorizationDomain, BlobRef, BranchId, CacheRetention, CanonicalMessage,
    ContentBlock, ContentDigest, ExecutionOwner, HttpBrokerRequest, HttpBrokerResponse,
    LogicalCallId, MessageRole, ModelRequestOptions, ModelRole, ProviderAccountAffinity,
    ProviderCallId, ProviderRequestEnvelope, ProviderRequestPlan, RunId, SamplingParams,
    SecretHandleId, ServiceTier, SessionId, ToolCallSpec, ToolOutcome, ToolOutput, ToolResultBlock,
    TurnId,
};
use oms_provider_support::encode_base64;
use oms_provider_vertex::{
    EncodeOptions, EncodedVertexRequest, ImageEncodeError, InMemoryImagePayloadResolver,
    MAX_INLINE_IMAGE_BYTES, MAX_VERTEX_FLEX_REQUEST_BYTES, MAX_VERTEX_STOP_SEQUENCES, VertexError,
    VertexGeminiConfig, VertexGeminiProvider, VertexLocation, VertexServiceTier,
    VertexThinkingConfig, encode_vertex_request_with_options, model_supports_flex_tier,
    model_supports_function_response_parts,
};
use oms_sdk::{HttpCredentialBroker, Provider, SdkError};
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
    let _request_line = lines.next().unwrap_or("");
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

    CapturedHttpRequest { headers, body }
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

struct QueuedHttpBroker {
    responses: Mutex<VecDeque<Result<HttpBrokerResponse, SdkError>>>,
}

impl QueuedHttpBroker {
    fn new(responses: Vec<Result<HttpBrokerResponse, SdkError>>) -> Self {
        Self {
            responses: Mutex::new(responses.into()),
        }
    }
}

#[async_trait]
impl HttpCredentialBroker for QueuedHttpBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        self.responses
            .lock()
            .unwrap()
            .pop_front()
            .expect("queued mock response")
    }
}

fn mock_config() -> VertexGeminiConfig {
    VertexGeminiConfig::new(
        "gcp-options-proj",
        VertexLocation::Global,
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-vertex-options").unwrap(),
        SecretHandleId::new("vertex-options-oauth").unwrap(),
    )
}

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

    // Gemini 3+ and unknown newer models (such as `gemini-helium`) place tool-result images
    // directly inside `functionResponse.parts`.
    assert!(!model_supports_function_response_parts("gemini-1.5-pro"));
    assert!(!model_supports_function_response_parts("gemini-2.5-pro"));
    assert!(model_supports_function_response_parts(
        "gemini-3-flash-preview"
    ));
    assert!(model_supports_function_response_parts("gemini-4-neon"));
    assert!(model_supports_function_response_parts("gemini-helium"));

    for modern_model in ["gemini-3-pro-preview", "gemini-helium"] {
        let mut modern_plan = mk_plan(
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
        modern_plan.model = modern_model.to_owned();
        let mut modern_resolver = InMemoryImagePayloadResolver::new();
        modern_resolver.insert(sha256_blob_ref(&webp_bytes), webp_bytes.clone());
        let encoded_modern = encode_vertex_request_with_options(
            &mock_config(),
            &modern_plan,
            &EncodeOptions::new().with_image_resolver(&modern_resolver),
        )
        .unwrap();
        let contents = encoded_modern.body["contents"].as_array().unwrap();
        assert_eq!(contents.len(), 2, "model={modern_model}");
        assert_eq!(
            contents[1]["parts"][0]["functionResponse"]["response"],
            json!({ "output": "Returned 1 image." })
        );
        assert_eq!(
            contents[1]["parts"][0]["functionResponse"]["parts"][0],
            json!({
                "inlineData": {
                    "mimeType": "image/webp",
                    "data": encode_base64(&webp_bytes),
                }
            })
        );
    }
}

#[tokio::test]
async fn multimodal_image_ref_fails_closed_on_digest_and_degrades_unsupported_or_empty_blobs() {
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

    // 1. A BlobRef that is not content-addressed degrades to placeholder text.
    let unhashed_encoded = encode_vertex_request_with_options(
        &config,
        &image_plan(non_hashed_ref.clone(), "image/png"),
        &EncodeOptions::new().with_image_resolver(&resolver),
    )
    .expect("a blob ref without a digest must degrade to placeholder text");
    assert_eq!(
        unhashed_encoded.body["contents"][0]["parts"][0],
        json!({ "text": format!("[image_ref: image/png {non_hashed_ref}]") })
    );

    // 2. Tampered SHA-256 digest fails closed.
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

    // 3. Disallowed / legacy / unallowlisted MIME types degrade to placeholder text so imported
    //    sessions never brick subsequent turns.
    for degraded_mime in [
        "application/octet-stream",
        "image/heic",
        "image/svg+xml",
        "image/jpg",
        "text/html",
        "image/png\r\nX-Injected: 1",
    ] {
        let encoded = encode_vertex_request_with_options(
            &config,
            &image_plan(valid_ref.clone(), degraded_mime),
            &EncodeOptions::new().with_image_resolver(&resolver),
        )
        .unwrap_or_else(|err| panic!("expected placeholder for {degraded_mime:?}, got {err:?}"));
        assert_eq!(
            encoded.body["contents"][0]["parts"][0],
            json!({ "text": format!("[image_ref: {degraded_mime} {valid_ref}]") })
        );
    }

    // 4. Empty payload, GIF, oversized payload (> 20 MiB), missing blob, and missing resolver all
    //    degrade cleanly to `[image_ref: ...]` placeholder text.
    let empty_encoded = encode_vertex_request_with_options(
        &config,
        &image_plan(empty_ref.clone(), "image/jpeg"),
        &EncodeOptions::new().with_image_resolver(&resolver),
    )
    .expect("empty image payload must degrade to placeholder text");
    assert_eq!(
        empty_encoded.body["contents"][0]["parts"][0],
        json!({ "text": format!("[image_ref: image/jpeg {empty_ref}]") })
    );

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

#[test]
fn multimodal_image_budget_keeps_newest_images_within_16_mib_and_degrades_oldest_to_placeholder() {
    let five_mib = 5 * 1024 * 1024;
    let oldest_bytes = vec![0x11u8; five_mib];
    let middle_bytes = vec![0x22u8; five_mib];
    let newest_bytes = vec![0x33u8; five_mib];

    let oldest_ref = sha256_blob_ref(&oldest_bytes);
    let middle_ref = sha256_blob_ref(&middle_bytes);
    let newest_ref = sha256_blob_ref(&newest_bytes);

    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(oldest_ref.clone(), oldest_bytes);
    resolver.insert(middle_ref.clone(), middle_bytes);
    resolver.insert(newest_ref.clone(), newest_bytes);

    let plan = mk_plan(
        1,
        vec![
            mk_msg(
                1,
                None,
                1,
                MessageRole::User,
                vec![ContentBlock::ImageRef {
                    blob_ref: oldest_ref.clone(),
                    media_type: "image/png".to_owned(),
                }],
            ),
            mk_msg(
                2,
                Some(1),
                1,
                MessageRole::User,
                vec![ContentBlock::ImageRef {
                    blob_ref: middle_ref,
                    media_type: "image/png".to_owned(),
                }],
            ),
            mk_msg(
                3,
                Some(2),
                1,
                MessageRole::User,
                vec![ContentBlock::ImageRef {
                    blob_ref: newest_ref,
                    media_type: "image/png".to_owned(),
                }],
            ),
        ],
    );

    let encoded = encode_vertex_request_with_options(
        &mock_config(),
        &plan,
        &EncodeOptions::new().with_image_resolver(&resolver),
    )
    .expect("over-budget image history must degrade oldest images cleanly");

    let contents = encoded.body["contents"].as_array().unwrap();
    assert_eq!(contents.len(), 3);

    // The two newer images take 13.3 MiB of the 16 MiB after base64 encoding.
    assert_eq!(
        contents[0]["parts"][0],
        json!({ "text": format!("[image_ref: image/png {oldest_ref}]") })
    );
    assert_eq!(
        contents[1]["parts"][0]["inlineData"]["mimeType"],
        json!("image/png")
    );
    assert!(
        contents[1]["parts"][0]["inlineData"]["data"]
            .as_str()
            .is_some_and(|data| !data.is_empty())
    );
    assert_eq!(
        contents[2]["parts"][0]["inlineData"]["mimeType"],
        json!("image/png")
    );
    assert!(
        contents[2]["parts"][0]["inlineData"]["data"]
            .as_str()
            .is_some_and(|data| !data.is_empty())
    );
}

#[test]
fn an_image_that_does_not_fit_does_not_displace_smaller_older_images() {
    let mib = 1024 * 1024;
    let small = b"\x89PNG\r\n\x1a\nsmall".to_vec();
    let middle = vec![0x44u8; 4 * mib];
    let newest = vec![0x55u8; 9 * mib];
    let small_ref = sha256_blob_ref(&small);
    let middle_ref = sha256_blob_ref(&middle);
    let newest_ref = sha256_blob_ref(&newest);

    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(small_ref.clone(), small.clone());
    resolver.insert(middle_ref.clone(), middle);
    resolver.insert(newest_ref.clone(), newest);

    let images = [&small_ref, &middle_ref, &newest_ref]
        .map(|blob_ref| ContentBlock::ImageRef {
            blob_ref: blob_ref.clone(),
            media_type: "image/png".to_owned(),
        })
        .to_vec();
    let encoded = encode_vertex_request_with_options(
        &mock_config(),
        &mk_plan(1, vec![mk_msg(1, None, 1, MessageRole::User, images)]),
        &EncodeOptions::new().with_image_resolver(&resolver),
    )
    .unwrap();

    let parts = &encoded.body["contents"][0]["parts"];
    assert_eq!(parts[0]["inlineData"]["data"], json!(encode_base64(&small)));
    assert_eq!(
        parts[1],
        json!({ "text": format!("[image_ref: image/png {middle_ref}]") })
    );
    assert!(parts[2]["inlineData"]["data"].is_string());
}

#[test]
fn one_request_has_at_most_3000_images_and_the_newest_are_sent() {
    let bytes = b"\x89PNG\r\n\x1a\ncount".to_vec();
    let blob_ref = sha256_blob_ref(&bytes);
    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(blob_ref.clone(), bytes);

    let image = ContentBlock::ImageRef {
        blob_ref: blob_ref.clone(),
        media_type: "image/png".to_owned(),
    };
    let message = mk_msg(1, None, 1, MessageRole::User, vec![image; 3_001]);
    let encoded = encode_vertex_request_with_options(
        &mock_config(),
        &mk_plan(1, vec![message]),
        &EncodeOptions::new().with_image_resolver(&resolver),
    )
    .unwrap();

    let parts = encoded.body["contents"][0]["parts"].as_array().unwrap();
    assert_eq!(parts.len(), 3_001);
    assert_eq!(
        parts[0],
        json!({ "text": format!("[image_ref: image/png {blob_ref}]") })
    );
    assert!(
        parts[1..]
            .iter()
            .all(|part| part.get("inlineData").is_some())
    );
}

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
        "http://{addr}/v1/projects/gcp-opts/locations/global/publishers/google/models/gemini-3-flash-preview:streamGenerateContent?alt=sse"
    );
    let (handle, broker) = build_scoped_broker(&expected_url, "vertex-opts-oauth", "ya29.opts");

    let config = VertexGeminiConfig::new(
        "gcp-opts",
        VertexLocation::Global,
        "gemini-3-flash-preview",
        ProviderAccountAffinity::new("acct-opts").unwrap(),
        handle,
    )
    .with_endpoint_override(&override_base)
    .with_max_output_tokens(4096)
    .with_thinking(VertexThinkingConfig::with_budget(1024))
    .with_cached_content("projects/gcp-opts/locations/global/cachedContents/cache-42")
    .with_service_tier(VertexServiceTier::Priority);

    let provider = VertexGeminiProvider::new(config, broker).unwrap();
    let flex_model_plan = |text: &str| {
        let mut plan = user_text_plan(text);
        plan.model = "gemini-3-flash-preview".to_owned();
        plan
    };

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
            ProviderRequestEnvelope::new(flex_model_plan("turn one"), opts_full),
            tx1,
        )
        .await
        .expect("stream_turn_with_options full");

    // Request 2: ServiceTier::Slow overrides config Priority -> "flex" on Global + Gemini 3.
    let opts_slow = ModelRequestOptions::new()
        .with_service_tier(ServiceTier::Slow)
        .with_cache_retention(CacheRetention::Ephemeral)
        .with_sampling(SamplingParams::new().with_temperature(0.0).unwrap())
        .unwrap();
    let (tx2, _rx2) = mpsc::channel(16);
    provider
        .stream_turn_with_options(
            ProviderRequestEnvelope::new(flex_model_plan("turn two"), opts_slow),
            tx2,
        )
        .await
        .expect("stream_turn_with_options slow");

    // Request 3: ServiceTier::UltraFast maps to "priority".
    let opts_ultra = ModelRequestOptions::new().with_service_tier(ServiceTier::UltraFast);
    let (tx3, _rx3) = mpsc::channel(16);
    provider
        .stream_turn_with_options(
            ProviderRequestEnvelope::new(flex_model_plan("turn three"), opts_ultra),
            tx3,
        )
        .await
        .expect("stream_turn_with_options ultra_fast");

    // Request 4: Backwards-compatible Provider::stream_turn preserves config defaults.
    let (tx4, _rx4) = mpsc::channel(16);
    provider
        .stream_turn(flex_model_plan("turn four"), tx4)
        .await
        .expect("backwards-compatible stream_turn");

    server.await.expect("server join");

    let reqs = captured.lock().unwrap();
    assert_eq!(reqs.len(), 4);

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

    assert_eq!(
        reqs[2]
            .headers
            .get("x-vertex-ai-llm-shared-request-type")
            .map(String::as_str),
        Some("priority")
    );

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
fn vertex_service_tier_gates_flex_by_location_model_and_20mb_body_and_priority_by_location() {
    let broker = Arc::new(QueuedHttpBroker::new(Vec::new()));

    // Model-rule Flex eligibility checks.
    assert!(model_supports_flex_tier("gemini-3-flash-preview"));
    assert!(model_supports_flex_tier("gemini-3.8-flash"));
    assert!(!model_supports_flex_tier("gemini-2.5-pro"));
    assert!(!model_supports_flex_tier("gemini-4-neon"));
    assert!(!model_supports_flex_tier("gemini-helium"));

    let mut flex_plan = user_text_plan("check flex");
    flex_plan.model = "gemini-3-flash-preview".to_owned();

    // 1. Global + Flex-supported model + small body emits "flex".
    let global_flex_cfg = VertexGeminiConfig::new(
        "gcp-flex",
        VertexLocation::Global,
        "gemini-3-flash-preview",
        ProviderAccountAffinity::new("acct-flex").unwrap(),
        SecretHandleId::new("vertex-flex-oauth").unwrap(),
    )
    .with_service_tier(VertexServiceTier::Flex);
    let global_encoded =
        encode_vertex_request_with_options(&global_flex_cfg, &flex_plan, &EncodeOptions::new())
            .unwrap();
    let global_provider = VertexGeminiProvider::new(global_flex_cfg, broker.clone()).unwrap();
    let global_req = global_provider.build_http_request(&global_encoded).unwrap();
    assert_eq!(
        global_req
            .headers
            .get("x-vertex-ai-llm-shared-request-type")
            .map(String::as_str),
        Some("flex")
    );

    // 2. Unsupported models (`gemini-2.5-pro`, `gemini-4-neon`, `gemini-helium`) omit "flex" even on Global.
    for non_flex_model in ["gemini-2.5-pro", "gemini-4-neon", "gemini-helium"] {
        let mut plan = user_text_plan("non-flex model");
        plan.model = non_flex_model.to_owned();
        let cfg = VertexGeminiConfig::new(
            "gcp-flex",
            VertexLocation::Global,
            non_flex_model,
            ProviderAccountAffinity::new("acct-flex").unwrap(),
            SecretHandleId::new("vertex-flex-oauth").unwrap(),
        )
        .with_service_tier(VertexServiceTier::Flex);
        let encoded =
            encode_vertex_request_with_options(&cfg, &plan, &EncodeOptions::new()).unwrap();
        let provider = VertexGeminiProvider::new(cfg, broker.clone()).unwrap();
        let req = provider
            .build_http_request_with_options(
                &encoded,
                &ModelRequestOptions::new().with_service_tier(ServiceTier::Slow),
            )
            .unwrap();
        assert_eq!(
            req.headers
                .get("x-vertex-ai-llm-shared-request-type")
                .map(String::as_str),
            None,
            "model {non_flex_model} must omit flex header"
        );
    }

    // 3. Two 10 MiB images (about 28 MB of base64) keep "flex", because only one is sent. A text
    //    above the 20 MB cap omits it.
    let ten_mib = 10 * 1024 * 1024;
    let img_a = vec![0x41u8; ten_mib];
    let img_b = vec![0x42u8; ten_mib];
    let ref_a = sha256_blob_ref(&img_a);
    let ref_b = sha256_blob_ref(&img_b);
    let mut big_resolver = InMemoryImagePayloadResolver::new();
    big_resolver.insert(ref_a.clone(), img_a);
    big_resolver.insert(ref_b.clone(), img_b);

    let mut big_plan = mk_plan(
        1,
        vec![mk_msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![
                ContentBlock::ImageRef {
                    blob_ref: ref_a,
                    media_type: "image/png".to_owned(),
                },
                ContentBlock::ImageRef {
                    blob_ref: ref_b,
                    media_type: "image/png".to_owned(),
                },
            ],
        )],
    );
    big_plan.model = "gemini-3-flash-preview".to_owned();
    let big_encoded = encode_vertex_request_with_options(
        global_provider.config(),
        &big_plan,
        &EncodeOptions::new().with_image_resolver(&big_resolver),
    )
    .unwrap();
    let tier_of = |encoded: &EncodedVertexRequest| {
        let options = ModelRequestOptions::new().with_service_tier(ServiceTier::Slow);
        let request = global_provider
            .build_http_request_with_options(encoded, &options)
            .unwrap();
        request
            .headers
            .get("x-vertex-ai-llm-shared-request-type")
            .cloned()
    };
    assert_eq!(
        tier_of(&big_encoded).as_deref(),
        Some("flex"),
        "images alone must not take the request over the 20 MB of Flex"
    );

    let mut long_plan = user_text_plan(&"x".repeat(MAX_VERTEX_FLEX_REQUEST_BYTES));
    long_plan.model = "gemini-3-flash-preview".to_owned();
    let long_encoded = encode_vertex_request_with_options(
        global_provider.config(),
        &long_plan,
        &EncodeOptions::new(),
    )
    .unwrap();
    assert_eq!(
        tier_of(&long_encoded),
        None,
        "request body over 20 MB must omit flex header"
    );

    // 4. Non-global locations omit "flex"; Priority is emitted only on `global`, `us`, and `eu`.
    for (loc, expect_priority) in [
        ("global", true),
        ("us", true),
        ("eu", true),
        ("us-central1", false),
        ("europe-west4", false),
    ] {
        let cfg = VertexGeminiConfig::new(
            "gcp-loc",
            VertexLocation::parse(loc).unwrap(),
            "gemini-3-flash-preview",
            ProviderAccountAffinity::new("acct-loc").unwrap(),
            SecretHandleId::new("vertex-loc-oauth").unwrap(),
        )
        .with_service_tier(VertexServiceTier::Flex);
        let encoded =
            encode_vertex_request_with_options(&cfg, &flex_plan, &EncodeOptions::new()).unwrap();
        let provider = VertexGeminiProvider::new(cfg, broker.clone()).unwrap();

        let flex_req = provider
            .build_http_request_with_options(
                &encoded,
                &ModelRequestOptions::new().with_service_tier(ServiceTier::Slow),
            )
            .unwrap();
        assert_eq!(
            flex_req
                .headers
                .get("x-vertex-ai-llm-shared-request-type")
                .map(String::as_str),
            (loc == "global").then_some("flex"),
            "location={loc} flex expectation"
        );

        let prio_req = provider
            .build_http_request_with_options(
                &encoded,
                &ModelRequestOptions::new().with_service_tier(ServiceTier::Fast),
            )
            .unwrap();
        assert_eq!(
            prio_req
                .headers
                .get("x-vertex-ai-llm-shared-request-type")
                .map(String::as_str),
            expect_priority.then_some("priority"),
            "location={loc} priority expectation"
        );
    }

    // 5. More than 5 stop sequences are rejected fail-closed.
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
        &user_text_plan("check stops"),
        &EncodeOptions::new().with_request_options(&opts),
    )
    .expect_err("Vertex Gemini must reject > 5 stop sequences");
    assert!(matches!(err, VertexError::InvalidConfig(_)));
    assert!(matches!(SdkError::from(err), SdkError::InvalidArgument(_)));
}
