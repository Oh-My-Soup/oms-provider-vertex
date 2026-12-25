# oms-provider-vertex

Google Vertex AI provider for [OMS](https://github.com/Oh-My-Soup/oms-next). It streams replies from Gemini models hosted on Google Cloud.

## Use

```bash
oms-next module enable vertex --apply
```

Select it with `--provider vertex`. The default model is `gemini-2.5-pro`.

| Variable | Purpose |
| --- | --- |
| `GOOGLE_CLOUD_PROJECT` | Project ID (required) |
| `VERTEX_ACCESS_TOKEN` or `GOOGLE_OAUTH_ACCESS_TOKEN` | OAuth bearer token (required) |
| `GOOGLE_CLOUD_LOCATION` | Optional. Location, such as `us-central1`. Default: `global` |
| `GOOGLE_CLOUD_QUOTA_PROJECT` | Optional. Quota project |
| `VERTEX_ENDPOINT` or `VERTEX_ENDPOINT_OVERRIDE` | Optional. Custom endpoint URL |

OMS stops using a JWT access token when it expires. An opaque token (`ya29.`) does not name its expiry, so only the server refuses it.

Thought signatures are sent back only to the same endpoint, account and model family. After a switch to another model, older signatures are left out.

## Behavior

- **Pre-delta retries**: Transient HTTP failures (`408`, `424`, `429`, `500`, `502`, `503`, `504`, `529`), pre-delta connection losses, transient in-band stream errors (`UNAVAILABLE`, `RESOURCE_EXHAUSTED`, `INTERNAL`, `DEADLINE_EXCEEDED`, `OVERLOADED`), premature stream EOF before `finishReason`, and benign empty `STOP` completions (excluding reasoning/thought tokens) retry automatically within `VertexGeminiConfig::retry_policy` strictly before any observable output delta is emitted. Retry delays honor `Retry-After` / `retry-after-ms` headers and `google.rpc.RetryInfo` `retryDelay` fields; request timeouts (`TimedOut`) fail immediately without retrying. With retries enabled, a turn can wait across retry backoff intervals up to `retry_policy.max_total_wait()` in addition to `timeout_ms`.
- **Inline images**: When an `ImagePayloadResolver` is attached, `image/png`, `image/jpeg`, and `image/webp` blocks are validated against `blob:sha256:` digests and encoded as Vertex Gemini `inlineData` parts, at most 3,000 of them and 16 MiB of base64 per request (newest images first, so that images alone do not exceed the 20 MB of a Flex request). SHA-256 digest mismatches fail closed; unconfigured resolvers, unsupported MIME types (including `image/gif`), empty payloads, missing blobs, `BlobRef`s that are not content-addressed, and images that do not fit into the rest of the per-request limits fall back to `[image_ref: ...]` placeholder text. Gemini 3+ and newer unrecognized models attach tool-result images in `functionResponse.parts`; Gemini 1 and 2 models deliver labeled tool-result images in a separate follow-up `user` turn.
- **Request options**: `SamplingParams` map to `generationConfig` (rejecting more than 5 stop sequences fail-closed). `ServiceTier` maps `Fast`/`UltraFast` to `VertexServiceTier::Priority` (`x-vertex-ai-llm-shared-request-type: priority`, sent on `global`, `us`, and `eu` locations) and `Slow` to `VertexServiceTier::Flex` (`flex`, sent only on `VertexLocation::Global` for Flex-supported models such as `gemini-3*` when the serialized request body is at most 20 MB).

## Permissions

- Network: `https://aiplatform.googleapis.com`, `https://us-central1-aiplatform.googleapis.com`
- Secret: `google-vertex-oauth`, for both hosts above

These are the manifest defaults. `oms-next` connects to the configured endpoint, including a custom one, and sends the credential there.

## Development

Requires Rust 1.100.1. Clone `oms-contracts`, `oms-engine` and `oms-platform` next to this repo.

```bash
cargo test
```

## License

[MIT](LICENSE)
