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
