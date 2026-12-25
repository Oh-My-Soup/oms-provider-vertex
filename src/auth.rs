//! Zero-SDK native Google Cloud authentication chain for Vertex AI (`R19`, `B5`, Wave 2A `P1-04`).
//!
//! Resolves GCP `OAuth2` bearer tokens across a 5-tier precedence chain without pulling in any
//! third-party Google Cloud SDK, and registers obtained bearer tokens strictly via
//! [`oms_security_runtime::ScopedHttpCredentialBroker`] with `RedirectPolicy::DenyAll`,
//! redacted [`std::fmt::Debug`] / [`std::fmt::Display`], and automatic zeroization on drop.
//!
//! # Precedence Order
//! 1. Explicit env token (`GOOGLE_OAUTH_ACCESS_TOKEN`, plus aliases `VERTEX_ACCESS_TOKEN`,
//!    `GOOGLE_CLOUD_ACCESS_TOKEN`, `CLOUDSDK_AUTH_ACCESS_TOKEN`).
//! 2. Service Account JSON (`GOOGLE_APPLICATION_CREDENTIALS`) -> pure-Rust RS256 JWT signed with
//!    `rsa`/`pkcs8`/`sha2` -> `OAuth2` token exchange at `https://oauth2.googleapis.com/token`
//!    (`RedirectPolicy::DenyAll`).
//! 3. ADC authorized-user credentials (`~/.config/gcloud/application_default_credentials.json`,
//!    `%APPDATA%\gcloud\application_default_credentials.json` on Windows, or `$CLOUDSDK_CONFIG/...`)
//!    -> `OAuth2` refresh-token exchange (`RedirectPolicy::DenyAll`).
//! 4. Opt-in `gcloud auth application-default print-access-token` fallback (bounded timeout).
//! 5. Opt-in GCE metadata server (`169.254.169.254` with `Metadata-Flavor: Google`, bounded timeout).

mod broker;
mod chain;
mod credentials;
mod jwt;
mod scrub;
mod transport;

pub use self::{
    broker::{
        VertexAccessToken, VertexAuthBroker, VertexAuthSource, VertexBrokerRegistration,
        VertexTokenMetadata,
    },
    chain::{
        DEFAULT_AUTH_EXPIRY_SKEW_MS, DEFAULT_CLOUD_PLATFORM_SCOPE, DEFAULT_GCE_METADATA_TIMEOUT_MS,
        DEFAULT_GCE_METADATA_TOKEN_URL, DEFAULT_GCLOUD_TIMEOUT_MS, DEFAULT_GCLOUD_TOKEN_TTL_MS,
        DEFAULT_OAUTH_TIMEOUT_MS, DEFAULT_OAUTH_TOKEN_URL, HARD_MAX_EXPIRY_SKEW_MS,
        HARD_MAX_GCE_METADATA_TIMEOUT_MS, HARD_MAX_GCLOUD_TIMEOUT_MS, HARD_MAX_OAUTH_TIMEOUT_MS,
        VertexAuthChain, VertexAuthChainOptions,
    },
    credentials::{
        AdcCredentials, AuthorizedUserCredentials, MAX_ADC_FILE_BYTES, MAX_BEARER_TOKEN_BYTES,
        ServiceAccountCredentials, default_adc_credentials_path, parse_adc_credentials_json,
    },
    jwt::{MAX_JWT_LIFETIME_SECS, MIN_RSA_KEY_BITS, SignedJwtAssertion, sign_service_account_jwt},
    transport::{
        MAX_AUTH_RESPONSE_BYTES, MAX_COMMAND_OUTPUT_BYTES, MapVertexEnv, ProcessCommandRunner,
        ProcessVertexEnv, ReqwestVertexAuthTransport, VertexAuthHttpRequest,
        VertexAuthHttpResponse, VertexAuthTransport, VertexCommandOutput, VertexCommandRunner,
        VertexEnv,
    },
};
