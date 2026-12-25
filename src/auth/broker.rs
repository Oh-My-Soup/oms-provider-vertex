//! Redacted, zeroize-on-drop [`VertexAccessToken`], [`ScopedHttpCredentialBroker`] registration,
//! and dynamic [`VertexAuthBroker`] (RFC-0001 R19, B5; Wave 2A `P1-04`).

use std::{
    fmt,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use async_trait::async_trait;
use oms_contracts::{
    CredentialScope, HttpBrokerRequest, HttpBrokerResponse, ProviderAccountAffinity,
    RedirectPolicy, SecretHandleId,
};
use oms_sdk::{HttpBrokerStreamResponse, HttpCredentialBroker, SdkError};
use oms_security_runtime::{BrokerSecretEntry, ScopedHttpCredentialBroker, canonical_origin};
use url::Url;
use zeroize::{ZeroizeOnDrop, Zeroizing};

use super::chain::VertexAuthChain;
use crate::{
    config::{PROVIDER_MODULE_ID, VertexGeminiConfig},
    error::VertexError,
};

/// Source tier in [`VertexAuthChain`] that yielded an access token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VertexAuthSource {
    /// Tier 1: Explicit bearer token environment variable (e.g. `GOOGLE_OAUTH_ACCESS_TOKEN`).
    EnvToken { var_name: String },
    /// Tier 2: Service Account JSON (`GOOGLE_APPLICATION_CREDENTIALS`) signed via pure-Rust RS256 JWT.
    ServiceAccountFile { path: PathBuf },
    /// Tier 3: ADC authorized-user JSON (`application_default_credentials.json`) refresh-token exchange.
    AuthorizedUserFile { path: PathBuf },
    /// Tier 4: Opt-in `gcloud auth application-default print-access-token` CLI fallback.
    GcloudCli,
    /// Tier 5: Opt-in GCE metadata server (`169.254.169.254` with `Metadata-Flavor: Google`).
    GceMetadata,
}

impl fmt::Display for VertexAuthSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EnvToken { var_name } => write!(f, "env:{var_name}"),
            Self::ServiceAccountFile { path } => write!(f, "service_account:{}", path.display()),
            Self::AuthorizedUserFile { path } => write!(f, "authorized_user:{}", path.display()),
            Self::GcloudCli => f.write_str("gcloud_cli"),
            Self::GceMetadata => f.write_str("gce_metadata"),
        }
    }
}

/// Non-secret metadata produced after registering a resolved Vertex bearer token into
/// [`ScopedHttpCredentialBroker`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VertexTokenMetadata {
    pub secret_handle: SecretHandleId,
    pub source: VertexAuthSource,
    pub expires_at_unix_ms: Option<u64>,
    pub quota_project_id: Option<String>,
}

/// Scoped target policy controlling how a resolved Vertex bearer token is registered into
/// [`ScopedHttpCredentialBroker`] (`R19`, `B5`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VertexBrokerRegistration {
    pub secret_handle: SecretHandleId,
    pub account_affinity: ProviderAccountAffinity,
    pub allowed_origins: Vec<String>,
    pub allowed_path_prefixes: Vec<String>,
    pub redirect_policy: RedirectPolicy,
    /// Whether to propagate known token expiration (`expires_at_unix_ms`) into broker
    /// [`oms_security_runtime::CredentialBounds`] (default `true`).
    pub enforce_broker_expiry: bool,
}

impl VertexBrokerRegistration {
    /// Derive a strict [`VertexBrokerRegistration`] scoped to `config`'s validated Vertex endpoint
    /// origin, publisher models path prefix, account affinity, and `RedirectPolicy::DenyAll`.
    pub fn for_config(config: &VertexGeminiConfig) -> Result<Self, VertexError> {
        config.validate()?;
        let endpoint_url = config.endpoint_url_for_model(&config.model)?;
        let origin = canonical_origin(&endpoint_url).map_err(VertexError::Broker)?;
        let path_prefix = vertex_models_path_prefix(&endpoint_url);
        Ok(Self {
            secret_handle: config.secret_handle.clone(),
            account_affinity: config.account_affinity.clone(),
            allowed_origins: vec![origin],
            allowed_path_prefixes: vec![path_prefix],
            redirect_policy: config.redirect_policy.clone(),
            enforce_broker_expiry: true,
        })
    }

    /// Construct a custom [`VertexBrokerRegistration`] with `RedirectPolicy::DenyAll`.
    pub fn new(
        secret_handle: SecretHandleId,
        account_affinity: ProviderAccountAffinity,
        allowed_origins: Vec<String>,
        allowed_path_prefixes: Vec<String>,
    ) -> Self {
        Self {
            secret_handle,
            account_affinity,
            allowed_origins,
            allowed_path_prefixes,
            redirect_policy: RedirectPolicy::DenyAll,
            enforce_broker_expiry: true,
        }
    }

    /// Control whether token expiration timestamps are enforced inside broker credential bounds.
    pub const fn with_enforce_broker_expiry(mut self, enforce: bool) -> Self {
        self.enforce_broker_expiry = enforce;
        self
    }

    /// Set the broker redirect policy (`DenyAll` or `SameOriginOnly`; `AllowListedOrigins` fails
    /// closed on registration).
    pub fn with_redirect_policy(mut self, redirect_policy: RedirectPolicy) -> Self {
        self.redirect_policy = redirect_policy;
        self
    }
}

fn vertex_models_path_prefix(endpoint: &Url) -> String {
    let path = endpoint.path();
    path.rsplit_once("/models/")
        .map_or_else(|| path.to_owned(), |(parent, _)| format!("{parent}/models"))
}

/// Redacted, zeroize-on-drop GCP `OAuth2` bearer access token produced by [`VertexAuthChain`].
///
/// # Security Boundaries (`R19`, `CS-54`, `CS-56`)
/// - Raw bearer token bytes are private, wrapped in [`Zeroizing<String>`], and zeroized on drop.
/// - [`fmt::Debug`] and [`fmt::Display`] always emit `<REDACTED>` and never include token bytes.
/// - Can only be activated by registering strictly into a [`ScopedHttpCredentialBroker`] via
///   [`Self::register_into_broker`].
#[derive(Clone, PartialEq, Eq, ZeroizeOnDrop)]
pub struct VertexAccessToken {
    token: Zeroizing<String>,
    #[zeroize(skip)]
    expires_at_unix_ms: Option<u64>,
    #[zeroize(skip)]
    source: VertexAuthSource,
    #[zeroize(skip)]
    quota_project_id: Option<String>,
}

impl fmt::Debug for VertexAccessToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VertexAccessToken")
            .field("token", &"<REDACTED>")
            .field("expires_at_unix_ms", &self.expires_at_unix_ms)
            .field("source", &self.source)
            .field("quota_project_id", &self.quota_project_id)
            .finish()
    }
}

impl fmt::Display for VertexAccessToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "VertexAccessToken(source={}, token=<REDACTED>, expires_at_unix_ms={:?})",
            self.source, self.expires_at_unix_ms
        )
    }
}

impl VertexAccessToken {
    pub(super) const fn new(
        token: Zeroizing<String>,
        expires_at_unix_ms: Option<u64>,
        source: VertexAuthSource,
        quota_project_id: Option<String>,
    ) -> Self {
        Self {
            token,
            expires_at_unix_ms,
            source,
            quota_project_id,
        }
    }

    pub(super) fn raw_token(&self) -> &str {
        self.token.as_str()
    }

    /// Return which tier of [`VertexAuthChain`] produced this token.
    pub const fn source(&self) -> &VertexAuthSource {
        &self.source
    }

    /// Return the UTC expiration timestamp in Unix milliseconds, if known.
    pub const fn expires_at_unix_ms(&self) -> Option<u64> {
        self.expires_at_unix_ms
    }

    /// Return the optional `quota_project_id` carried by an ADC file, if any.
    pub fn quota_project_id(&self) -> Option<&str> {
        self.quota_project_id.as_deref()
    }

    /// Returns `true` when this token is still valid at `now_unix_ms` accounting for `skew_ms`.
    pub const fn is_fresh(&self, now_unix_ms: u64, skew_ms: u64) -> bool {
        match self.expires_at_unix_ms {
            None => true,
            Some(exp) => exp > now_unix_ms.saturating_add(skew_ms),
        }
    }

    /// Register this bearer token strictly into `broker` under `registration`'s origin, path,
    /// method (`POST`), provider/account scope, and redirect-policy bounds (`R19`, `B5`).
    pub fn register_into_broker(
        &self,
        broker: &ScopedHttpCredentialBroker,
        registration: &VertexBrokerRegistration,
    ) -> Result<VertexTokenMetadata, VertexError> {
        match &registration.redirect_policy {
            RedirectPolicy::DenyAll | RedirectPolicy::SameOriginOnly => {}
            RedirectPolicy::AllowListedOrigins { .. } => {
                return Err(VertexError::InvalidConfig(
                    "Google Vertex AI credential registration only permits RedirectPolicy::DenyAll or SameOriginOnly"
                        .to_owned(),
                ));
            }
        }

        let mut entry = BrokerSecretEntry::new(
            registration.secret_handle.clone(),
            self.token.as_str(),
            registration.allowed_origins.clone(),
            registration.allowed_path_prefixes.clone(),
        )?
        .with_credential_scope(CredentialScope {
            provider_instance: PROVIDER_MODULE_ID.to_owned(),
            account: registration.account_affinity.clone(),
        })
        .with_allowed_methods(["POST"])
        .with_max_redirect_policy(registration.redirect_policy.clone());

        if registration.enforce_broker_expiry {
            if let Some(exp) = self.expires_at_unix_ms {
                entry = entry.with_expires_at_unix_ms(exp);
            }
        }

        broker.register_secret(entry)?;

        Ok(VertexTokenMetadata {
            secret_handle: registration.secret_handle.clone(),
            source: self.source.clone(),
            expires_at_unix_ms: self.expires_at_unix_ms,
            quota_project_id: self.quota_project_id.clone(),
        })
    }
}

/// Dynamic [`HttpCredentialBroker`] combining [`VertexAuthChain`] with
/// [`ScopedHttpCredentialBroker`] so Vertex AI requests automatically refresh and register bearer
/// tokens strictly at the scoped broker boundary (`R19`, `B5`).
pub struct VertexAuthBroker {
    chain: Arc<VertexAuthChain>,
    http_broker: Arc<ScopedHttpCredentialBroker>,
    registration: VertexBrokerRegistration,
    registered_version: Arc<AtomicU64>,
}

impl fmt::Debug for VertexAuthBroker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VertexAuthBroker")
            .field("chain", &self.chain)
            .field("http_broker", &self.http_broker)
            .field("registration", &self.registration)
            .finish_non_exhaustive()
    }
}

impl VertexAuthBroker {
    /// Construct a [`VertexAuthBroker`] wrapping an existing [`VertexAuthChain`] and
    /// [`ScopedHttpCredentialBroker`].
    pub fn new(
        chain: Arc<VertexAuthChain>,
        http_broker: Arc<ScopedHttpCredentialBroker>,
        registration: VertexBrokerRegistration,
    ) -> Self {
        Self {
            chain,
            http_broker,
            registration,
            registered_version: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Borrow the underlying [`VertexAuthChain`].
    pub fn chain(&self) -> &Arc<VertexAuthChain> {
        &self.chain
    }

    /// Borrow the underlying [`ScopedHttpCredentialBroker`].
    pub fn scoped_broker(&self) -> &Arc<ScopedHttpCredentialBroker> {
        &self.http_broker
    }

    /// Ensure a fresh GCP bearer token is resolved and registered in the underlying
    /// [`ScopedHttpCredentialBroker`].
    pub async fn ensure_registered(&self) -> Result<VertexTokenMetadata, VertexError> {
        let (token, version) = self.chain.resolve_versioned().await?;
        let previous = self.registered_version.load(Ordering::Acquire);
        if previous == version && version != 0 {
            return Ok(VertexTokenMetadata {
                secret_handle: self.registration.secret_handle.clone(),
                source: token.source().clone(),
                expires_at_unix_ms: token.expires_at_unix_ms(),
                quota_project_id: token.quota_project_id().map(ToOwned::to_owned),
            });
        }
        let metadata = token.register_into_broker(&self.http_broker, &self.registration)?;
        self.registered_version.store(version, Ordering::Release);
        Ok(metadata)
    }

    /// Force invalidation of the cached bearer token (e.g., after an upstream `401`) so the next
    /// request resolves and registers a fresh token.
    pub async fn invalidate_token(&self) -> bool {
        self.registered_version.store(0, Ordering::Release);
        self.chain.invalidate().await
    }
}

#[async_trait]
impl HttpCredentialBroker for VertexAuthBroker {
    async fn execute_http(&self, req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        if req.secret_handle.as_ref() == Some(&self.registration.secret_handle) {
            let _meta = self.ensure_registered().await.map_err(SdkError::from)?;
        }
        self.http_broker.execute_http(req).await
    }

    async fn execute_http_stream(
        &self,
        req: HttpBrokerRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        if req.secret_handle.as_ref() == Some(&self.registration.secret_handle) {
            let _meta = self.ensure_registered().await.map_err(SdkError::from)?;
        }
        self.http_broker.execute_http_stream(req).await
    }
}
