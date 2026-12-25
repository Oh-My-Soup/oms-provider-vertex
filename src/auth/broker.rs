//! Redacted, zeroize-on-drop [`VertexAccessToken`], [`ScopedHttpCredentialBroker`] registration,
//! and dynamic [`VertexAuthBroker`] (`RFC-0001` `R19`, `B5`).

use std::{fmt, path::PathBuf, sync::Arc};

use async_trait::async_trait;
use oms_contracts::{
    CapabilityEpoch, CredentialScope, HttpBrokerRequest, HttpBrokerResponse,
    ProviderAccountAffinity, RedirectPolicy, SecretHandleId,
};
use oms_sdk::{HttpBrokerStreamResponse, HttpCredentialBroker, SdkError};
use oms_security_runtime::{BrokerSecretEntry, ScopedHttpCredentialBroker, canonical_origin};
use tokio::sync::Mutex;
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

#[derive(Debug)]
struct RegisteredBrokerState {
    installed_version: u64,
    installed_metadata: Option<VertexTokenMetadata>,
    /// Cumulative `+1` `capability_epoch` bumps strictly caused by [`VertexAuthBroker`]
    /// refreshing its own token handle with a narrower `expires_at_unix_ms`.
    self_inflicted_epoch_bumps: u64,
    /// `true` while zero external `capability_epoch` bumps have been observed on the underlying
    /// broker fence since [`CapabilityEpoch::initial()`], allowing default `StaticEpochProvider`
    /// callers to stay valid across self-inflicted expiry-narrowing refreshes while still failing
    /// closed immediately on any external revocation or narrowing.
    static_initial_unrevoked: bool,
}

impl Default for RegisteredBrokerState {
    fn default() -> Self {
        Self {
            installed_version: 0,
            installed_metadata: None,
            self_inflicted_epoch_bumps: 0,
            static_initial_unrevoked: true,
        }
    }
}

/// Dynamic [`HttpCredentialBroker`] combining [`VertexAuthChain`] with
/// [`ScopedHttpCredentialBroker`] so Vertex AI requests automatically refresh and register bearer
/// tokens strictly at the scoped broker boundary (`R19`, `B5`).
pub struct VertexAuthBroker {
    chain: Arc<VertexAuthChain>,
    http_broker: Arc<ScopedHttpCredentialBroker>,
    registration: VertexBrokerRegistration,
    register_state: Mutex<RegisteredBrokerState>,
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
            register_state: Mutex::new(RegisteredBrokerState::default()),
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
    ///
    /// Registration is serialized and strictly monotonic by token version so an older concurrent
    /// task can never overwrite a fresher token or trigger a spurious `capability_epoch` bump.
    pub async fn ensure_registered(&self) -> Result<VertexTokenMetadata, VertexError> {
        let (token, version) = self.chain.resolve_versioned().await?;
        self.install_versioned_token(&token, version).await
    }

    async fn install_versioned_token(
        &self,
        token: &VertexAccessToken,
        version: u64,
    ) -> Result<VertexTokenMetadata, VertexError> {
        let mut state = self.register_state.lock().await;
        let (metadata, _caused_self_bump) =
            self.install_versioned_token_locked(&mut state, token, version)?;
        Ok(metadata)
    }

    fn install_versioned_token_locked(
        &self,
        state: &mut RegisteredBrokerState,
        token: &VertexAccessToken,
        version: u64,
    ) -> Result<(VertexTokenMetadata, bool), VertexError> {
        if version <= state.installed_version {
            if let Some(ref metadata) = state.installed_metadata {
                return Ok((metadata.clone(), false));
            }
        }
        let epoch_before = self
            .http_broker
            .epochs()
            .current()
            .capability_epoch
            .as_u64();
        let expected_unrevoked = CapabilityEpoch::initial()
            .as_u64()
            .saturating_add(state.self_inflicted_epoch_bumps);
        if epoch_before != expected_unrevoked {
            state.static_initial_unrevoked = false;
        }

        let will_narrow_own_expiry = self.registration.enforce_broker_expiry
            && state.installed_metadata.is_some()
            && token.expires_at_unix_ms().is_some_and(|new_exp| {
                state
                    .installed_metadata
                    .as_ref()
                    .and_then(|old| old.expires_at_unix_ms)
                    .is_none_or(|old_exp| new_exp < old_exp)
            });

        let metadata = token.register_into_broker(&self.http_broker, &self.registration)?;
        let epoch_after = self
            .http_broker
            .epochs()
            .current()
            .capability_epoch
            .as_u64();
        let caused_self_bump = if will_narrow_own_expiry && epoch_after > epoch_before {
            state.self_inflicted_epoch_bumps = state.self_inflicted_epoch_bumps.saturating_add(1);
            if epoch_after != epoch_before.saturating_add(1) {
                // A concurrent external caller also bumped `capability_epoch`.
                state.static_initial_unrevoked = false;
            }
            true
        } else {
            if epoch_after != epoch_before {
                state.static_initial_unrevoked = false;
            }
            false
        };

        state.installed_version = version;
        state.installed_metadata = Some(metadata.clone());
        Ok((metadata, caused_self_bump))
    }

    /// Ensure the scoped token is registered and advance `req.capability_epoch` ONLY when this
    /// broker's own expiry-narrowing token refresh caused the `capability_epoch` increment.
    /// Any external revocation or narrowing bump still fails closed with `SdkError::StaleEpoch`.
    async fn prepare_broker_request(&self, req: &mut HttpBrokerRequest) -> Result<(), SdkError> {
        if req.secret_handle.as_ref() != Some(&self.registration.secret_handle) {
            return Ok(());
        }
        let (token, version) = self
            .chain
            .resolve_versioned()
            .await
            .map_err(SdkError::from)?;
        let mut state = self.register_state.lock().await;

        let epoch_before = self.http_broker.epochs().current().capability_epoch;
        let expected_unrevoked = CapabilityEpoch::initial()
            .as_u64()
            .saturating_add(state.self_inflicted_epoch_bumps);
        if epoch_before.as_u64() != expected_unrevoked {
            state.static_initial_unrevoked = false;
        }
        let req_matched_live_before = req.capability_epoch == epoch_before;

        let (_meta, caused_self_bump) = self
            .install_versioned_token_locked(&mut state, &token, version)
            .map_err(SdkError::from)?;

        if req_matched_live_before && caused_self_bump {
            req.capability_epoch = req
                .capability_epoch
                .checked_next()
                .map_err(SdkError::from)?;
        } else if state.static_initial_unrevoked
            && state.self_inflicted_epoch_bumps > 0
            && req.capability_epoch == CapabilityEpoch::initial()
        {
            let adjusted = CapabilityEpoch::initial()
                .as_u64()
                .saturating_add(state.self_inflicted_epoch_bumps);
            req.capability_epoch = CapabilityEpoch::new(adjusted);
        }
        Ok(())
    }

    /// Force invalidation of the cached bearer token (e.g., after an upstream `401`) so the next
    /// request resolves and registers a fresh token.
    ///
    /// Preserves the monotonic installed-version watermark so an older in-flight task holding a
    /// pre-invalidation token cannot clobber a newer token installed after invalidation.
    pub async fn invalidate_token(&self) -> bool {
        self.chain.invalidate().await
    }
}

#[async_trait]
impl HttpCredentialBroker for VertexAuthBroker {
    async fn execute_http(
        &self,
        mut req: HttpBrokerRequest,
    ) -> Result<HttpBrokerResponse, SdkError> {
        self.prepare_broker_request(&mut req).await?;
        self.http_broker.execute_http(req).await
    }

    async fn execute_http_stream(
        &self,
        mut req: HttpBrokerRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        self.prepare_broker_request(&mut req).await?;
        self.http_broker.execute_http_stream(req).await
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use oms_contracts::{CapabilityEpoch, LeaseEpoch, PolicyEpoch};
    use oms_sdk::FixedClock;
    use oms_security_runtime::LiveEpochFence;
    use tokio::{
        io::{AsyncReadExt as _, AsyncWriteExt as _},
        net::TcpListener,
    };

    use super::*;
    use crate::auth::{
        MapVertexEnv, ProcessCommandRunner, ReqwestVertexAuthTransport, VertexAuthChainOptions,
    };

    #[tokio::test]
    async fn stale_token_version_does_not_clobber_newer_broker_entry_or_bump_capability_epoch() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind mock");
        let addr = listener.local_addr().expect("mock addr");
        let captured_auth = Arc::new(Mutex::new(Vec::<String>::new()));
        let captured_srv = captured_auth.clone();

        let server = tokio::spawn(async move {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().await.expect("accept");
                let mut buf = [0u8; 4096];
                let read = stream.read(&mut buf).await.expect("read");
                let req_text = String::from_utf8_lossy(&buf[..read]);
                for line in req_text.lines() {
                    if let Some((key, value)) = line.split_once(':') {
                        if key.eq_ignore_ascii_case("authorization") {
                            captured_srv.lock().await.push(value.trim().to_owned());
                        }
                    }
                }
                let resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
                stream.write_all(resp.as_bytes()).await.expect("write");
            }
        });

        let config = VertexGeminiConfig::new(
            "gcp-monotonic-proj",
            crate::config::VertexLocation::Global,
            "gemini-2.5-pro",
            ProviderAccountAffinity::new("acct-monotonic").expect("acct"),
            SecretHandleId::new("vertex-monotonic-handle").expect("handle"),
        )
        .with_endpoint_override(format!("http://{addr}/v1"));
        let registration = VertexBrokerRegistration::for_config(&config).expect("registration");

        let epochs = LiveEpochFence::initial();
        let scoped_broker = Arc::new(ScopedHttpCredentialBroker::new(epochs.clone()).expect("br"));
        let chain = Arc::new(VertexAuthChain::new(
            Arc::new(MapVertexEnv::new()),
            Arc::new(ReqwestVertexAuthTransport::new().expect("transport")),
            Arc::new(ProcessCommandRunner),
            Arc::new(FixedClock::new(1_700_000_000_000)),
            VertexAuthChainOptions::new(),
        ));
        let auth_broker = VertexAuthBroker::new(chain, scoped_broker.clone(), registration);

        let now_ms = oms_sdk::Clock::now_unix_ms(&oms_sdk::SystemClock);
        let stale_v1 = VertexAccessToken::new(
            Zeroizing::new("ya29.STALE_TOKEN_VERSION_ONE".to_owned()),
            Some(now_ms.saturating_add(60_000)),
            VertexAuthSource::GceMetadata,
            None,
        );
        let fresh_v2 = VertexAccessToken::new(
            Zeroizing::new("ya29.FRESH_TOKEN_VERSION_TWO".to_owned()),
            Some(now_ms.saturating_add(3_600_000)),
            VertexAuthSource::GceMetadata,
            None,
        );
        let newer_v3 = VertexAccessToken::new(
            Zeroizing::new("ya29.NEWER_TOKEN_VERSION_THREE".to_owned()),
            Some(now_ms.saturating_add(7_200_000)),
            VertexAuthSource::GceMetadata,
            None,
        );

        // Newer version 2 installs first.
        let meta_v2 = auth_broker
            .install_versioned_token(&fresh_v2, 2)
            .await
            .expect("install v2");
        assert_eq!(meta_v2.expires_at_unix_ms, fresh_v2.expires_at_unix_ms());
        assert_eq!(
            epochs.current().capability_epoch,
            CapabilityEpoch::initial()
        );

        // Stale out-of-order version 1 (with narrower expiry) is skipped and never narrows expiry
        // or bumps capability_epoch.
        let meta_after_stale = auth_broker
            .install_versioned_token(&stale_v1, 1)
            .await
            .expect("skip stale v1");
        assert_eq!(meta_after_stale, meta_v2);
        assert_eq!(
            epochs.current().capability_epoch,
            CapabilityEpoch::initial()
        );

        // Invalidation must preserve the monotonic watermark so stale v1/v2 still cannot install.
        let _ = auth_broker.invalidate_token().await;
        let meta_after_inval_stale = auth_broker
            .install_versioned_token(&stale_v1, 1)
            .await
            .expect("skip stale v1 post invalidation");
        assert_eq!(meta_after_inval_stale, meta_v2);
        assert_eq!(
            epochs.current().capability_epoch,
            CapabilityEpoch::initial()
        );

        let endpoint_url = config
            .endpoint_url_for_model("gemini-2.5-pro")
            .expect("endpoint")
            .to_string();
        let make_req = || HttpBrokerRequest {
            method: "POST".to_owned(),
            url: endpoint_url.clone(),
            headers: BTreeMap::new(),
            body: Vec::new(),
            secret_handle: Some(config.secret_handle.clone()),
            credential_header: Some("authorization".to_owned()),
            credential_prefix: Some("Bearer ".to_owned()),
            credential_scope: Some(CredentialScope {
                provider_instance: PROVIDER_MODULE_ID.to_owned(),
                account: config.account_affinity.clone(),
            }),
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: 5_000,
            lease_epoch: LeaseEpoch::initial(),
            policy_epoch: PolicyEpoch::initial(),
            capability_epoch: CapabilityEpoch::initial(),
        };

        // First request must still carry v2 (not stale v1) and succeed at initial capability_epoch.
        scoped_broker
            .execute_http(make_req())
            .await
            .expect("request with v2 succeeds without StaleEpoch");

        // Strictly newer version 3 installs cleanly and serves subsequent requests.
        let meta_v3 = auth_broker
            .install_versioned_token(&newer_v3, 3)
            .await
            .expect("install v3");
        assert_eq!(meta_v3.expires_at_unix_ms, newer_v3.expires_at_unix_ms());
        assert_eq!(
            epochs.current().capability_epoch,
            CapabilityEpoch::initial()
        );

        scoped_broker
            .execute_http(make_req())
            .await
            .expect("request with v3 succeeds without StaleEpoch");

        server.await.expect("server join");
        let observed = captured_auth.lock().await;
        assert_eq!(
            observed.as_slice(),
            &[
                "Bearer ya29.FRESH_TOKEN_VERSION_TWO".to_owned(),
                "Bearer ya29.NEWER_TOKEN_VERSION_THREE".to_owned(),
            ]
        );
    }
}
