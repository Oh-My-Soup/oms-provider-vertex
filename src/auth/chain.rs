//! Zero-SDK 5-tier GCP authentication chain (`VertexAuthChain`) and [`VertexAuthChainOptions`]
//! (`RFC-0001` `R19`, `B5`).

use std::{
    collections::BTreeMap,
    fmt,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use oms_provider_support::scrub_error_label;
use oms_sdk::{Clock, SystemClock};
use oms_security_runtime::{
    MAX_PROTECTED_SECRET_BYTES, MIN_REDACTED_KEY_BYTES, ProtectedSecret,
    ScopedHttpCredentialBroker, StreamingLiteralRedactor,
};
use serde::Deserialize;
use tokio::sync::Mutex;
use url::{Url, form_urlencoded};
use zeroize::{ZeroizeOnDrop, Zeroizing};

use super::{
    broker::{VertexAccessToken, VertexAuthSource, VertexBrokerRegistration, VertexTokenMetadata},
    credentials::{
        AdcCredentials, AuthorizedUserCredentials, ServiceAccountCredentials,
        default_adc_credentials_path, parse_adc_credentials_json, read_bounded_adc_file,
        validate_bearer_token,
    },
    jwt::{MAX_JWT_LIFETIME_SECS, sign_service_account_jwt},
    scrub::{form_urlencoded_value, scrub_http_error_body},
    transport::{
        ProcessCommandRunner, ProcessVertexEnv, ReqwestVertexAuthTransport, VertexAuthHttpRequest,
        VertexAuthTransport, VertexCommandRunner, VertexEnv, is_local_or_gce_metadata_host,
        is_loopback_host,
    },
};
use crate::error::VertexError;

/// Default Google `OAuth2` token exchange endpoint (`RedirectPolicy::DenyAll`).
pub const DEFAULT_OAUTH_TOKEN_URL: &str = "https://oauth2.googleapis.com/token";

/// Default GCE metadata server token endpoint (`Metadata-Flavor: Google`, strictly opt-in).
pub const DEFAULT_GCE_METADATA_TOKEN_URL: &str =
    "http://169.254.169.254/computeMetadata/v1/instance/service-accounts/default/token";

/// Default Google Cloud `OAuth2` scope for Vertex AI requests.
pub const DEFAULT_CLOUD_PLATFORM_SCOPE: &str = "https://www.googleapis.com/auth/cloud-platform";

/// `OAuth2` JWT bearer grant type URI (RFC 7523).
const JWT_BEARER_GRANT_TYPE: &str = "urn:ietf:params:oauth:grant-type:jwt-bearer";

/// Default proactive refresh skew window before token expiration (60 seconds).
pub const DEFAULT_AUTH_EXPIRY_SKEW_MS: u64 = 60_000;

/// Hard upper bound on proactive expiry skew (10 minutes, `CS-37`).
pub const HARD_MAX_EXPIRY_SKEW_MS: u64 = 600_000;

/// Default bounded timeout for `OAuth2` token exchange HTTP calls (15 seconds).
pub const DEFAULT_OAUTH_TIMEOUT_MS: u64 = 15_000;

/// Hard upper bound on `OAuth2` token exchange timeouts (60 seconds, `CS-37`).
pub const HARD_MAX_OAUTH_TIMEOUT_MS: u64 = 60_000;

/// Default bounded timeout for opt-in `gcloud auth application-default print-access-token` (10s).
pub const DEFAULT_GCLOUD_TIMEOUT_MS: u64 = 10_000;

/// Hard upper bound on `gcloud` subprocess timeout (30 seconds, `CS-37`).
pub const HARD_MAX_GCLOUD_TIMEOUT_MS: u64 = 30_000;

/// Default bounded timeout for opt-in GCE metadata requests (2 seconds).
pub const DEFAULT_GCE_METADATA_TIMEOUT_MS: u64 = 2_000;

/// Hard upper bound on GCE metadata timeouts (10 seconds, `CS-37`).
pub const HARD_MAX_GCE_METADATA_TIMEOUT_MS: u64 = 10_000;

/// Default conservative cache TTL for tokens returned by `gcloud` CLI (5 minutes).
pub const DEFAULT_GCLOUD_TOKEN_TTL_MS: u64 = 5 * 60_000;

/// Environment variables checked in priority order for explicit bearer tokens (tier 1).
const EXPLICIT_TOKEN_ENV_VARS: &[&str] = &[
    "GOOGLE_OAUTH_ACCESS_TOKEN",
    "VERTEX_ACCESS_TOKEN",
    "GOOGLE_CLOUD_ACCESS_TOKEN",
    "CLOUDSDK_AUTH_ACCESS_TOKEN",
];

/// Trusted Google `OAuth2` `(host, exact_path)` token endpoints permitted when a credential JSON
/// specifies `token_uri` (`R19`, fail-closed against arbitrary Google API / GCS exfiltration).
const ALLOWED_GOOGLE_OAUTH_ENDPOINTS: &[(&str, &str)] = &[
    ("oauth2.googleapis.com", "/token"),
    ("www.googleapis.com", "/oauth2/v4/token"),
    ("www.googleapis.com", "/oauth2/v3/token"),
    ("accounts.google.com", "/o/oauth2/token"),
    ("sts.googleapis.com", "/v1/token"),
];

/// Bounded options governing [`VertexAuthChain`] tiers, timeouts, and optional test overrides.
///
/// Both subprocess `gcloud` fallback (tier 4) and GCE metadata server queries (tier 5) are
/// strictly **disabled by default** and must be opted into explicitly (`CS-34`, `CS-37`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VertexAuthChainOptions {
    /// Opt-in flag permitting tier-4 `gcloud auth application-default print-access-token` execution.
    /// Defaults to `false`.
    pub allow_gcloud_cli: bool,
    /// Opt-in flag permitting tier-5 GCE metadata server (`169.254.169.254`) queries.
    /// Defaults to `false`.
    pub allow_gce_metadata: bool,
    /// Proactive refresh window before expiration (default: 60s, capped at 10m).
    pub expiry_skew_ms: u64,
    /// Bounded timeout for `OAuth2` HTTP token exchanges (default: 15s, capped at 60s).
    pub oauth_timeout_ms: u64,
    /// Bounded timeout for opt-in `gcloud` CLI fallback (default: 10s, capped at 30s).
    pub gcloud_timeout_ms: u64,
    /// Bounded timeout for opt-in GCE metadata queries (default: 2s, capped at 10s).
    pub gce_metadata_timeout_ms: u64,
    /// Conservative TTL applied to tokens obtained from `gcloud` CLI (default: 5m).
    pub gcloud_token_ttl_ms: u64,
    /// `OAuth2` scope requested in Service Account RS256 JWT assertions.
    pub oauth_scope: String,
    /// Program name or path invoked for tier-4 `gcloud` fallback (direct exec, no shell).
    pub gcloud_program: String,
    /// Optional explicit credentials JSON path overriding `GOOGLE_APPLICATION_CREDENTIALS`.
    pub credentials_file_override: Option<PathBuf>,
    /// Optional explicit ADC JSON path overriding `~/.config/gcloud/application_default_credentials.json`.
    pub adc_file_override: Option<PathBuf>,
    /// Optional `OAuth2` token endpoint override (HTTPS or loopback HTTP for mock tests).
    pub oauth_token_url_override: Option<String>,
    /// Optional GCE metadata token endpoint override (for mock tests).
    pub metadata_token_url_override: Option<String>,
}

impl Default for VertexAuthChainOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl VertexAuthChainOptions {
    /// Construct secure defaults (`allow_gcloud_cli: false`, `allow_gce_metadata: false`).
    pub fn new() -> Self {
        Self {
            allow_gcloud_cli: false,
            allow_gce_metadata: false,
            expiry_skew_ms: DEFAULT_AUTH_EXPIRY_SKEW_MS,
            oauth_timeout_ms: DEFAULT_OAUTH_TIMEOUT_MS,
            gcloud_timeout_ms: DEFAULT_GCLOUD_TIMEOUT_MS,
            gce_metadata_timeout_ms: DEFAULT_GCE_METADATA_TIMEOUT_MS,
            gcloud_token_ttl_ms: DEFAULT_GCLOUD_TOKEN_TTL_MS,
            oauth_scope: DEFAULT_CLOUD_PLATFORM_SCOPE.to_owned(),
            gcloud_program: "gcloud".to_owned(),
            credentials_file_override: None,
            adc_file_override: None,
            oauth_token_url_override: None,
            metadata_token_url_override: None,
        }
    }

    pub const fn with_allow_gcloud_cli(mut self, allow: bool) -> Self {
        self.allow_gcloud_cli = allow;
        self
    }

    pub const fn with_allow_gce_metadata(mut self, allow: bool) -> Self {
        self.allow_gce_metadata = allow;
        self
    }

    pub const fn with_expiry_skew_ms(mut self, ms: u64) -> Self {
        self.expiry_skew_ms = clamp_u64(ms, 0, HARD_MAX_EXPIRY_SKEW_MS);
        self
    }

    pub const fn with_oauth_timeout_ms(mut self, ms: u64) -> Self {
        self.oauth_timeout_ms = clamp_u64(ms, 100, HARD_MAX_OAUTH_TIMEOUT_MS);
        self
    }

    pub const fn with_gcloud_timeout_ms(mut self, ms: u64) -> Self {
        self.gcloud_timeout_ms = clamp_u64(ms, 100, HARD_MAX_GCLOUD_TIMEOUT_MS);
        self
    }

    pub const fn with_gce_metadata_timeout_ms(mut self, ms: u64) -> Self {
        self.gce_metadata_timeout_ms = clamp_u64(ms, 100, HARD_MAX_GCE_METADATA_TIMEOUT_MS);
        self
    }

    pub const fn with_gcloud_token_ttl_ms(mut self, ms: u64) -> Self {
        self.gcloud_token_ttl_ms = clamp_u64(ms, 1_000, MAX_JWT_LIFETIME_SECS * 1_000);
        self
    }

    pub fn with_oauth_scope(mut self, scope: impl Into<String>) -> Self {
        self.oauth_scope = scope.into();
        self
    }

    pub fn with_gcloud_program(mut self, program: impl Into<String>) -> Self {
        self.gcloud_program = program.into();
        self
    }

    pub fn with_credentials_file_override(mut self, path: impl Into<PathBuf>) -> Self {
        self.credentials_file_override = Some(path.into());
        self
    }

    pub fn with_adc_file_override(mut self, path: impl Into<PathBuf>) -> Self {
        self.adc_file_override = Some(path.into());
        self
    }

    pub fn with_oauth_token_url_override(mut self, url: impl Into<String>) -> Self {
        self.oauth_token_url_override = Some(url.into());
        self
    }

    pub fn with_metadata_token_url_override(mut self, url: impl Into<String>) -> Self {
        self.metadata_token_url_override = Some(url.into());
        self
    }
}

#[derive(Clone, ZeroizeOnDrop)]
struct CachedTokenEntry {
    token: VertexAccessToken,
    #[zeroize(skip)]
    version: u64,
}

/// Zero-SDK 5-tier native Google Cloud authentication chain for Vertex AI.
///
/// # Precedence Order
/// 1. Explicit env token (`GOOGLE_OAUTH_ACCESS_TOKEN`, plus aliases `VERTEX_ACCESS_TOKEN`,
///    `GOOGLE_CLOUD_ACCESS_TOKEN`, `CLOUDSDK_AUTH_ACCESS_TOKEN`) — bypasses cache.
/// 2. Service Account JSON (`GOOGLE_APPLICATION_CREDENTIALS`) -> pure-Rust RS256 JWT assertion
///    signed with `rsa` + `pkcs8` + `sha2` -> `OAuth2` token exchange at
///    `https://oauth2.googleapis.com/token` with `RedirectPolicy::DenyAll`.
/// 3. ADC authorized-user credentials (`~/.config/gcloud/application_default_credentials.json`,
///    or `%APPDATA%\gcloud\application_default_credentials.json` on Windows, or
///    `$CLOUDSDK_CONFIG/...`) -> `OAuth2` refresh-token exchange with `RedirectPolicy::DenyAll`.
/// 4. Opt-in `gcloud auth application-default print-access-token` fallback (bounded timeout).
/// 5. Opt-in GCE metadata server (`169.254.169.254` with `Metadata-Flavor: Google`, bounded timeout).
///
/// Clones share the single-flight lock, cache, and invalidation generation.
#[derive(Clone)]
pub struct VertexAuthChain {
    env: Arc<dyn VertexEnv>,
    transport: Arc<dyn VertexAuthTransport>,
    command_runner: Arc<dyn VertexCommandRunner>,
    clock: Arc<dyn Clock>,
    options: VertexAuthChainOptions,
    secret_redactor: Option<StreamingLiteralRedactor>,
    cache: Arc<Mutex<Option<CachedTokenEntry>>>,
    flight_lock: Arc<Mutex<()>>,
    generation: Arc<AtomicU64>,
    token_version: Arc<AtomicU64>,
}

#[expect(
    clippy::missing_fields_in_debug,
    reason = "Debug omits cached tokens, transport handles, and runtime locks so no secret or runtime state leaks"
)]
impl fmt::Debug for VertexAuthChain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VertexAuthChain")
            .field("options", &self.options)
            .field("has_secret_redactor", &self.secret_redactor.is_some())
            .finish()
    }
}

impl VertexAuthChain {
    /// Construct a production [`VertexAuthChain`] backed by the live process environment,
    /// `ReqwestVertexAuthTransport` (`RedirectPolicy::DenyAll`), `ProcessCommandRunner`, and
    /// `SystemClock`.
    pub fn new_default(options: VertexAuthChainOptions) -> Result<Self, VertexError> {
        let transport = ReqwestVertexAuthTransport::new()?;
        Ok(Self::new(
            Arc::new(ProcessVertexEnv),
            Arc::new(transport),
            Arc::new(ProcessCommandRunner),
            Arc::new(SystemClock),
            options,
        ))
    }

    /// Construct a [`VertexAuthChain`] with injectable environment, HTTP transport, command
    /// runner, and clock.
    pub fn new(
        env: Arc<dyn VertexEnv>,
        transport: Arc<dyn VertexAuthTransport>,
        command_runner: Arc<dyn VertexCommandRunner>,
        clock: Arc<dyn Clock>,
        options: VertexAuthChainOptions,
    ) -> Self {
        Self {
            env,
            transport,
            command_runner,
            clock,
            options,
            secret_redactor: None,
            cache: Arc::new(Mutex::new(None)),
            flight_lock: Arc::new(Mutex::new(())),
            generation: Arc::new(AtomicU64::new(0)),
            token_version: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Attach a shared session [`StreamingLiteralRedactor`] so every resolved bearer token and
    /// intermediate OAuth secret is protected before first use (`R19`).
    pub fn with_secret_redactor(mut self, redactor: StreamingLiteralRedactor) -> Self {
        self.secret_redactor = Some(redactor);
        self
    }

    /// Borrow the active [`VertexAuthChainOptions`].
    pub const fn options(&self) -> &VertexAuthChainOptions {
        &self.options
    }

    /// Resolve a redacted, zeroize-on-drop [`VertexAccessToken`] following the 5-tier GCP
    /// precedence chain with single-flight coalescing and proactive expiry-skew refresh.
    pub async fn resolve(&self) -> Result<VertexAccessToken, VertexError> {
        let (token, _version) = self.resolve_versioned().await?;
        Ok(token)
    }

    /// Resolve a GCP bearer token and register it strictly into `broker` under `registration`,
    /// returning only non-secret [`VertexTokenMetadata`] (`R19`).
    pub async fn resolve_into_broker(
        &self,
        broker: &ScopedHttpCredentialBroker,
        registration: &VertexBrokerRegistration,
    ) -> Result<VertexTokenMetadata, VertexError> {
        let token = self.resolve().await?;
        token.register_into_broker(broker, registration)
    }

    /// Invalidate any cached bearer token and bump the invalidation generation so an in-flight
    /// resolution cannot repopulate stale credentials. Returns `true` if a cached entry existed.
    pub async fn invalidate(&self) -> bool {
        let mut guard = self.cache.lock().await;
        self.generation.fetch_add(1, Ordering::AcqRel);
        guard.take().is_some()
    }

    pub(super) async fn resolve_versioned(&self) -> Result<(VertexAccessToken, u64), VertexError> {
        // Tier 1: Explicit env token always takes immediate precedence and bypasses the cache.
        if let Some(env_token) = self.resolve_env_token()? {
            self.protect_secret("vertex_oauth_access_token", env_token.raw_token())?;
            let version = self
                .token_version
                .fetch_add(1, Ordering::AcqRel)
                .saturating_add(1);
            return Ok((env_token, version));
        }

        let skew = self.options.expiry_skew_ms;
        let now_ms = self.clock.now_unix_ms();
        {
            let guard = self.cache.lock().await;
            if let Some(hit) = guard.as_ref() {
                if hit.token.is_fresh(now_ms, skew) {
                    return Ok((hit.token.clone(), hit.version));
                }
            }
        }

        let _flight = self.flight_lock.lock().await;

        let now_ms = self.clock.now_unix_ms();
        {
            let guard = self.cache.lock().await;
            if let Some(hit) = guard.as_ref() {
                if hit.token.is_fresh(now_ms, skew) {
                    return Ok((hit.token.clone(), hit.version));
                }
            }
        }

        let start_generation = self.generation.load(Ordering::Acquire);
        let resolved = self.resolve_fresh_non_env().await?;
        self.protect_secret("vertex_oauth_access_token", resolved.raw_token())?;
        let version = self
            .token_version
            .fetch_add(1, Ordering::AcqRel)
            .saturating_add(1);

        let now_after = self.clock.now_unix_ms();
        if resolved.is_fresh(now_after, skew)
            && self.generation.load(Ordering::Acquire) == start_generation
        {
            let mut guard = self.cache.lock().await;
            if self.generation.load(Ordering::Acquire) == start_generation {
                *guard = Some(CachedTokenEntry {
                    token: resolved.clone(),
                    version,
                });
            }
        }

        Ok((resolved, version))
    }

    fn resolve_env_token(&self) -> Result<Option<VertexAccessToken>, VertexError> {
        for &var_name in EXPLICIT_TOKEN_ENV_VARS {
            if let Some(raw) = self.env.get(var_name) {
                let raw = Zeroizing::new(raw);
                let token = validate_bearer_token(raw.as_str(), var_name)?;
                return Ok(Some(VertexAccessToken::new(
                    token,
                    None,
                    VertexAuthSource::EnvToken {
                        var_name: var_name.to_owned(),
                    },
                    None,
                )));
            }
        }
        Ok(None)
    }

    async fn resolve_fresh_non_env(&self) -> Result<VertexAccessToken, VertexError> {
        // Tier 2: Explicit credentials file (`GOOGLE_APPLICATION_CREDENTIALS` or override).
        let explicit_gac = self.options.credentials_file_override.clone().or_else(|| {
            self.env
                .get("GOOGLE_APPLICATION_CREDENTIALS")
                .map(PathBuf::from)
        });
        if let Some(gac_path) = explicit_gac {
            let Some(raw_bytes) = read_bounded_adc_file(&gac_path)? else {
                return Err(VertexError::Auth(format!(
                    "GOOGLE_APPLICATION_CREDENTIALS points to a missing file: `{}`",
                    gac_path.display()
                )));
            };
            return self.exchange_adc_bytes(&gac_path, &raw_bytes).await;
        }

        // Tier 3: User ADC credentials (`~/.config/gcloud/application_default_credentials.json`).
        let user_adc_path = self
            .options
            .adc_file_override
            .clone()
            .or_else(|| default_adc_credentials_path(self.env.as_ref()));
        if let Some(adc_path) = user_adc_path {
            if let Some(raw_bytes) = read_bounded_adc_file(&adc_path)? {
                return self.exchange_adc_bytes(&adc_path, &raw_bytes).await;
            }
        }

        // Tier 4: Opt-in `gcloud auth application-default print-access-token` fallback.
        let mut cli_error: Option<VertexError> = None;
        if self.options.allow_gcloud_cli {
            match self.resolve_gcloud_cli_token().await {
                Ok(token) => return Ok(token),
                Err(err) => {
                    if !self.options.allow_gce_metadata {
                        return Err(err);
                    }
                    cli_error = Some(err);
                }
            }
        }

        // Tier 5: Opt-in GCE metadata server (`169.254.169.254` with `Metadata-Flavor: Google`).
        if self.options.allow_gce_metadata {
            return match self.resolve_gce_metadata_token().await {
                Ok(token) => Ok(token),
                Err(meta_err) => match cli_error {
                    Some(cli_err) => Err(VertexError::Auth(format!(
                        "gcloud CLI fallback failed ({}); GCE metadata fallback also failed ({})",
                        auth_error_detail(cli_err),
                        auth_error_detail(meta_err),
                    ))),
                    None => Err(meta_err),
                },
            };
        }

        Err(VertexError::Auth(
            "unable to resolve Google Cloud Vertex AI credentials: set GOOGLE_OAUTH_ACCESS_TOKEN, \
             configure GOOGLE_APPLICATION_CREDENTIALS, log in with `gcloud auth application-default login`, \
             or explicitly opt in to gcloud CLI / GCE metadata fallback"
                .to_owned(),
        ))
    }

    async fn exchange_adc_bytes(
        &self,
        path: &Path,
        raw_bytes: &[u8],
    ) -> Result<VertexAccessToken, VertexError> {
        match parse_adc_credentials_json(raw_bytes)? {
            AdcCredentials::ServiceAccount(sa_creds) => {
                self.exchange_service_account(path, &sa_creds).await
            }
            AdcCredentials::AuthorizedUser(user_creds) => {
                self.exchange_authorized_user(path, &user_creds).await
            }
        }
    }

    async fn exchange_service_account(
        &self,
        path: &Path,
        creds: &ServiceAccountCredentials,
    ) -> Result<VertexAccessToken, VertexError> {
        let token_url = self.resolve_oauth_token_url(creds.token_uri.as_deref())?;
        let now_ms = self.clock.now_unix_ms();
        let now_secs = now_ms / 1_000;

        let assertion = sign_service_account_jwt(
            &creds.client_email,
            creds.private_key_pem(),
            creds.private_key_id.as_deref(),
            &token_url,
            &self.options.oauth_scope,
            now_secs,
            MAX_JWT_LIFETIME_SECS,
        )?;
        self.protect_secret("vertex_sa_jwt_assertion", assertion.as_str())?;

        let form_body = Zeroizing::new(
            form_urlencoded::Serializer::new(String::new())
                .append_pair("grant_type", JWT_BEARER_GRANT_TYPE)
                .append_pair("assertion", assertion.as_str())
                .finish()
                .into_bytes(),
        );

        let token_resp = self
            .post_oauth_form(
                &token_url,
                form_body,
                &[assertion.as_str()],
                "service account JWT exchange",
            )
            .await?;

        Ok(VertexAccessToken::new(
            token_resp.access_token,
            token_resp.expires_at_unix_ms,
            VertexAuthSource::ServiceAccountFile {
                path: path.to_path_buf(),
            },
            None,
        ))
    }

    async fn exchange_authorized_user(
        &self,
        path: &Path,
        creds: &AuthorizedUserCredentials,
    ) -> Result<VertexAccessToken, VertexError> {
        self.protect_secret("vertex_adc_client_secret", creds.client_secret())?;
        self.protect_secret("vertex_adc_refresh_token", creds.refresh_token())?;
        self.protect_form_urlencoded_secret(
            "vertex_adc_client_secret_encoded",
            creds.client_secret(),
        )?;
        self.protect_form_urlencoded_secret(
            "vertex_adc_refresh_token_encoded",
            creds.refresh_token(),
        )?;

        let token_url = self.resolve_oauth_token_url(creds.token_uri.as_deref())?;
        let form_body = Zeroizing::new(
            form_urlencoded::Serializer::new(String::new())
                .append_pair("client_id", &creds.client_id)
                .append_pair("client_secret", creds.client_secret())
                .append_pair("refresh_token", creds.refresh_token())
                .append_pair("grant_type", "refresh_token")
                .finish()
                .into_bytes(),
        );

        let token_resp = self
            .post_oauth_form(
                &token_url,
                form_body,
                &[creds.client_secret(), creds.refresh_token()],
                "ADC authorized_user refresh exchange",
            )
            .await?;

        Ok(VertexAccessToken::new(
            token_resp.access_token,
            token_resp.expires_at_unix_ms,
            VertexAuthSource::AuthorizedUserFile {
                path: path.to_path_buf(),
            },
            creds.quota_project_id.clone(),
        ))
    }

    async fn resolve_gcloud_cli_token(&self) -> Result<VertexAccessToken, VertexError> {
        let timeout = Duration::from_millis(
            self.options
                .gcloud_timeout_ms
                .clamp(100, HARD_MAX_GCLOUD_TIMEOUT_MS),
        );
        let output = self
            .command_runner
            .run(
                &self.options.gcloud_program,
                &["auth", "application-default", "print-access-token"],
                timeout,
            )
            .await?;

        if !output.success {
            let detail =
                scrub_http_error_body(output.stderr.as_bytes(), &[], self.secret_redactor.as_ref());
            return Err(VertexError::Auth(format!(
                "`{}` exited with code {:?}: {}",
                self.options.gcloud_program, output.exit_code, detail
            )));
        }

        let token = validate_bearer_token(output.stdout.as_str(), "gcloud CLI")?;
        let expires_at_unix_ms = Some(
            self.clock
                .now_unix_ms()
                .saturating_add(self.options.gcloud_token_ttl_ms),
        );
        Ok(VertexAccessToken::new(
            token,
            expires_at_unix_ms,
            VertexAuthSource::GcloudCli,
            None,
        ))
    }

    async fn resolve_gce_metadata_token(&self) -> Result<VertexAccessToken, VertexError> {
        let url = self.resolve_metadata_token_url()?;
        let mut headers = BTreeMap::new();
        headers.insert("Metadata-Flavor".to_owned(), "Google".to_owned());

        let timeout_ms = self
            .options
            .gce_metadata_timeout_ms
            .clamp(100, HARD_MAX_GCE_METADATA_TIMEOUT_MS);

        let resp = self
            .transport
            .send(VertexAuthHttpRequest {
                method: "GET".to_owned(),
                url,
                headers,
                body: Zeroizing::new(Vec::new()),
                timeout_ms,
            })
            .await?;

        if (300..400).contains(&resp.status) {
            return Err(VertexError::Auth(format!(
                "GCE metadata server attempted HTTP {} redirect (blocked by RedirectPolicy::DenyAll)",
                resp.status
            )));
        }
        if !(200..300).contains(&resp.status) {
            let excerpt = scrub_http_error_body(&resp.body, &[], self.secret_redactor.as_ref());
            return Err(VertexError::Auth(format!(
                "GCE metadata token request failed with HTTP {}: {excerpt}",
                resp.status
            )));
        }

        let parsed = self.parse_token_response(&resp.body, "GCE metadata server")?;
        Ok(VertexAccessToken::new(
            parsed.access_token,
            parsed.expires_at_unix_ms,
            VertexAuthSource::GceMetadata,
            None,
        ))
    }

    async fn post_oauth_form(
        &self,
        url: &str,
        body: Zeroizing<Vec<u8>>,
        sensitive_literals: &[&str],
        op_name: &str,
    ) -> Result<ParsedOAuthToken, VertexError> {
        let mut headers = BTreeMap::new();
        headers.insert(
            "content-type".to_owned(),
            "application/x-www-form-urlencoded".to_owned(),
        );
        headers.insert("accept".to_owned(), "application/json".to_owned());

        let timeout_ms = self
            .options
            .oauth_timeout_ms
            .clamp(100, HARD_MAX_OAUTH_TIMEOUT_MS);

        let resp = self
            .transport
            .send(VertexAuthHttpRequest {
                method: "POST".to_owned(),
                url: url.to_owned(),
                headers,
                body,
                timeout_ms,
            })
            .await?;

        if (300..400).contains(&resp.status) {
            return Err(VertexError::Auth(format!(
                "{op_name} attempted HTTP {} redirect (blocked by RedirectPolicy::DenyAll)",
                resp.status
            )));
        }
        if !(200..300).contains(&resp.status) {
            let excerpt = scrub_http_error_body(
                &resp.body,
                sensitive_literals,
                self.secret_redactor.as_ref(),
            );
            return Err(VertexError::Auth(format!(
                "{op_name} failed with HTTP {}: {excerpt}",
                resp.status
            )));
        }

        self.parse_token_response(&resp.body, op_name)
    }

    fn parse_token_response(
        &self,
        body: &[u8],
        op_name: &str,
    ) -> Result<ParsedOAuthToken, VertexError> {
        #[derive(Deserialize, ZeroizeOnDrop)]
        struct RawTokenResponse {
            access_token: Option<String>,
            #[zeroize(skip)]
            expires_in: Option<u64>,
        }

        let mut parsed: RawTokenResponse = serde_json::from_slice(body).map_err(|err| {
            VertexError::Auth(format!(
                "{op_name} returned invalid JSON (line {}, column {})",
                err.line(),
                err.column()
            ))
        })?;

        let raw_token = Zeroizing::new(parsed.access_token.take().ok_or_else(|| {
            VertexError::Auth(format!("{op_name} response missing `access_token`"))
        })?);
        let access_token = validate_bearer_token(raw_token.as_str(), op_name)?;

        let expires_at_unix_ms = parsed.expires_in.map(|secs| {
            let capped_secs = secs.min(86_400);
            self.clock
                .now_unix_ms()
                .saturating_add(capped_secs.saturating_mul(1_000))
        });

        Ok(ParsedOAuthToken {
            access_token,
            expires_at_unix_ms,
        })
    }

    fn resolve_oauth_token_url(&self, file_token_uri: Option<&str>) -> Result<String, VertexError> {
        if let Some(ref override_url) = self.options.oauth_token_url_override {
            let parsed = validate_endpoint_url(override_url, "oauth_token_url_override")?;
            if parsed.scheme() == "http" && !is_loopback_host(&parsed) {
                return Err(VertexError::Auth(
                    "oauth_token_url_override must use https unless targeting a loopback test host"
                        .to_owned(),
                ));
            }
            return Ok(parsed.to_string());
        }

        let candidate = file_token_uri.unwrap_or(DEFAULT_OAUTH_TOKEN_URL);
        if candidate.contains("..") {
            return Err(VertexError::Auth(
                "refusing untrusted OAuth2 `token_uri` containing path traversal".to_owned(),
            ));
        }
        let parsed = validate_endpoint_url(candidate, "token_uri")?;
        if parsed.scheme() != "https" {
            return Err(VertexError::Auth(
                "GCP credentials `token_uri` must use https".to_owned(),
            ));
        }
        if parsed.port_or_known_default() != Some(443) {
            return Err(VertexError::Auth(
                "refusing untrusted OAuth2 `token_uri` with non-default port (expected 443)"
                    .to_owned(),
            ));
        }
        if parsed.query().is_some() {
            return Err(VertexError::Auth(
                "refusing untrusted OAuth2 `token_uri` with query string".to_owned(),
            ));
        }
        let host = parsed.host_str().map_or_default(str::to_ascii_lowercase);
        let path = parsed.path();
        if !ALLOWED_GOOGLE_OAUTH_ENDPOINTS.contains(&(host.as_str(), path)) {
            return Err(VertexError::Auth(format!(
                "refusing untrusted OAuth2 `token_uri` endpoint `{}`",
                scrub_error_label(&format!("{host}{path}"))
            )));
        }
        Ok(parsed.to_string())
    }

    fn resolve_metadata_token_url(&self) -> Result<String, VertexError> {
        let candidate = self
            .options
            .metadata_token_url_override
            .as_deref()
            .unwrap_or(DEFAULT_GCE_METADATA_TOKEN_URL);
        let parsed = validate_endpoint_url(candidate, "metadata_token_url")?;
        if parsed.scheme() == "http" && !is_local_or_gce_metadata_host(&parsed) {
            return Err(VertexError::Auth(
                "GCE metadata URL must use https, loopback, 169.254.169.254, or metadata.google.internal"
                    .to_owned(),
            ));
        }
        Ok(parsed.to_string())
    }

    fn protect_secret(&self, id: &str, secret: &str) -> Result<(), VertexError> {
        let Some(ref redactor) = self.secret_redactor else {
            return Ok(());
        };
        if secret.len() < MIN_REDACTED_KEY_BYTES {
            return Ok(());
        }
        redactor
            .protect(ProtectedSecret::new(id, secret, b"[REDACTED]".to_vec()))
            .map_err(|err| {
                VertexError::Auth(format!(
                    "failed protecting GCP credential in streaming redactor: {err}"
                ))
            })
    }

    fn protect_form_urlencoded_secret(&self, id: &str, raw: &str) -> Result<(), VertexError> {
        let encoded = form_urlencoded_value(raw);
        if encoded.as_str() == raw || encoded.len() > MAX_PROTECTED_SECRET_BYTES {
            return Ok(());
        }
        self.protect_secret(id, encoded.as_str())
    }
}

struct ParsedOAuthToken {
    access_token: Zeroizing<String>,
    expires_at_unix_ms: Option<u64>,
}

fn auth_error_detail(err: VertexError) -> String {
    match err {
        VertexError::Auth(msg) => msg,
        other => other.to_string(),
    }
}

fn has_auth_url_path_traversal(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    path.split('/').any(|seg| seg == ".." || seg == ".")
        || path.contains('\\')
        || lower.contains("%2e")
        || lower.contains("%2f")
        || lower.contains("%5c")
        || lower.contains("%00")
}

fn validate_endpoint_url(raw: &str, label: &str) -> Result<Url, VertexError> {
    if raw.bytes().any(|byte| byte.is_ascii_control()) {
        return Err(VertexError::Auth(format!(
            "{label} must not contain ASCII control characters"
        )));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(VertexError::Auth(format!("{label} must not be empty")));
    }
    if trimmed.chars().any(char::is_whitespace) {
        return Err(VertexError::Auth(format!(
            "{label} must not contain whitespace"
        )));
    }
    let Some((raw_scheme, after_scheme)) = trimmed.split_once("://") else {
        return Err(VertexError::Auth(format!(
            "{label} must begin with http:// or https://"
        )));
    };
    if !(raw_scheme.eq_ignore_ascii_case("https") || raw_scheme.eq_ignore_ascii_case("http")) {
        return Err(VertexError::Auth(format!(
            "unsupported {label} scheme `{raw_scheme}`; expected http or https"
        )));
    }
    let before_query_or_frag = after_scheme.split(['?', '#']).next().unwrap_or("");
    if before_query_or_frag.contains('\\') {
        return Err(VertexError::Auth(format!(
            "{label} must not contain backslashes"
        )));
    }
    let (raw_authority, raw_path) = before_query_or_frag
        .split_once('/')
        .map_or((before_query_or_frag, ""), |(authority, path)| {
            (authority, path)
        });
    if raw_authority.contains('@') {
        return Err(VertexError::Auth(format!(
            "{label} must not contain embedded userinfo"
        )));
    }
    if has_auth_url_path_traversal(raw_path) {
        return Err(VertexError::Auth(format!(
            "{label} path must not contain traversal segments"
        )));
    }

    let parsed =
        Url::parse(trimmed).map_err(|err| VertexError::Auth(format!("invalid {label}: {err}")))?;
    if !matches!(parsed.scheme(), "https" | "http") {
        return Err(VertexError::Auth(format!(
            "unsupported {label} scheme `{}`; expected http or https",
            parsed.scheme()
        )));
    }
    if parsed.host_str().is_none() {
        return Err(VertexError::Auth(format!("{label} must include a host")));
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(VertexError::Auth(format!(
            "{label} must not contain embedded userinfo"
        )));
    }
    if parsed.fragment().is_some() {
        return Err(VertexError::Auth(format!(
            "{label} must not contain a URL fragment"
        )));
    }
    if has_auth_url_path_traversal(parsed.path()) {
        return Err(VertexError::Auth(format!(
            "{label} path must not contain traversal segments"
        )));
    }
    Ok(parsed)
}

const fn clamp_u64(value: u64, low: u64, high: u64) -> u64 {
    if value < low {
        low
    } else if value > high {
        high
    } else {
        value
    }
}
