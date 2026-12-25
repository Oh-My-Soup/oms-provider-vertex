//! GCP Application Default Credentials (ADC) file parsing, bearer token validation, and
//! cross-platform default ADC path resolution (zeroized on drop, redacted `Debug`/`Display`).

use std::{
    fmt,
    fs::File,
    io::Read as _,
    path::{Path, PathBuf},
};

use oms_provider_support::scrub_error_label;
use serde::Deserialize;
use zeroize::{ZeroizeOnDrop, Zeroizing};

use super::transport::VertexEnv;
use crate::error::VertexError;

/// Maximum byte size accepted when reading a GCP credentials JSON file (`CS-37`).
pub const MAX_ADC_FILE_BYTES: usize = 256 * 1024;

/// Maximum byte length accepted for an `OAuth2` bearer access token (`CS-37`).
pub const MAX_BEARER_TOKEN_BYTES: usize = 16 * 1024;

/// Parsed GCP Service Account credentials (`"type": "service_account"`).
///
/// The private key PEM is zeroized on drop and redacted in [`fmt::Debug`] and [`fmt::Display`].
#[derive(Clone, PartialEq, Eq, ZeroizeOnDrop)]
pub struct ServiceAccountCredentials {
    #[zeroize(skip)]
    pub client_email: String,
    private_key: Zeroizing<String>,
    #[zeroize(skip)]
    pub private_key_id: Option<String>,
    #[zeroize(skip)]
    pub token_uri: Option<String>,
    #[zeroize(skip)]
    pub project_id: Option<String>,
}

impl ServiceAccountCredentials {
    /// Borrow the PEM private key internally for RS256 JWT signing.
    pub(super) fn private_key_pem(&self) -> &str {
        self.private_key.as_str()
    }
}

impl fmt::Debug for ServiceAccountCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ServiceAccountCredentials")
            .field("client_email", &self.client_email)
            .field("private_key", &"<REDACTED>")
            .field("private_key_id", &self.private_key_id)
            .field("token_uri", &self.token_uri)
            .field("project_id", &self.project_id)
            .finish()
    }
}

impl fmt::Display for ServiceAccountCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ServiceAccountCredentials(client_email={}, private_key=<REDACTED>)",
            self.client_email
        )
    }
}

/// Parsed GCP ADC authorized-user credentials (`"type": "authorized_user"`).
///
/// Both `client_secret` and `refresh_token` are zeroized on drop and redacted in
/// [`fmt::Debug`] and [`fmt::Display`].
#[derive(Clone, PartialEq, Eq, ZeroizeOnDrop)]
pub struct AuthorizedUserCredentials {
    #[zeroize(skip)]
    pub client_id: String,
    client_secret: Zeroizing<String>,
    refresh_token: Zeroizing<String>,
    #[zeroize(skip)]
    pub quota_project_id: Option<String>,
    #[zeroize(skip)]
    pub token_uri: Option<String>,
}

impl AuthorizedUserCredentials {
    pub(super) fn client_secret(&self) -> &str {
        self.client_secret.as_str()
    }

    pub(super) fn refresh_token(&self) -> &str {
        self.refresh_token.as_str()
    }
}

impl fmt::Debug for AuthorizedUserCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AuthorizedUserCredentials")
            .field("client_id", &self.client_id)
            .field("client_secret", &"<REDACTED>")
            .field("refresh_token", &"<REDACTED>")
            .field("quota_project_id", &self.quota_project_id)
            .field("token_uri", &self.token_uri)
            .finish()
    }
}

impl fmt::Display for AuthorizedUserCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "AuthorizedUserCredentials(client_id={}, client_secret=<REDACTED>, refresh_token=<REDACTED>)",
            self.client_id
        )
    }
}

/// Supported GCP ADC JSON credential variants.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdcCredentials {
    ServiceAccount(ServiceAccountCredentials),
    AuthorizedUser(AuthorizedUserCredentials),
}

#[derive(Deserialize, ZeroizeOnDrop)]
struct RawAdcFile {
    #[serde(rename = "type")]
    #[zeroize(skip)]
    credential_type: Option<String>,
    #[zeroize(skip)]
    client_email: Option<String>,
    private_key: Option<String>,
    #[zeroize(skip)]
    private_key_id: Option<String>,
    #[zeroize(skip)]
    token_uri: Option<String>,
    #[zeroize(skip)]
    project_id: Option<String>,
    #[zeroize(skip)]
    client_id: Option<String>,
    client_secret: Option<String>,
    refresh_token: Option<String>,
    #[zeroize(skip)]
    quota_project_id: Option<String>,
}

/// Read a credentials JSON file with a strict [`MAX_ADC_FILE_BYTES`] upper bound (`CS-37`),
/// returning `Ok(None)` when the path does not exist (`NotFound`).
pub(super) fn read_bounded_adc_file(
    path: &Path,
) -> Result<Option<Zeroizing<Vec<u8>>>, VertexError> {
    let file = match File::open(path) {
        Ok(opened) => opened,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(VertexError::Auth(format!(
                "failed opening GCP credentials file `{}`: {err}",
                path.display()
            )));
        }
    };

    let limit = (MAX_ADC_FILE_BYTES as u64).saturating_add(1);
    let mut raw = Zeroizing::new(Vec::new());
    file.take(limit).read_to_end(&mut raw).map_err(|err| {
        VertexError::Auth(format!(
            "failed reading GCP credentials file `{}`: {err}",
            path.display()
        ))
    })?;
    if raw.len() > MAX_ADC_FILE_BYTES {
        return Err(VertexError::Auth(format!(
            "GCP credentials file `{}` exceeds maximum size of {MAX_ADC_FILE_BYTES} bytes",
            path.display()
        )));
    }
    Ok(Some(raw))
}

/// Parse a GCP ADC JSON payload into [`AdcCredentials`] fail-closed without echoing raw secrets.
pub fn parse_adc_credentials_json(bytes: &[u8]) -> Result<AdcCredentials, VertexError> {
    if bytes.is_empty() {
        return Err(VertexError::Auth(
            "GCP credentials JSON file is empty".to_owned(),
        ));
    }
    if bytes.len() > MAX_ADC_FILE_BYTES {
        return Err(VertexError::Auth(format!(
            "GCP credentials JSON payload exceeds {MAX_ADC_FILE_BYTES} bytes"
        )));
    }

    let mut raw: RawAdcFile = serde_json::from_slice(bytes).map_err(|err| {
        VertexError::Auth(format!(
            "invalid GCP credentials JSON (line {}, column {})",
            err.line(),
            err.column()
        ))
    })?;

    let cred_type = raw
        .credential_type
        .take()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            VertexError::Auth("GCP credentials JSON is missing required `type` field".to_owned())
        })?;

    match cred_type.as_str() {
        "service_account" => {
            let client_email = required_trimmed_field(raw.client_email.take(), "client_email")?;
            let private_key_raw = raw.private_key.take().ok_or_else(|| {
                VertexError::Auth(
                    "service_account credentials missing required `private_key`".to_owned(),
                )
            })?;
            let private_key = Zeroizing::new(private_key_raw);
            if private_key.trim().is_empty() {
                return Err(VertexError::Auth(
                    "service_account `private_key` must not be empty".to_owned(),
                ));
            }
            Ok(AdcCredentials::ServiceAccount(ServiceAccountCredentials {
                client_email,
                private_key,
                private_key_id: optional_trimmed_field(raw.private_key_id.take()),
                token_uri: optional_trimmed_field(raw.token_uri.take()),
                project_id: optional_trimmed_field(raw.project_id.take()),
            }))
        }
        "authorized_user" => {
            let client_id = required_trimmed_field(raw.client_id.take(), "client_id")?;
            let client_secret = required_secret_field(raw.client_secret.take(), "client_secret")?;
            let refresh_token = required_secret_field(raw.refresh_token.take(), "refresh_token")?;
            Ok(AdcCredentials::AuthorizedUser(AuthorizedUserCredentials {
                client_id,
                client_secret,
                refresh_token,
                quota_project_id: optional_trimmed_field(raw.quota_project_id.take()),
                token_uri: optional_trimmed_field(raw.token_uri.take()),
            }))
        }
        other => Err(VertexError::Auth(format!(
            "unsupported GCP ADC credential type `{}` (expected `service_account` or `authorized_user`)",
            scrub_error_label(other)
        ))),
    }
}

/// Resolve the default gcloud user ADC JSON path cross-platform:
/// 1. `$CLOUDSDK_CONFIG/application_default_credentials.json` when `CLOUDSDK_CONFIG` is set
/// 2. On Windows: `%APPDATA%\gcloud\application_default_credentials.json`
/// 3. Elsewhere: `~/.config/gcloud/application_default_credentials.json`.
pub fn default_adc_credentials_path(env: &dyn VertexEnv) -> Option<PathBuf> {
    if let Some(cloudsdk_config) = env.get("CLOUDSDK_CONFIG") {
        let trimmed = cloudsdk_config.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed).join("application_default_credentials.json"));
        }
    }

    if cfg!(windows) {
        if let Some(appdata) = env.appdata_dir() {
            return Some(
                appdata
                    .join("gcloud")
                    .join("application_default_credentials.json"),
            );
        }
    }

    env.home_dir().map(|home| {
        home.join(".config")
            .join("gcloud")
            .join("application_default_credentials.json")
    })
}

/// Validate a raw `OAuth2` bearer access token fail-closed against empty values, control characters
/// (`CR`, `LF`, `NUL`), whitespace, non-ASCII bytes, and excessive size.
pub(super) fn validate_bearer_token(
    raw: &str,
    source_label: &str,
) -> Result<Zeroizing<String>, VertexError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(VertexError::Auth(format!(
            "GCP bearer token from {source_label} is empty"
        )));
    }
    if trimmed.len() > MAX_BEARER_TOKEN_BYTES {
        return Err(VertexError::Auth(format!(
            "GCP bearer token from {source_label} exceeds maximum length of {MAX_BEARER_TOKEN_BYTES} bytes"
        )));
    }
    if trimmed.bytes().any(|byte| !byte.is_ascii_graphic()) {
        return Err(VertexError::Auth(format!(
            "GCP bearer token from {source_label} contains forbidden whitespace, control, or non-ASCII characters"
        )));
    }
    Ok(Zeroizing::new(trimmed.to_owned()))
}

fn required_trimmed_field(raw: Option<String>, field: &str) -> Result<String, VertexError> {
    raw.map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            VertexError::Auth(format!(
                "GCP credentials JSON missing required `{field}` field"
            ))
        })
}

fn required_secret_field(
    raw: Option<String>,
    field: &str,
) -> Result<Zeroizing<String>, VertexError> {
    let value = Zeroizing::new(raw.ok_or_else(|| {
        VertexError::Auth(format!(
            "GCP credentials JSON missing required `{field}` field"
        ))
    })?);
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err(VertexError::Auth(format!(
            "GCP credentials JSON `{field}` must not be empty"
        )));
    }
    Ok(Zeroizing::new(trimmed.to_owned()))
}

fn optional_trimmed_field(raw: Option<String>) -> Option<String> {
    raw.map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
}
