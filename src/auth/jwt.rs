//! Pure-Rust RS256 JWT assertion signing for Google Cloud Service Account `OAuth2` exchanges
//! (`rsa` + `pkcs8` + `sha2`, zero C/SDK dependencies, redacted `Debug`/`Display`, zeroized on drop).

use std::fmt;

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use pkcs8::DecodePrivateKey as _;
use rsa::{
    RsaPrivateKey,
    pkcs1::DecodeRsaPrivateKey as _,
    pkcs1v15::SigningKey,
    signature::{SignatureEncoding as _, Signer as _},
    traits::PublicKeyParts as _,
};
use serde_json::{Map, Value};
use sha2::Sha256;
use zeroize::{ZeroizeOnDrop, Zeroizing};

use crate::error::VertexError;

/// Minimum RSA modulus size in bits accepted for Service Account JWT signing (NIST / GCP standard).
pub const MIN_RSA_KEY_BITS: usize = 2_048;

/// Maximum `OAuth2` JWT assertion lifetime in seconds permitted by Google `OAuth2` (1 hour).
pub const MAX_JWT_LIFETIME_SECS: u64 = 3_600;

/// Maximum PEM byte length accepted for a Service Account private key (`CS-37`).
const MAX_PRIVATE_KEY_PEM_BYTES: usize = 64 * 1024;

/// Redacted, zeroize-on-drop RS256 JWT assertion ready for `OAuth2` `jwt-bearer` token exchange.
#[derive(Clone, PartialEq, Eq, ZeroizeOnDrop)]
pub struct SignedJwtAssertion {
    compact: Zeroizing<String>,
}

impl fmt::Debug for SignedJwtAssertion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SignedJwtAssertion")
            .field("compact", &"<REDACTED>")
            .finish()
    }
}

impl fmt::Display for SignedJwtAssertion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SignedJwtAssertion(<REDACTED>)")
    }
}

impl SignedJwtAssertion {
    /// Borrow the compact JWS (`header.payload.signature`) for internal `OAuth2` form encoding.
    pub(super) fn as_str(&self) -> &str {
        self.compact.as_str()
    }
}

/// Sign a Google `OAuth2` `RS256` Service Account JWT assertion using pure-Rust `rsa` + `pkcs8` +
/// `sha2`.
///
/// The private key and signed compact JWS are zeroized on drop and never echoed in errors or
/// `Debug`/`Display` output (`R19`).
pub fn sign_service_account_jwt(
    client_email: &str,
    private_key_pem: &str,
    private_key_id: Option<&str>,
    audience: &str,
    scope: &str,
    now_unix_secs: u64,
    lifetime_secs: u64,
) -> Result<SignedJwtAssertion, VertexError> {
    let iss = client_email.trim();
    if iss.is_empty() {
        return Err(VertexError::Auth(
            "service account `client_email` must not be empty".to_owned(),
        ));
    }
    let aud = audience.trim();
    if aud.is_empty() {
        return Err(VertexError::Auth(
            "OAuth2 JWT `aud` must not be empty".to_owned(),
        ));
    }
    let scope_trimmed = scope.trim();
    if scope_trimmed.is_empty() {
        return Err(VertexError::Auth(
            "OAuth2 JWT `scope` must not be empty".to_owned(),
        ));
    }
    if lifetime_secs == 0 || lifetime_secs > MAX_JWT_LIFETIME_SECS {
        return Err(VertexError::Auth(format!(
            "OAuth2 JWT lifetime must be within 1..={MAX_JWT_LIFETIME_SECS} seconds"
        )));
    }
    let exp = now_unix_secs.checked_add(lifetime_secs).ok_or_else(|| {
        VertexError::Auth("OAuth2 JWT expiration timestamp overflowed u64".to_owned())
    })?;

    let private_key = parse_rsa_private_key_pem(private_key_pem)?;

    let mut header = Map::new();
    header.insert("alg".to_owned(), Value::String("RS256".to_owned()));
    header.insert("typ".to_owned(), Value::String("JWT".to_owned()));
    if let Some(kid) = private_key_id
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        header.insert("kid".to_owned(), Value::String(kid.to_owned()));
    }

    let mut claims = Map::new();
    claims.insert("iss".to_owned(), Value::String(iss.to_owned()));
    claims.insert("scope".to_owned(), Value::String(scope_trimmed.to_owned()));
    claims.insert("aud".to_owned(), Value::String(aud.to_owned()));
    claims.insert("iat".to_owned(), Value::from(now_unix_secs));
    claims.insert("exp".to_owned(), Value::from(exp));

    let header_bytes = serde_json::to_vec(&Value::Object(header)).map_err(|error| {
        VertexError::Auth(format!("failed serializing OAuth2 JWT header: {error}"))
    })?;
    let claims_bytes = serde_json::to_vec(&Value::Object(claims)).map_err(|error| {
        VertexError::Auth(format!("failed serializing OAuth2 JWT claims: {error}"))
    })?;

    let header_b64 = URL_SAFE_NO_PAD.encode(&header_bytes);
    let claims_b64 = URL_SAFE_NO_PAD.encode(&claims_bytes);
    let signing_input = Zeroizing::new(format!("{header_b64}.{claims_b64}"));

    let signing_key = SigningKey::<Sha256>::new(private_key);
    let signature = signing_key.sign(signing_input.as_bytes());
    let sig_b64 = Zeroizing::new(URL_SAFE_NO_PAD.encode(signature.to_bytes()));

    let compact = Zeroizing::new(format!("{}.{}", signing_input.as_str(), sig_b64.as_str()));
    Ok(SignedJwtAssertion { compact })
}

fn parse_rsa_private_key_pem(raw_pem: &str) -> Result<RsaPrivateKey, VertexError> {
    let trimmed = raw_pem.trim();
    if trimmed.is_empty() {
        return Err(VertexError::Auth(
            "service account `private_key` PEM must not be empty".to_owned(),
        ));
    }
    if trimmed.len() > MAX_PRIVATE_KEY_PEM_BYTES {
        return Err(VertexError::Auth(format!(
            "service account `private_key` PEM exceeds maximum size of {MAX_PRIVATE_KEY_PEM_BYTES} bytes"
        )));
    }

    let key = match RsaPrivateKey::from_pkcs8_pem(trimmed) {
        Ok(parsed) => parsed,
        Err(_pkcs8_err) if trimmed.contains("BEGIN RSA PRIVATE KEY") => {
            RsaPrivateKey::from_pkcs1_pem(trimmed).map_err(|_pkcs1_err| {
                VertexError::Auth(
                    "failed parsing service account RSA private key PEM (PKCS#1)".to_owned(),
                )
            })?
        }
        Err(_pkcs8_err) => {
            return Err(VertexError::Auth(
                "failed parsing service account RSA private key PEM (PKCS#8)".to_owned(),
            ));
        }
    };

    let key_bits = key.size().saturating_mul(8);
    if key_bits < MIN_RSA_KEY_BITS {
        return Err(VertexError::Auth(format!(
            "service account RSA private key must be at least {MIN_RSA_KEY_BITS} bits (got {key_bits})"
        )));
    }

    Ok(key)
}
