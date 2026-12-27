//! Injectable environment, `RedirectPolicy::DenyAll` HTTP transport, and bounded direct-exec
//! subprocess runner for [`super::VertexAuthChain`].

use std::{
    borrow::Cow, collections::BTreeMap, fmt, net::IpAddr, path::PathBuf, process::Stdio,
    time::Duration,
};

use async_trait::async_trait;
use oms_provider_support::scrub_error_message;
use tokio::io::{AsyncRead, AsyncReadExt as _};
use url::Url;
use zeroize::{ZeroizeOnDrop, Zeroizing};

use crate::error::VertexError;

/// Maximum response body read from `OAuth2` token or GCE metadata endpoints (`CS-37`).
pub const MAX_AUTH_RESPONSE_BYTES: usize = 256 * 1024;

/// Maximum bytes read from `gcloud` stdout or stderr pipes (`CS-37`).
pub const MAX_COMMAND_OUTPUT_BYTES: u64 = 64 * 1024;

/// Environment variable and user directory lookup abstraction so [`super::VertexAuthChain`] can
/// be tested deterministically without mutating process environment state.
pub trait VertexEnv: Send + Sync {
    /// Read a trimmed non-empty environment variable value, if set.
    fn get(&self, key: &str) -> Option<String>;

    /// Resolve the current user's home directory, if available.
    fn home_dir(&self) -> Option<PathBuf>;

    /// Resolve the Windows `%APPDATA%` directory, if available.
    fn appdata_dir(&self) -> Option<PathBuf> {
        self.get("APPDATA").map(PathBuf::from)
    }
}

/// Live process environment implementation backed by [`std::env::var`] and
/// [`oms_platform_user::home_dir`].
#[derive(Debug, Default, Clone, Copy)]
pub struct ProcessVertexEnv;

impl VertexEnv for ProcessVertexEnv {
    fn get(&self, key: &str) -> Option<String> {
        std::env::var(key).ok().filter(|val| !val.trim().is_empty())
    }

    fn home_dir(&self) -> Option<PathBuf> {
        oms_platform_user::home_dir()
    }
}

/// Deterministic in-memory [`VertexEnv`] for isolated testing and custom host wiring.
///
/// Stored environment values are zeroized on drop and redacted in [`fmt::Debug`] (exposing keys
/// only) so bearer tokens never leak into diagnostics (`CS-54`, `R19`).
#[derive(Default, Clone)]
pub struct MapVertexEnv {
    vars: BTreeMap<String, Zeroizing<String>>,
    home: Option<PathBuf>,
    appdata: Option<PathBuf>,
}

impl fmt::Debug for MapVertexEnv {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let var_keys: Vec<&str> = self.vars.keys().map(String::as_str).collect();
        f.debug_struct("MapVertexEnv")
            .field("var_keys", &var_keys)
            .field("home", &self.home)
            .field("appdata", &self.appdata)
            .finish()
    }
}

impl MapVertexEnv {
    /// Create an empty [`MapVertexEnv`].
    pub const fn new() -> Self {
        Self {
            vars: BTreeMap::new(),
            home: None,
            appdata: None,
        }
    }

    /// Insert an environment variable entry (stored in [`Zeroizing<String>`]).
    pub fn with_var(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.vars.insert(key.into(), Zeroizing::new(value.into()));
        self
    }

    /// Set the home directory used for `~/.config/gcloud/application_default_credentials.json`.
    pub fn with_home_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.home = Some(path.into());
        self
    }

    /// Set the `%APPDATA%` directory used on Windows for gcloud ADC resolution.
    pub fn with_appdata_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.appdata = Some(path.into());
        self
    }
}

impl VertexEnv for MapVertexEnv {
    fn get(&self, key: &str) -> Option<String> {
        self.vars
            .get(key)
            .filter(|val| !val.trim().is_empty())
            .map(|val| val.as_str().to_owned())
    }

    fn home_dir(&self) -> Option<PathBuf> {
        self.home.clone()
    }

    fn appdata_dir(&self) -> Option<PathBuf> {
        self.appdata
            .clone()
            .or_else(|| self.get("APPDATA").map(PathBuf::from))
    }
}

/// Minimal HTTP request DTO sent by [`super::VertexAuthChain`] to Google `OAuth2` or GCE metadata.
///
/// Implements a redacted [`fmt::Debug`] that omits `body` and sensitive header values (`R19`).
#[derive(Clone, PartialEq, Eq, ZeroizeOnDrop)]
pub struct VertexAuthHttpRequest {
    #[zeroize(skip)]
    pub method: String,
    #[zeroize(skip)]
    pub url: String,
    #[zeroize(skip)]
    pub headers: BTreeMap<String, String>,
    pub body: Zeroizing<Vec<u8>>,
    #[zeroize(skip)]
    pub timeout_ms: u64,
}

impl fmt::Debug for VertexAuthHttpRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let header_names: Vec<&str> = self.headers.keys().map(String::as_str).collect();
        f.debug_struct("VertexAuthHttpRequest")
            .field("method", &self.method)
            .field("url", &self.url)
            .field("header_names", &header_names)
            .field("body_len", &self.body.len())
            .field("timeout_ms", &self.timeout_ms)
            .finish()
    }
}

/// Minimal HTTP response DTO returned by [`VertexAuthTransport`].
///
/// The response `body` is zeroized on drop and redacted in [`fmt::Debug`] (`R19`).
#[derive(Clone, PartialEq, Eq, ZeroizeOnDrop)]
pub struct VertexAuthHttpResponse {
    #[zeroize(skip)]
    pub status: u16,
    #[zeroize(skip)]
    pub headers: BTreeMap<String, String>,
    pub body: Zeroizing<Vec<u8>>,
}

impl fmt::Debug for VertexAuthHttpResponse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let header_names: Vec<&str> = self.headers.keys().map(String::as_str).collect();
        f.debug_struct("VertexAuthHttpResponse")
            .field("status", &self.status)
            .field("header_names", &header_names)
            .field("body_len", &self.body.len())
            .finish()
    }
}

/// Pluggable HTTP transport for GCP `OAuth2` token exchanges and GCE metadata queries.
///
/// Implementations MUST disable automatic HTTP redirect following (`RedirectPolicy::DenyAll`).
#[async_trait]
pub trait VertexAuthTransport: Send + Sync {
    async fn send(&self, req: VertexAuthHttpRequest)
    -> Result<VertexAuthHttpResponse, VertexError>;
}

/// Production `reqwest` transport enforcing `reqwest::redirect::Policy::none()`
/// (`RedirectPolicy::DenyAll`) and `no_proxy()` on link-local/loopback endpoints.
#[derive(Clone)]
pub struct ReqwestVertexAuthTransport {
    public_client: reqwest::Client,
    local_client: reqwest::Client,
}

impl fmt::Debug for ReqwestVertexAuthTransport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReqwestVertexAuthTransport")
            .field("redirect_policy", &"deny_all")
            .finish()
    }
}

impl ReqwestVertexAuthTransport {
    /// Construct a new [`ReqwestVertexAuthTransport`] with redirects strictly disabled.
    pub fn new() -> Result<Self, VertexError> {
        let public_client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|err| {
                VertexError::Auth(format!("failed constructing GCP auth HTTP client: {err}"))
            })?;
        let local_client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .no_proxy()
            .build()
            .map_err(|err| {
                VertexError::Auth(format!(
                    "failed constructing GCP metadata/local HTTP client: {err}"
                ))
            })?;
        Ok(Self {
            public_client,
            local_client,
        })
    }
}

pub(super) fn is_loopback_host(url: &Url) -> bool {
    let Some(host) = url.host_str() else {
        return false;
    };
    let normalized = host
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_ascii_lowercase();
    if normalized == "localhost" {
        return true;
    }
    normalized
        .parse::<IpAddr>()
        .is_ok_and(|ip| ip.is_loopback())
}

pub(super) fn is_local_or_gce_metadata_host(url: &Url) -> bool {
    if is_loopback_host(url) {
        return true;
    }
    let Some(host) = url.host_str() else {
        return false;
    };
    let normalized = host
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_ascii_lowercase();
    if normalized == "metadata.google.internal" {
        return true;
    }
    match normalized.parse::<IpAddr>() {
        Ok(IpAddr::V4(v4)) => v4.octets() == [169, 254, 169, 254],
        _ => false,
    }
}

#[async_trait]
impl VertexAuthTransport for ReqwestVertexAuthTransport {
    async fn send(
        &self,
        req: VertexAuthHttpRequest,
    ) -> Result<VertexAuthHttpResponse, VertexError> {
        let parsed = Url::parse(&req.url)
            .map_err(|err| VertexError::Auth(format!("invalid GCP auth endpoint URL: {err}")))?;
        if !matches!(parsed.scheme(), "https" | "http") {
            return Err(VertexError::Auth(format!(
                "unsupported GCP auth URL scheme `{}`; expected http or https",
                parsed.scheme()
            )));
        }
        if parsed.host_str().is_none() {
            return Err(VertexError::Auth(
                "GCP auth URL must include a host".to_owned(),
            ));
        }
        if !parsed.username().is_empty() || parsed.password().is_some() {
            return Err(VertexError::Auth(
                "GCP auth URL must not contain embedded userinfo".to_owned(),
            ));
        }

        let client = if is_local_or_gce_metadata_host(&parsed) {
            &self.local_client
        } else {
            &self.public_client
        };
        let method = reqwest::Method::from_bytes(req.method.trim().as_bytes()).map_err(|err| {
            VertexError::Auth(format!(
                "invalid GCP auth HTTP method `{}`: {err}",
                req.method
            ))
        })?;

        let mut builder = client
            .request(method, parsed)
            .timeout(Duration::from_millis(req.timeout_ms.max(100)));
        for (name, value) in &req.headers {
            builder = builder.header(name.as_str(), value.as_str());
        }
        if !req.body.is_empty() {
            builder = builder.body(req.body.as_slice().to_vec());
        }

        let mut resp = builder.send().await.map_err(|err| {
            let scrubbed = scrub_error_message(&err.without_url().to_string());
            VertexError::Auth(format!("GCP auth HTTP request failed: {scrubbed}"))
        })?;

        let status = resp.status().as_u16();
        let mut headers = BTreeMap::new();
        for (name, value) in resp.headers() {
            if let Ok(text) = value.to_str() {
                headers.insert(name.as_str().to_ascii_lowercase(), text.to_owned());
            }
        }

        let mut body = Zeroizing::new(Vec::new());
        while let Some(chunk) = resp.chunk().await.map_err(|err| {
            let scrubbed = scrub_error_message(&err.without_url().to_string());
            VertexError::Auth(format!(
                "failed reading GCP auth HTTP response body: {scrubbed}"
            ))
        })? {
            if body.len().saturating_add(chunk.len()) > MAX_AUTH_RESPONSE_BYTES {
                return Err(VertexError::Auth(format!(
                    "GCP auth HTTP response body exceeded maximum limit of {MAX_AUTH_RESPONSE_BYTES} bytes"
                )));
            }
            body.extend_from_slice(&chunk);
        }

        Ok(VertexAuthHttpResponse {
            status,
            headers,
            body,
        })
    }
}

/// Output captured from a bounded external auth command (such as `gcloud`).
///
/// Both `stdout` and `stderr` are zeroized on drop and omitted from [`fmt::Debug`] (`R19`).
#[derive(Clone, PartialEq, Eq, ZeroizeOnDrop)]
pub struct VertexCommandOutput {
    #[zeroize(skip)]
    pub success: bool,
    #[zeroize(skip)]
    pub exit_code: Option<i32>,
    pub stdout: Zeroizing<String>,
    pub stderr: String,
}

impl fmt::Debug for VertexCommandOutput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VertexCommandOutput")
            .field("success", &self.success)
            .field("exit_code", &self.exit_code)
            .field("stdout", &"<REDACTED>")
            .field("stderr_len", &self.stderr.len())
            .finish()
    }
}

/// Pluggable direct-exec subprocess runner for opt-in `gcloud` token lookup.
#[async_trait]
pub trait VertexCommandRunner: Send + Sync {
    async fn run(
        &self,
        program: &str,
        args: &[&str],
        timeout: Duration,
    ) -> Result<VertexCommandOutput, VertexError>;
}

/// Production direct-exec subprocess runner (`tokio::process::Command`) enforcing `Stdio::null()`
/// stdin, bounded pipe reads, `kill_on_drop(true)`, explicit kill-and-reap on timeout, and a
/// Windows `gcloud.cmd` fallback for Google Cloud SDK installations.
#[derive(Debug, Default, Clone, Copy)]
pub struct ProcessCommandRunner;

#[async_trait]
impl VertexCommandRunner for ProcessCommandRunner {
    #[expect(
        clippy::let_underscore_must_use,
        reason = "killing and reaping a timed-out or failed child process is best-effort; the original error is returned"
    )]
    async fn run(
        &self,
        program: &str,
        args: &[&str],
        timeout: Duration,
    ) -> Result<VertexCommandOutput, VertexError> {
        let (mut child, effective_program) = spawn_direct_command(program, args)?;

        let mut stdout_pipe = child.stdout.take();
        let mut stderr_pipe = child.stderr.take();
        let wait_fut = async {
            let (status, stdout, stderr) = tokio::try_join!(
                child.wait(),
                read_bounded_pipe(stdout_pipe.as_mut()),
                read_bounded_pipe(stderr_pipe.as_mut()),
            )?;
            Ok::<
                (
                    std::process::ExitStatus,
                    Zeroizing<Vec<u8>>,
                    Zeroizing<Vec<u8>>,
                ),
                std::io::Error,
            >((status, stdout, stderr))
        };

        let (status, stdout_bytes, stderr_bytes) =
            match tokio::time::timeout(timeout, wait_fut).await {
                Ok(Ok(out)) => out,
                Ok(Err(err)) => {
                    let _ = child.start_kill();
                    let _ = child.wait().await;
                    return Err(VertexError::Auth(format!(
                        "failed reading output from `{effective_program}`: {err}"
                    )));
                }
                Err(_) => {
                    let _ = child.start_kill();
                    let _ = child.wait().await;
                    return Err(VertexError::Auth(format!(
                        "`{effective_program}` timed out after {}ms",
                        timeout.as_millis()
                    )));
                }
            };

        let stdout = Zeroizing::new(String::from_utf8_lossy(&stdout_bytes).into_owned());
        // Keep the full bounded stderr intact here so `VertexAuthChain::resolve_gcloud_cli_token`
        // runs `StreamingLiteralRedactor` before excerpt truncation (`CS-55`, `R19`).
        let stderr = String::from_utf8_lossy(&stderr_bytes).into_owned();
        Ok(VertexCommandOutput {
            success: status.success(),
            exit_code: status.code(),
            stdout,
            stderr,
        })
    }
}

fn build_direct_command(program: &str, args: &[&str]) -> tokio::process::Command {
    let mut cmd = tokio::process::Command::new(program);
    cmd.args(args);
    cmd.stdin(Stdio::null());
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());
    cmd.kill_on_drop(true);
    cmd
}

fn spawn_direct_command<'a>(
    program: &'a str,
    args: &[&str],
) -> Result<(tokio::process::Child, Cow<'a, str>), VertexError> {
    match build_direct_command(program, args).spawn() {
        Ok(child) => Ok((child, Cow::Borrowed(program))),
        Err(primary_err) => {
            #[cfg(windows)]
            if should_try_windows_gcloud_fallback(&primary_err) {
                if let Some(fallback_program) = windows_gcloud_fallback_program(program) {
                    return match build_direct_command(&fallback_program, args).spawn() {
                        Ok(child) => Ok((child, Cow::Owned(fallback_program))),
                        Err(fallback_err) => Err(VertexError::Auth(format!(
                            "failed executing `{program}` ({primary_err}) or Windows fallback `{fallback_program}` ({fallback_err}) for GCP ADC fallback"
                        ))),
                    };
                }
            }
            Err(VertexError::Auth(format!(
                "failed executing `{program}` for GCP ADC fallback: {primary_err}"
            )))
        }
    }
}

#[cfg(any(windows, test))]
fn windows_gcloud_fallback_program(program: &str) -> Option<String> {
    if program.eq_ignore_ascii_case("gcloud") {
        return Some("gcloud.cmd".to_owned());
    }
    let path = std::path::Path::new(program);
    let file_name = path.file_name()?.to_str()?;
    if file_name.eq_ignore_ascii_case("gcloud") {
        return Some(path.with_extension("cmd").to_string_lossy().into_owned());
    }
    None
}

#[cfg(any(windows, test))]
fn should_try_windows_gcloud_fallback(err: &std::io::Error) -> bool {
    // 193 is Windows ERROR_BAD_EXE_FORMAT when CreateProcessW encounters the extensionless
    // POSIX `gcloud` shell script alongside `gcloud.cmd` in Google Cloud SDK bin directories.
    matches!(
        err.kind(),
        std::io::ErrorKind::NotFound | std::io::ErrorKind::PermissionDenied
    ) || err.raw_os_error() == Some(193)
}

async fn read_bounded_pipe(
    pipe: Option<&mut (impl AsyncRead + Unpin)>,
) -> std::io::Result<Zeroizing<Vec<u8>>> {
    let mut output = Zeroizing::new(Vec::new());
    if let Some(reader) = pipe {
        reader
            .take(MAX_COMMAND_OUTPUT_BYTES.saturating_add(1))
            .read_to_end(&mut output)
            .await?;
    }
    if output.len() as u64 > MAX_COMMAND_OUTPUT_BYTES {
        return Err(std::io::Error::other(format!(
            "command output exceeded {MAX_COMMAND_OUTPUT_BYTES} bytes"
        )));
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::{should_try_windows_gcloud_fallback, windows_gcloud_fallback_program};

    #[test]
    fn windows_gcloud_fallback_resolves_cmd_entrypoint_and_triggers_on_expected_spawn_errors() {
        assert_eq!(
            windows_gcloud_fallback_program("gcloud").as_deref(),
            Some("gcloud.cmd")
        );
        assert_eq!(
            windows_gcloud_fallback_program("GCLOUD").as_deref(),
            Some("gcloud.cmd")
        );
        assert_eq!(
            windows_gcloud_fallback_program("/opt/google-cloud-sdk/bin/gcloud").as_deref(),
            Some("/opt/google-cloud-sdk/bin/gcloud.cmd")
        );
        assert_eq!(windows_gcloud_fallback_program("gcloud.cmd"), None);
        assert_eq!(windows_gcloud_fallback_program("gcloud.exe"), None);
        assert_eq!(windows_gcloud_fallback_program("/bin/sh"), None);
        assert_eq!(windows_gcloud_fallback_program(""), None);

        assert!(should_try_windows_gcloud_fallback(&std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "not found",
        )));
        assert!(should_try_windows_gcloud_fallback(&std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "permission denied",
        )));
        assert!(should_try_windows_gcloud_fallback(
            &std::io::Error::from_raw_os_error(193)
        ));
        assert!(!should_try_windows_gcloud_fallback(&std::io::Error::new(
            std::io::ErrorKind::TimedOut,
            "timed out",
        )));
    }
}
