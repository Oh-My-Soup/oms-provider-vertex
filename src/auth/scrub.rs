//! Pre-truncation OAuth and auth HTTP error-body secret scrubbing (`R19`, `CS-55`).
//!
//! Replaces raw, `application/x-www-form-urlencoded`, lowercase percent-encoded, and JSON-escaped
//! credential literals plus any session secrets registered in [`StreamingLiteralRedactor`]
//! **before** delegating to [`oms_provider_support::scrub_raw_body_excerpt`] for bounded
//! diagnostic truncation.

use std::cmp::Reverse;

use oms_provider_support::scrub_raw_body_excerpt;
use oms_security_runtime::StreamingLiteralRedactor;
use url::form_urlencoded;
use zeroize::Zeroizing;

use super::transport::MAX_AUTH_RESPONSE_BYTES;

/// Encode `raw` using `application/x-www-form-urlencoded` rules into a zeroized buffer.
pub(super) fn form_urlencoded_value(raw: &str) -> Zeroizing<String> {
    Zeroizing::new(form_urlencoded::byte_serialize(raw.as_bytes()).collect())
}

/// Scrub raw, percent-encoded, and JSON-escaped `sensitive_literals` plus any secrets registered
/// in `redactor` BEFORE truncating the diagnostic excerpt (`R19`, `CS-55`).
pub(super) fn scrub_http_error_body(
    body: &[u8],
    sensitive_literals: &[&str],
    redactor: Option<&StreamingLiteralRedactor>,
) -> String {
    let trimmed = body.trim_ascii_start();
    let pre_truncated = trimmed.len() > MAX_AUTH_RESPONSE_BYTES;
    let bounded = trimmed.get(..MAX_AUTH_RESPONSE_BYTES).unwrap_or(trimmed);

    let mut buf = Zeroizing::new(bounded.to_vec());
    let patterns = collect_sensitive_literal_patterns(sensitive_literals);
    for pattern in &patterns {
        buf = replace_byte_pattern(&buf, pattern.as_bytes(), b"[REDACTED]");
    }
    if pre_truncated {
        trim_trailing_partial_pattern(&mut buf, &patterns);
    }
    if let Some(session_redactor) = redactor {
        buf = if pre_truncated {
            let mut stream_redactor = session_redactor.clone();
            Zeroizing::new(stream_redactor.push_chunk(&buf))
        } else {
            Zeroizing::new(session_redactor.redact_bytes(&buf))
        };
    }

    let mut excerpt = scrub_raw_body_excerpt(&buf);
    if pre_truncated && !excerpt.ends_with("...") {
        excerpt.push_str("...");
    }
    excerpt
}

fn push_unique_pattern(patterns: &mut Vec<Zeroizing<String>>, candidate: Zeroizing<String>) {
    if !candidate.is_empty()
        && !patterns
            .iter()
            .any(|existing| existing.as_str() == candidate.as_str())
    {
        patterns.push(candidate);
    }
}

fn collect_sensitive_literal_patterns(sensitive_literals: &[&str]) -> Vec<Zeroizing<String>> {
    let mut patterns = Vec::new();
    for &literal in sensitive_literals {
        if literal.is_empty() {
            continue;
        }
        push_unique_pattern(&mut patterns, Zeroizing::new(literal.to_owned()));

        let encoded = form_urlencoded_value(literal);
        let lower_encoded = lowercase_percent_escapes(&encoded);
        let pct20 = encoded
            .contains('+')
            .then(|| Zeroizing::new(encoded.replace('+', "%20")));
        push_unique_pattern(&mut patterns, encoded);
        push_unique_pattern(&mut patterns, lower_encoded);
        if let Some(pct20_val) = pct20 {
            let lower_pct20 = lowercase_percent_escapes(&pct20_val);
            push_unique_pattern(&mut patterns, pct20_val);
            push_unique_pattern(&mut patterns, lower_pct20);
        }

        if literal.contains('/') {
            push_unique_pattern(&mut patterns, Zeroizing::new(literal.replace('/', "\\/")));
        }
        if let Ok(json_quoted) = serde_json::to_string(literal) {
            let json_quoted = Zeroizing::new(json_quoted);
            if let Some(escaped) = json_quoted
                .strip_prefix('"')
                .and_then(|inner| inner.strip_suffix('"'))
            {
                push_unique_pattern(&mut patterns, Zeroizing::new(escaped.to_owned()));
            }
        }
    }
    patterns.sort_by_key(|pattern| Reverse(pattern.len()));
    patterns
}

fn lowercase_percent_escapes(encoded: &str) -> Zeroizing<String> {
    let bytes = encoded.as_bytes();
    let mut out = Zeroizing::new(String::with_capacity(encoded.len()));
    let mut idx = 0usize;
    while idx < bytes.len() {
        if let Some(&[b'%', hi, lo]) = bytes.get(idx..idx.saturating_add(3)) {
            if hi.is_ascii_hexdigit() && lo.is_ascii_hexdigit() {
                out.push('%');
                out.push(char::from(hi.to_ascii_lowercase()));
                out.push(char::from(lo.to_ascii_lowercase()));
                idx = idx.saturating_add(3);
                continue;
            }
        }
        if let Some(ch) = encoded.get(idx..).and_then(|rest| rest.chars().next()) {
            out.push(ch);
            idx = idx.saturating_add(ch.len_utf8());
        } else {
            break;
        }
    }
    out
}

fn replace_byte_pattern(haystack: &[u8], needle: &[u8], replacement: &[u8]) -> Zeroizing<Vec<u8>> {
    let Some(&first) = needle.first() else {
        return Zeroizing::new(haystack.to_vec());
    };
    if haystack.len() < needle.len() {
        return Zeroizing::new(haystack.to_vec());
    }
    let mut out = Zeroizing::new(Vec::with_capacity(haystack.len()));
    let mut pos = 0usize;
    while pos < haystack.len() {
        if haystack.get(pos) == Some(&first)
            && haystack.get(pos..pos.saturating_add(needle.len())) == Some(needle)
        {
            out.extend_from_slice(replacement);
            pos = pos.saturating_add(needle.len());
        } else if let Some(&byte) = haystack.get(pos) {
            out.push(byte);
            pos = pos.saturating_add(1);
        } else {
            break;
        }
    }
    out
}

fn trim_trailing_partial_pattern(buf: &mut Vec<u8>, patterns: &[Zeroizing<String>]) {
    let mut max_partial = 0usize;
    for pattern in patterns {
        let pat_bytes = pattern.as_bytes();
        let max_prefix = pat_bytes.len().saturating_sub(1).min(buf.len());
        for prefix_len in (1..=max_prefix).rev() {
            if let Some(prefix) = pat_bytes.get(..prefix_len) {
                if buf.ends_with(prefix) {
                    max_partial = max_partial.max(prefix_len);
                    break;
                }
            }
        }
    }
    if max_partial > 0 {
        let new_len = buf.len().saturating_sub(max_partial);
        buf.truncate(new_len);
    }
}

#[cfg(test)]
mod tests {
    use oms_security_runtime::{ProtectedSecret, StreamingLiteralRedactor};

    use super::{MAX_AUTH_RESPONSE_BYTES, scrub_http_error_body};

    #[test]
    fn scrub_http_error_body_handles_json_slash_escapes_and_oversized_boundary_splits() {
        let refresh = "1//0gJSON_SLASH_SECRET_TOKEN";
        let json_body = br#"{"error_description":"rejected 1\/\/0gJSON_SLASH_SECRET_TOKEN"}"#;
        let scrubbed_json = scrub_http_error_body(json_body, &[refresh], None);
        assert!(
            !scrubbed_json.contains("JSON_SLASH_SECRET_TOKEN")
                && !scrubbed_json.contains("1\\/\\/"),
            "JSON slash-escaped secret must be scrubbed: {scrubbed_json}"
        );

        let custom_secret = "OVERSIZED_BOUNDARY_SESSION_SECRET";
        let redactor = StreamingLiteralRedactor::with_default_limit(vec![ProtectedSecret::new(
            "oversized",
            custom_secret,
            b"[REDACTED]".to_vec(),
        )])
        .expect("redactor");

        // Pad an oversized body (> MAX_AUTH_RESPONSE_BYTES) so a redactor secret straddles
        // MAX_AUTH_RESPONSE_BYTES cleanly.
        let mut oversized = Vec::with_capacity(MAX_AUTH_RESPONSE_BYTES + custom_secret.len());
        let unit = b"1//0gJSON_SLASH_SECRET_TOKEN";
        while oversized.len() + unit.len() <= MAX_AUTH_RESPONSE_BYTES - 12 {
            oversized.extend_from_slice(unit);
        }
        while oversized.len() < MAX_AUTH_RESPONSE_BYTES - 12 {
            oversized.push(b' ');
        }
        let split_pad = MAX_AUTH_RESPONSE_BYTES.saturating_sub(oversized.len());
        oversized.extend_from_slice(custom_secret.as_bytes());
        assert!(oversized.len() > MAX_AUTH_RESPONSE_BYTES);
        assert!(split_pad > 0 && split_pad < custom_secret.len());

        let scrubbed_oversized = scrub_http_error_body(&oversized, &[refresh], Some(&redactor));
        assert!(
            !scrubbed_oversized.contains("OVERSIZED_BOUNDARY"),
            "partial secret split at MAX_AUTH_RESPONSE_BYTES must not leak: {scrubbed_oversized}"
        );
        assert!(
            !scrubbed_oversized.contains("JSON_SLASH_SECRET_TOKEN"),
            "repeated literal secret must be scrubbed: {scrubbed_oversized}"
        );
        assert!(
            scrubbed_oversized.ends_with("..."),
            "oversized excerpt must indicate truncation: {scrubbed_oversized}"
        );

        // Also verify a literal-only secret (no redactor) split across MAX_AUTH_RESPONSE_BYTES is
        // trimmed before excerpting.
        let split_literal = "LITERAL_SPLIT_SECRET_BOUNDARY";
        let mut oversized_lit = Vec::with_capacity(MAX_AUTH_RESPONSE_BYTES + split_literal.len());
        while oversized_lit.len() + split_literal.len() <= MAX_AUTH_RESPONSE_BYTES - 10 {
            oversized_lit.extend_from_slice(split_literal.as_bytes());
        }
        while oversized_lit.len() < MAX_AUTH_RESPONSE_BYTES - 10 {
            oversized_lit.push(b' ');
        }
        oversized_lit.extend_from_slice(split_literal.as_bytes());
        let scrubbed_lit = scrub_http_error_body(&oversized_lit, &[split_literal], None);
        assert!(
            !scrubbed_lit.contains("LITERAL_SP") && !scrubbed_lit.contains("SPLIT_SECRET"),
            "partial literal secret split at MAX_AUTH_RESPONSE_BYTES must not leak: {scrubbed_lit}"
        );
        assert!(
            scrubbed_lit.ends_with("..."),
            "oversized literal excerpt must indicate truncation: {scrubbed_lit}"
        );
    }
}
