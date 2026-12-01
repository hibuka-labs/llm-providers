//! LLM layer unified error type.
//!
//! Defined in `llm-trait` so downstream runtimes can convert it into their own
//! error type via `From<LlmError>`. This keeps `llm-trait` lightweight — it does
//! not depend on any consumer crate.

/// LLM layer unified error type.
///
/// Covers configuration errors, API errors, general LLM errors,
/// and stream parsing errors. Designed to be converted into a
/// consumer's own error type by the runtime layer.
#[derive(Debug, Clone, thiserror::Error)]
pub enum LlmError {
    /// Configuration error (missing API key, invalid model name, etc.)
    #[error("Config error: {0}")]
    Config(String),

    /// API returned an error (with HTTP status code).
    #[error("API error {status}: {message}")]
    LlmApi { status: u16, message: String },

    /// General LLM error (network timeout, connection failure, etc.)
    #[error("LLM error: {0}")]
    Llm(String),

    /// Stream parsing error (SSE format issues, etc.)
    #[error("Stream error: {0}")]
    Stream(String),
}

impl LlmError {
    pub fn config(msg: impl Into<String>) -> Self {
        Self::Config(msg.into())
    }

    pub fn llm(msg: impl Into<String>) -> Self {
        Self::Llm(msg.into())
    }

    pub fn stream(msg: impl Into<String>) -> Self {
        Self::Stream(msg.into())
    }

    pub fn api(status: u16, message: impl Into<String>) -> Self {
        Self::LlmApi {
            status,
            message: message.into(),
        }
    }

    /// HTTP status code, if this error came from an API response.
    ///
    /// Useful for deciding whether to retry or how to surface the failure.
    pub fn status(&self) -> Option<u16> {
        match self {
            Self::LlmApi { status, .. } => Some(*status),
            _ => None,
        }
    }

    /// Which link in the chain broke (see [`FailureClass`]).
    ///
    /// One classifier serves two consumers: the provider-doctor's breakpoint
    /// report and the fallback chain's trigger policy. Text matching is the
    /// fallback for transport failures, which arrive as flat strings.
    pub fn failure_class(&self) -> FailureClass {
        match self {
            Self::Config(_) => FailureClass::Config,
            Self::Stream(_) => FailureClass::Stream,
            Self::LlmApi { status, message } => classify_status(*status, message),
            Self::Llm(message) => classify_text(message),
        }
    }
}

/// Failure taxonomy: which link in the chain broke.
///
/// Backs both the provider-doctor's breakpoint report (DNS / TLS / 401 / 404 /
/// 429-quota / timeout) and the fallback chain's trigger policy. Transport
/// failures collapse into flat strings by the time they reach a caller (see
/// [`crate::http_client`]), so text markers are load-bearing — they are pinned
/// against real error strings in the tests below.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailureClass {
    /// DNS lookup failed — the hostname does not resolve.
    Dns,
    /// TLS handshake or certificate failure.
    Tls,
    /// Connection-level failure (refused / reset / unreachable): the endpoint
    /// is down or blocked.
    Connect,
    /// The request timed out.
    Timeout,
    /// Credentials rejected (HTTP 401/403).
    Auth,
    /// Not found (HTTP 404) — wrong base_url path or model name.
    NotFound,
    /// Rate limited (HTTP 429, or the established "rate limit exceeded"
    /// wording for providers that lie about the status).
    RateLimited,
    /// Service-side failure (HTTP 5xx, including 529 overloaded).
    ServerSide,
    /// Request error (any other 4xx): the payload or config is wrong.
    BadRequest,
    /// Stream parse/read failure after the service answered.
    Stream,
    /// Configuration error raised before any wire traffic.
    Config,
    /// Unrecognized failure.
    Unknown,
}

impl FailureClass {
    /// Whether this class is a SERVICE-SIDE failure — the only family that
    /// hops the fallback chain. Request errors (4xx) never do: falling back
    /// would re-send the same bad request and mask the bug
    /// (design: notes/competitor-improve/B-llm-provider.md §3.2).
    pub fn is_service_side(self) -> bool {
        matches!(
            self,
            Self::Dns
                | Self::Tls
                | Self::Connect
                | Self::Timeout
                | Self::RateLimited
                | Self::ServerSide
        )
    }
}

/// The established rate-limit wording: an error body saying "rate limit
/// exceeded" is a true 429 even when the status is missing or lies
/// (shared-account providers return it under odd statuses).
fn is_rate_limit_text(lower: &str) -> bool {
    lower.contains("rate limit exceeded") || lower.contains("rate_limit_exceeded")
}

fn classify_status(status: u16, message: &str) -> FailureClass {
    if status == 429 || is_rate_limit_text(&message.to_lowercase()) {
        return FailureClass::RateLimited;
    }
    match status {
        401 | 403 => FailureClass::Auth,
        404 => FailureClass::NotFound,
        400..=499 => FailureClass::BadRequest,
        500..=599 => FailureClass::ServerSide,
        _ => FailureClass::Unknown,
    }
}

/// Text-marker classification for transport failures (flat strings) and
/// in-stream error objects. Most specific markers first.
fn classify_text(message: &str) -> FailureClass {
    let lower = message.to_lowercase();
    if is_rate_limit_text(&lower) {
        return FailureClass::RateLimited;
    }
    if lower.contains("timed out")
        || lower.contains("timeout")
        || lower.contains("deadline exceeded")
    {
        return FailureClass::Timeout;
    }
    if lower.contains("dns error")
        || lower.contains("failed to lookup")
        || lower.contains("name or service not known")
        || lower.contains("no such host")
        || lower.contains("nodename nor servname")
    {
        return FailureClass::Dns;
    }
    if lower.contains("certificate") || lower.contains("handshake") || lower.contains("tls") {
        return FailureClass::Tls;
    }
    if lower.contains("connection refused")
        || lower.contains("connection reset")
        || lower.contains("connect error")
        || lower.contains("network is unreachable")
        || lower.contains("no route to host")
        || lower.contains("host is unreachable")
    {
        return FailureClass::Connect;
    }
    if lower.contains("overloaded") || lower.contains("service unavailable") {
        return FailureClass::ServerSide;
    }
    FailureClass::Unknown
}

// Convenience From impls for common error types.

impl From<serde_json::Error> for LlmError {
    fn from(e: serde_json::Error) -> Self {
        LlmError::Llm(format!("JSON error: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_config() {
        let err = LlmError::config("missing key");
        assert_eq!(err.to_string(), "Config error: missing key");
    }

    #[test]
    fn display_api() {
        let err = LlmError::api(401, "unauthorized");
        assert_eq!(err.to_string(), "API error 401: unauthorized");
        assert_eq!(err.status(), Some(401));
    }

    #[test]
    fn status_is_none_for_non_api_errors() {
        assert_eq!(LlmError::config("missing key").status(), None);
        assert_eq!(LlmError::llm("timeout").status(), None);
        assert_eq!(LlmError::stream("bad SSE").status(), None);
    }

    #[test]
    fn display_llm() {
        let err = LlmError::llm("timeout");
        assert_eq!(err.to_string(), "LLM error: timeout");
    }

    #[test]
    fn display_stream() {
        let err = LlmError::stream("bad SSE");
        assert_eq!(err.to_string(), "Stream error: bad SSE");
    }

    #[test]
    fn from_serde_json_error() {
        let json_err = serde_json::from_str::<serde_json::Value>("bad").unwrap_err();
        let llm_err: LlmError = json_err.into();
        assert!(llm_err.to_string().contains("JSON error"));
    }

    #[test]
    fn is_clone() {
        let err = LlmError::llm("test");
        let cloned = err.clone();
        assert_eq!(err.to_string(), cloned.to_string());
    }

    // ── failure_class: status sweep (field → effect) ─────────────────────

    #[test]
    fn status_sweep_maps_each_code_to_its_class() {
        for (status, want) in [
            (401, FailureClass::Auth),
            (403, FailureClass::Auth),
            (404, FailureClass::NotFound),
            (429, FailureClass::RateLimited),
            (500, FailureClass::ServerSide),
            (503, FailureClass::ServerSide),
            (529, FailureClass::ServerSide),
            (400, FailureClass::BadRequest),
            (422, FailureClass::BadRequest),
        ] {
            let err = LlmError::api(status, "body");
            assert_eq!(err.failure_class(), want, "status {status}");
        }
    }

    #[test]
    fn rate_limit_text_is_a_true_429_even_when_the_status_lies() {
        // The established heuristic: "rate limit exceeded" = true 429.
        for status in [200, 500, 503] {
            let err = LlmError::api(status, "Rate limit exceeded for this key");
            assert_eq!(
                err.failure_class(),
                FailureClass::RateLimited,
                "status {status}"
            );
        }
        // And without any status at all (in-stream errors flatten to Llm).
        let err = LlmError::llm("rate_limit_exceeded: slow down");
        assert_eq!(err.failure_class(), FailureClass::RateLimited);
    }

    #[test]
    fn rate_limit_text_requires_the_exact_judgment_phrase() {
        // Negative probes: "limit"/"exceeded" alone must NOT read as a 429 —
        // the phrase is the judgment, not its parts.
        for msg in [
            "context length exceeded",
            "max tokens exceeded",
            "rate limit reached, retry in 30s",
            "invalid request: rate field unknown",
        ] {
            assert_ne!(
                LlmError::llm(msg).failure_class(),
                FailureClass::RateLimited,
                "false 429 from: {msg}"
            );
        }
    }

    // ── failure_class: transport text markers (pinned real strings) ──────

    #[test]
    fn transport_text_markers_pin_the_real_error_strings() {
        for (msg, want) in [
            (
                "HTTP request failed: error sending request for url (http://x.invalid/v1): \
                 dns error: failed to lookup address information: Name or service not known",
                FailureClass::Dns,
            ),
            (
                "HTTP request failed: error sending request for url (https://x/v1): \
                 invalid peer certificate: UnknownIssuer",
                FailureClass::Tls,
            ),
            (
                "HTTP request failed: error sending request for url (http://x/v1): \
                 error performing tls handshake",
                FailureClass::Tls,
            ),
            (
                "HTTP request failed: error sending request for url (http://127.0.0.1:1/v1): \
                 tcp connect error: Connection refused",
                FailureClass::Connect,
            ),
            (
                "HTTP request failed: error sending request for url (http://x/v1): \
                 operation timed out",
                FailureClass::Timeout,
            ),
            (
                "HTTP request failed: request timed out",
                FailureClass::Timeout,
            ),
            (
                "overloaded_error: The model is overloaded. Try again later.",
                FailureClass::ServerSide,
            ),
        ] {
            assert_eq!(LlmError::llm(msg).failure_class(), want, "msg: {msg}");
        }
    }

    #[test]
    fn config_stream_and_unrecognized_stay_their_own_classes() {
        assert_eq!(
            LlmError::config("missing key").failure_class(),
            FailureClass::Config
        );
        assert_eq!(
            LlmError::stream("bad SSE").failure_class(),
            FailureClass::Stream
        );
        assert_eq!(
            LlmError::llm("something odd").failure_class(),
            FailureClass::Unknown
        );
    }

    // ── is_service_side: the fallback trigger knife ──────────────────────

    #[test]
    fn service_side_covers_exactly_the_trigger_family() {
        for class in [
            FailureClass::Dns,
            FailureClass::Tls,
            FailureClass::Connect,
            FailureClass::Timeout,
            FailureClass::RateLimited,
            FailureClass::ServerSide,
        ] {
            assert!(class.is_service_side(), "{class:?} should trigger fallback");
        }
    }

    #[test]
    fn request_errors_never_trigger_fallback() {
        // Negative probes for the narrowing knife: falling back on a request
        // error would mask the parameter bug behind it.
        for class in [
            FailureClass::Auth,
            FailureClass::NotFound,
            FailureClass::BadRequest,
            FailureClass::Stream,
            FailureClass::Config,
            FailureClass::Unknown,
        ] {
            assert!(
                !class.is_service_side(),
                "{class:?} must not trigger fallback"
            );
        }
    }
}
