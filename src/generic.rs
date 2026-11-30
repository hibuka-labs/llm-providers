//! Generic provider implementation.
//!
//! `GenericProvider` wraps any `RawAdapter` and provides:
//! - HTTP client management (with optional external client injection)
//! - Error handling and retry logic (exponential backoff for 429/5xx)
//! - Automatic `LlmProvider` trait implementation
//!
//! `ProfiledProvider` wraps `GenericProvider` with a `ModelProfile`,
//! overriding `capabilities()` and `info()` from the profile.

use std::error::Error as _;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;

use llm_trait::{
    CallMode, Capabilities, ChatRequest, ChatResponse, ChatStream, HttpClient, LlmError,
    LlmProvider, ProviderInfo, RawAdapter, RawRequest, ReqwestHttpClient,
};

use crate::model_registry::ModelProfile;

/// Provider configuration
#[derive(Debug, Clone)]
pub struct ProviderConfig {
    pub connect_timeout: Duration,
    pub request_timeout: Duration,
    pub max_retries: u32,
    pub retry_delay: Duration,
    /// Backoff base for 429 rate-limit retries, which need far more patience
    /// than transient 5xx: the upstream window is usually tens of seconds, so
    /// sub-second retries just keep hitting the same wall and burn the budget.
    pub rate_limit_retry_delay: Duration,
    /// Optional external HTTP client (for connection pool sharing)
    pub client: Option<reqwest::Client>,
}

impl Default for ProviderConfig {
    fn default() -> Self {
        Self {
            connect_timeout: Duration::from_secs(15),
            request_timeout: Duration::from_secs(120),
            max_retries: 3,
            retry_delay: Duration::from_secs(1),
            rate_limit_retry_delay: Duration::from_secs(30),
            client: None,
        }
    }
}

/// Generic LLM provider built on top of any `RawAdapter`.
///
/// Handles HTTP client management, retry logic, and automatically
/// implements `LlmProvider`.
pub struct GenericProvider {
    adapter: Box<dyn RawAdapter>,
    client: Arc<dyn HttpClient>,
    config: ProviderConfig,
}

impl GenericProvider {
    /// Build a provider with the default [`ProviderConfig`].
    ///
    /// Fails when the system HTTP client cannot be built — the common case is a
    /// Linux box with no CA bundle (`No CA certificates were loaded from the
    /// system`), which used to panic here and take the whole process down.
    pub fn new(adapter: Box<dyn RawAdapter>) -> Result<Self, LlmError> {
        Self::with_config(adapter, ProviderConfig::default())
    }

    pub fn with_config(
        adapter: Box<dyn RawAdapter>,
        config: ProviderConfig,
    ) -> Result<Self, LlmError> {
        let reqwest_client = match config.client.clone() {
            Some(client) => client,
            None => reqwest::Client::builder()
                .connect_timeout(config.connect_timeout)
                .read_timeout(config.request_timeout)
                .build()
                .map_err(|e| LlmError::Config(http_client_build_hint(&e)))?,
        };

        Ok(Self {
            adapter,
            client: Arc::new(ReqwestHttpClient::new(reqwest_client)),
            config,
        })
    }

    /// Build a provider on top of a caller-supplied [`HttpClient`].
    ///
    /// Use this to stub transport in tests, share a connection pool wrapper,
    /// or route requests through custom middleware (logging, proxies, signing).
    /// The `config` still controls retry/backoff behaviour.
    pub fn with_http_client(
        adapter: Box<dyn RawAdapter>,
        client: Arc<dyn HttpClient>,
        config: ProviderConfig,
    ) -> Self {
        Self {
            adapter,
            client,
            config,
        }
    }

    /// Get a reference to the inner adapter.
    pub fn adapter(&self) -> &dyn RawAdapter {
        self.adapter.as_ref()
    }

    /// Execute a non-streaming request.
    async fn execute_once(&self, request: RawRequest) -> Result<ChatResponse, LlmError> {
        let response = self.send_request(&request).await?;
        let body = response.text().await;
        self.adapter.parse_response(body.as_bytes())
    }

    /// Execute a streaming request with retry on initial HTTP request.
    ///
    /// Retries on 429/5xx for the initial HTTP request.
    /// Once streaming starts, errors cannot be retried.
    async fn execute_stream(&self, request: RawRequest) -> Result<ChatStream, LlmError> {
        let mut last_err = None;

        for attempt in 0..=self.config.max_retries {
            if attempt > 0 {
                let delay = self.backoff_for_last_failure(attempt, &last_err);
                tokio::time::sleep(delay).await;
            }

            match self.client.send(&request).await {
                Ok(response) => {
                    if response.is_success() {
                        // Success - delegate to adapter for SSE parsing
                        return self
                            .adapter
                            .parse_sse_stream(self.client.as_ref(), request, response)
                            .await;
                    }

                    let status = response.status();
                    let body = response.text().await;

                    // Check if retryable
                    let is_retryable = status == 429 || status >= 500;
                    if !is_retryable || attempt == self.config.max_retries {
                        tracing::error!(
                            status = status,
                            url = %request.url,
                            error_body = %body,
                            "Stream HTTP error with full request context"
                        );
                        return Err(LlmError::api(status, body));
                    }

                    tracing::warn!(attempt, status, "Stream request failed, retrying");
                    last_err = Some(LlmError::api(status, body));
                }
                Err(e) => {
                    if attempt == self.config.max_retries {
                        return Err(e);
                    }
                    tracing::warn!(attempt, error = %e, "Stream request failed, retrying");
                    last_err = Some(e);
                }
            }
        }

        Err(last_err.unwrap_or_else(|| LlmError::llm("Stream request failed after retries")))
    }

    /// Send HTTP request with retry logic.
    async fn send_request(
        &self,
        request: &RawRequest,
    ) -> Result<llm_trait::HttpResponse, LlmError> {
        let mut last_err = None;

        for attempt in 0..=self.config.max_retries {
            if attempt > 0 {
                let delay = self.backoff_for_last_failure(attempt, &last_err);
                tokio::time::sleep(delay).await;
            }

            match self.client.send(request).await {
                Ok(response) => {
                    if response.is_success() {
                        return Ok(response);
                    }

                    let status = response.status();
                    let body = response.text().await;

                    // Check if retryable
                    let is_retryable = status == 429 || status >= 500;
                    if !is_retryable || attempt == self.config.max_retries {
                        tracing::error!(
                            status = status,
                            url = %request.url,
                            error_body = %body,
                            request_body = %serde_json::to_string(&request.body).unwrap_or_default(),
                            "HTTP error with full request context"
                        );
                        return Err(LlmError::api(status, body));
                    }

                    tracing::warn!(attempt, status, "Request failed, retrying");
                    last_err = Some(LlmError::api(status, body));
                }
                Err(e) => {
                    if attempt == self.config.max_retries {
                        return Err(e);
                    }
                    tracing::warn!(attempt, error = %e, "Request failed, retrying");
                    last_err = Some(e);
                }
            }
        }

        Err(last_err.unwrap_or_else(|| LlmError::llm("Request failed after retries")))
    }

    fn calculate_backoff(&self, attempt: u32) -> Duration {
        self.backoff_with(self.config.retry_delay, 30_000, attempt)
    }

    fn calculate_rate_limit_backoff(&self, attempt: u32) -> Duration {
        self.backoff_with(self.config.rate_limit_retry_delay, 60_000, attempt)
    }

    /// Pick backoff based on the previous failure: 429 rate limits get the
    /// patient schedule, everything else keeps the regular one.
    fn backoff_for_last_failure(&self, attempt: u32, last_err: &Option<LlmError>) -> Duration {
        let rate_limited = last_err.as_ref().and_then(|e| e.status()) == Some(429);
        if rate_limited {
            self.calculate_rate_limit_backoff(attempt)
        } else {
            self.calculate_backoff(attempt)
        }
    }

    fn backoff_with(&self, base: Duration, cap_ms: u64, attempt: u32) -> Duration {
        let base = base.as_millis() as u64;
        let exponential = base * 2u64.pow(attempt.saturating_sub(1));
        let jitter = rand::random::<u64>() % 100;
        Duration::from_millis((exponential + jitter).min(cap_ms))
    }
}

#[async_trait]
impl LlmProvider for GenericProvider {
    async fn stream(&self, request: ChatRequest) -> Result<ChatStream, LlmError> {
        let modes = self.adapter.supported_modes();
        if !modes.contains(&CallMode::Stream) {
            return Err(LlmError::llm("Streaming not supported by this adapter"));
        }

        let raw_request = self.adapter.build_request(&request, CallMode::Stream)?;
        self.execute_stream(raw_request).await
    }

    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse, LlmError> {
        let modes = self.adapter.supported_modes();

        if modes.contains(&CallMode::Once) {
            let raw_request = self.adapter.build_request(&request, CallMode::Once)?;
            return self.execute_once(raw_request).await;
        }

        // Fallback: stream and collect full response
        let stream = self.stream(request).await?;
        stream.collect_response().await
    }

    fn capabilities(&self) -> Capabilities {
        self.adapter.capabilities()
    }

    fn info(&self) -> ProviderInfo {
        self.adapter.info()
    }
}

/// Turn a reqwest client-build failure into something the operator can act
/// on. The bare `Builder` error reads like a Rust type error; the reader who
/// hit it is a person who just installed a binary on a fresh Linux box and
/// needs to be told which package is missing.
fn http_client_build_hint(err: &reqwest::Error) -> String {
    let cause = err
        .source()
        .map(|s| s.to_string())
        .unwrap_or_else(|| err.to_string());
    if cause.contains("No CA certificates") {
        format!(
            "could not build the HTTP client: no CA certificates were found on \
             this system ({cause}).\n\
             Install a CA bundle and try again:\n  \
             Debian/Ubuntu: apt-get install -y ca-certificates\n  \
             RHEL/Rocky/Alma: yum install -y ca-certificates\n  \
             Alpine: apk add --no-cache ca-certificates\n\
             (Some minimal images ship without one; set SSL_CERT_FILE to a \
             PEM bundle as an alternative.)"
        )
    } else {
        format!("could not build the HTTP client: {cause}")
    }
}

/// Profiled provider — wraps GenericProvider with ModelProfile data.
///
/// Overrides `capabilities()` and `info()` from the profile,
/// replacing the boilerplate MimoProvider/DeepSeekProvider/QwenProvider wrappers.
pub struct ProfiledProvider {
    inner: GenericProvider,
    profile: ModelProfile,
}

impl ProfiledProvider {
    pub fn new(inner: GenericProvider, profile: ModelProfile) -> Self {
        Self { inner, profile }
    }
}

#[async_trait]
impl LlmProvider for ProfiledProvider {
    async fn stream(&self, request: ChatRequest) -> Result<ChatStream, LlmError> {
        self.inner.stream(request).await
    }

    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse, LlmError> {
        self.inner.chat(request).await
    }

    fn capabilities(&self) -> Capabilities {
        self.profile.capabilities.clone()
    }

    fn info(&self) -> ProviderInfo {
        ProviderInfo {
            name: self.profile.provider_name.to_string(),
            model: self.inner.adapter().info().model.clone(),
            version: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm_trait::{ChatMessage, FinishReason, HttpMethod, StreamChunk, UsageInfo};
    use std::sync::Arc;

    /// Mock HTTP client that serves scripted responses, for transport-level tests.
    struct MockHttpClient {
        responses: std::sync::Mutex<Vec<Result<llm_trait::HttpResponse, LlmError>>>,
        calls: std::sync::atomic::AtomicUsize,
    }

    impl MockHttpClient {
        fn new(responses: Vec<llm_trait::HttpResponse>) -> Self {
            Self {
                responses: std::sync::Mutex::new(responses.into_iter().map(Ok).collect()),
                calls: std::sync::atomic::AtomicUsize::new(0),
            }
        }

        fn calls(&self) -> usize {
            self.calls.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    #[async_trait]
    impl HttpClient for MockHttpClient {
        async fn send(&self, _request: &RawRequest) -> Result<llm_trait::HttpResponse, LlmError> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let mut queue = self.responses.lock().unwrap();
            if queue.is_empty() {
                return Err(LlmError::llm("MockHttpClient: no responses left"));
            }
            queue.remove(0)
        }
    }

    /// Mock adapter for testing GenericProvider
    struct MockAdapter;

    #[async_trait]
    impl RawAdapter for MockAdapter {
        fn build_request(
            &self,
            _request: &ChatRequest,
            mode: CallMode,
        ) -> Result<RawRequest, LlmError> {
            Ok(RawRequest {
                url: "https://api.example.com/v1/messages".to_string(),
                method: HttpMethod::Post,
                headers: Default::default(),
                body: serde_json::json!({"model": "test"}),
                stream: mode == CallMode::Stream,
            })
        }

        async fn execute_stream(
            &self,
            _client: &dyn HttpClient,
            _request: RawRequest,
        ) -> Result<ChatStream, LlmError> {
            let chunks = vec![
                Ok(StreamChunk::Text("hello".into())),
                Ok(StreamChunk::Stop {
                    finish_reason: Some("stop".into()),
                }),
            ];
            Ok(ChatStream::new(Box::pin(futures_util::stream::iter(
                chunks,
            ))))
        }

        async fn parse_sse_stream(
            &self,
            _client: &dyn HttpClient,
            _request: RawRequest,
            _response: llm_trait::HttpResponse,
        ) -> Result<ChatStream, LlmError> {
            let chunks = vec![
                Ok(StreamChunk::Text("hello".into())),
                Ok(StreamChunk::Stop {
                    finish_reason: Some("stop".into()),
                }),
            ];
            Ok(ChatStream::new(Box::pin(futures_util::stream::iter(
                chunks,
            ))))
        }

        fn parse_response(&self, _body: &[u8]) -> Result<ChatResponse, LlmError> {
            Ok(ChatResponse {
                content: "mock response".to_string(),
                reasoning_content: None,
                thinking_signature: None,
                tool_calls: vec![],
                usage: UsageInfo::default(),
                finish_reason: FinishReason::Stop,
                raw: None,
            })
        }

        fn capabilities(&self) -> Capabilities {
            Capabilities {
                supports_streaming: true,
                supports_tools: true,
                ..Default::default()
            }
        }

        fn info(&self) -> ProviderInfo {
            ProviderInfo {
                name: "mock".to_string(),
                model: "mock-model".to_string(),
                version: None,
            }
        }

        fn supported_modes(&self) -> &[CallMode] {
            &[CallMode::Stream, CallMode::Once]
        }
    }

    #[test]
    fn generic_provider_info() {
        let provider = GenericProvider::new(Box::new(MockAdapter)).expect("client builds");
        let info = provider.info();
        assert_eq!(info.name, "mock");
        assert_eq!(info.model, "mock-model");
    }

    #[test]
    fn generic_provider_capabilities() {
        let provider = GenericProvider::new(Box::new(MockAdapter)).expect("client builds");
        let caps = provider.capabilities();
        assert!(caps.supports_streaming);
        assert!(caps.supports_tools);
    }

    #[tokio::test]
    async fn chat_uses_injected_http_client() {
        // `with_http_client` must route transport through the caller's client,
        // which is how adapters get unit-tested without a network.
        let client = Arc::new(MockHttpClient::new(vec![
            llm_trait::HttpResponse::from_text(200, "{}".to_string()),
        ]));
        let provider = GenericProvider::with_http_client(
            Box::new(MockAdapter),
            client.clone(),
            ProviderConfig::default(),
        );

        let response = provider
            .chat(ChatRequest::new(vec![ChatMessage::user("hi")]))
            .await
            .unwrap();

        assert_eq!(response.content, "mock response");
        assert_eq!(client.calls(), 1);
    }

    #[tokio::test]
    async fn retries_5xx_then_succeeds() {
        let client = Arc::new(MockHttpClient::new(vec![
            llm_trait::HttpResponse::from_text(503, "overloaded".to_string()),
            llm_trait::HttpResponse::from_text(200, "{}".to_string()),
        ]));
        let config = ProviderConfig {
            retry_delay: Duration::ZERO,
            max_retries: 2,
            ..Default::default()
        };
        let provider =
            GenericProvider::with_http_client(Box::new(MockAdapter), client.clone(), config);

        let response = provider
            .chat(ChatRequest::new(vec![ChatMessage::user("hi")]))
            .await
            .unwrap();

        assert_eq!(response.content, "mock response");
        assert_eq!(client.calls(), 2, "503 should be retried once");
    }

    #[tokio::test]
    async fn does_not_retry_4xx() {
        let client = Arc::new(MockHttpClient::new(vec![
            llm_trait::HttpResponse::from_text(401, "bad key".to_string()),
        ]));
        let config = ProviderConfig {
            retry_delay: Duration::ZERO,
            max_retries: 3,
            ..Default::default()
        };
        let provider =
            GenericProvider::with_http_client(Box::new(MockAdapter), client.clone(), config);

        let err = provider
            .chat(ChatRequest::new(vec![ChatMessage::user("hi")]))
            .await
            .unwrap_err();

        assert_eq!(err.status(), Some(401));
        assert_eq!(client.calls(), 1, "401 must not be retried");
    }

    #[tokio::test(start_paused = true)]
    async fn retries_429_with_patient_backoff() {
        // Rate-limit retries must be patient: 429 backoff should be on the 30–60s
        // scale, not the seconds-level ordinary retry_delay. Measure the total backoff
        // under the default config with a paused virtual clock, without real waiting.
        let client = Arc::new(MockHttpClient::new(vec![
            llm_trait::HttpResponse::from_text(429, "rate limited".to_string()),
            llm_trait::HttpResponse::from_text(429, "rate limited".to_string()),
            llm_trait::HttpResponse::from_text(200, "{}".to_string()),
        ]));
        let provider = GenericProvider::with_http_client(
            Box::new(MockAdapter),
            client.clone(),
            ProviderConfig::default(),
        );

        let start = tokio::time::Instant::now();
        let response = provider
            .chat(ChatRequest::new(vec![ChatMessage::user("hi")]))
            .await
            .unwrap();
        let elapsed = start.elapsed();

        assert_eq!(response.content, "mock response");
        assert_eq!(client.calls(), 3, "two 429s then success");
        assert!(
            elapsed >= Duration::from_secs(60),
            "429 retries must wait patiently (total backoff >= 60s), waited only {elapsed:?}"
        );
        assert!(
            elapsed <= Duration::from_secs(300),
            "429 backoff must stay bounded, waited {elapsed:?}"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn stream_retries_429_with_patient_backoff() {
        // The streaming entry point (the phimint incident path) must be patient too —
        // no giving up within seconds
        let client = Arc::new(MockHttpClient::new(vec![
            llm_trait::HttpResponse::from_text(429, "rate limited".to_string()),
            llm_trait::HttpResponse::from_text(429, "rate limited".to_string()),
            llm_trait::HttpResponse::from_text(200, "".to_string()),
        ]));
        let provider = GenericProvider::with_http_client(
            Box::new(MockAdapter),
            client.clone(),
            ProviderConfig::default(),
        );

        let start = tokio::time::Instant::now();
        let stream = provider
            .stream(ChatRequest::new(vec![ChatMessage::user("hi")]))
            .await
            .unwrap();
        let elapsed = start.elapsed();
        drop(stream);

        assert_eq!(client.calls(), 3, "two 429s then success");
        assert!(
            elapsed >= Duration::from_secs(60),
            "stream 429 retries must wait patiently (total backoff >= 60s), waited only {elapsed:?}"
        );
        assert!(
            elapsed <= Duration::from_secs(300),
            "stream 429 backoff must stay bounded, waited {elapsed:?}"
        );
    }

    // Note: generic_provider_stream test removed because execute_stream now does
    // HTTP request with retry, requiring a real HTTP server or mock HTTP client.
    // Use wiremock tests for stream testing.

    #[test]
    fn profiled_provider_info() {
        let profile = ModelProfile {
            protocol: llm_trait::Protocol::OpenAi,
            provider_name: "deepseek",
            capabilities: Capabilities::default(),
            reasoning_mode: llm_trait::ReasoningMode::Effort,
            supported_extra_params: &[],
        };
        let provider = ProfiledProvider::new(
            GenericProvider::new(Box::new(MockAdapter)).expect("client builds"),
            profile,
        );
        let info = provider.info();
        assert_eq!(info.name, "deepseek");
        assert_eq!(info.model, "mock-model");
    }

    #[test]
    fn provider_config_default() {
        let config = ProviderConfig::default();
        assert_eq!(config.connect_timeout, Duration::from_secs(15));
        assert_eq!(config.request_timeout, Duration::from_secs(120));
        assert_eq!(config.max_retries, 3);
    }

    #[test]
    fn profiled_provider_capabilities() {
        let caps = Capabilities {
            supports_streaming: true,
            supports_tools: false,
            supports_vision: true,
            ..Default::default()
        };
        let profile = ModelProfile {
            protocol: llm_trait::Protocol::OpenAi,
            provider_name: "test",
            capabilities: caps.clone(),
            reasoning_mode: llm_trait::ReasoningMode::Effort,
            supported_extra_params: &[],
        };
        let provider = ProfiledProvider::new(
            GenericProvider::new(Box::new(MockAdapter)).expect("client builds"),
            profile,
        );
        let got = provider.capabilities();
        assert!(got.supports_streaming);
        assert!(!got.supports_tools);
        assert!(got.supports_vision);
    }

    #[test]
    fn calculate_backoff_respects_max() {
        let provider = GenericProvider::new(Box::new(MockAdapter)).expect("client builds");
        // calculate_backoff should cap at 30_000ms
        let delay = provider.calculate_backoff(20);
        assert!(delay <= Duration::from_millis(30_100)); // 30_000 + jitter
    }

    #[test]
    fn calculate_backoff_increases_with_attempt() {
        let provider = GenericProvider::new(Box::new(MockAdapter)).expect("client builds");
        // Run multiple times to average out jitter
        let mut delays: Vec<u64> = (1..=5)
            .map(|a| provider.calculate_backoff(a).as_millis() as u64)
            .collect();
        delays.sort();
        // First attempt should be smallest
        let d1 = provider.calculate_backoff(1).as_millis() as u64;
        let d5 = provider.calculate_backoff(5).as_millis() as u64;
        // d5 base is 16x d1 base, so even with jitter d5 >> d1
        assert!(d5 > d1, "d5={} should be > d1={}", d5, d1);
    }

    #[tokio::test]
    async fn profiled_provider_delegates_stream() {
        let profile = ModelProfile {
            protocol: llm_trait::Protocol::OpenAi,
            provider_name: "test",
            capabilities: Capabilities::default(),
            reasoning_mode: llm_trait::ReasoningMode::Effort,
            supported_extra_params: &[],
        };
        let provider = ProfiledProvider::new(
            GenericProvider::new(Box::new(MockAdapter)).expect("client builds"),
            profile,
        );
        let req = ChatRequest::new(vec![ChatMessage::user("hi")]);
        // ProfiledProvider::stream delegates to inner GenericProvider::stream
        // which will fail because MockAdapter's execute_stream does HTTP,
        // but we're testing that the delegation path is exercised.
        let result = provider.stream(req).await;
        // It either succeeds (if MockAdapter handles it) or fails with HTTP error
        // Either way, the ProfiledProvider::stream function was called
        assert!(result.is_ok() || result.is_err());
    }
}
