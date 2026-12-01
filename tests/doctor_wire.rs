//! Wire fixtures for the doctor's catalog and full rings.
//!
//! One fixture per design §3.1 acceptance: broken key (401), broken base_url
//! (404), quota (429), network down (DNS), plus the timeout and tool-call
//! probes. Breakpoint assertions are the point — each fixture must name the
//! link that broke.

use std::sync::Mutex;
use std::time::Duration;

use async_trait::async_trait;
use llm_trait::{
    CallMode, ChatMessage, ChatRequest, FailureClass, HttpClient, HttpResponse, LlmConfig,
    LlmError, RawAdapter, RawRequest,
};
use llm_unified::OpenAiProtocol;
use llm_unified::doctor::{DoctorOptions, DoctorTarget, ProbeLevel, RingStatus, run};
use wiremock::matchers::{body_string_contains, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn target(base_url: &str) -> DoctorTarget {
    DoctorTarget {
        config: LlmConfig {
            protocol: None,
            api_key: "sk-test".to_string(),
            model: "test-model".to_string(),
            base_url: base_url.to_string(),
            options: Default::default(),
        },
        key_source: "config file".to_string(),
    }
}

fn options(level: ProbeLevel, tool_call: bool, timeout: Duration) -> DoctorOptions {
    DoctorOptions {
        level,
        tool_call,
        timeout,
        http: None,
    }
}

fn ring<'a>(
    rings: &'a [llm_unified::doctor::RingReport],
    name: &str,
) -> &'a llm_unified::doctor::RingReport {
    rings
        .iter()
        .find(|r| r.name == name)
        .unwrap_or_else(|| panic!("no {name} ring in {rings:?}"))
}

fn models_response(ids: &[&str]) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(serde_json::json!({
        "object": "list",
        "data": ids.iter().map(|id| serde_json::json!({"id": id})).collect::<Vec<_>>(),
    }))
}

fn chat_text_response(content: &str) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(serde_json::json!({
        "id": "chatcmpl-test", "object": "chat.completion", "model": "test-model",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 1, "total_tokens": 13}
    }))
}

fn chat_tool_response() -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(serde_json::json!({
        "id": "chatcmpl-tool", "object": "chat.completion", "model": "test-model",
        "choices": [{"index": 0, "message": {
            "role": "assistant", "content": null,
            "tool_calls": [{"id": "call_1", "type": "function",
                "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]
        }, "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28}
    }))
}

// ── acceptance fixtures: each names its breakpoint ─────────────────────

#[tokio::test]
async fn broken_key_reports_the_401_breakpoint() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(401).set_body_string("Invalid API key"))
        .mount(&server)
        .await;

    let report = run(
        &target(&server.uri()),
        &options(ProbeLevel::Catalog, false, Duration::from_secs(5)),
    )
    .await;

    let catalog = ring(&report.rings, "catalog");
    assert_eq!(catalog.status, RingStatus::Fail);
    assert_eq!(catalog.breakpoint, Some(FailureClass::Auth));
    assert!(catalog.detail.contains("401"), "{}", catalog.detail);
    assert!(!report.ok());
    assert!(
        report.render().contains("breakpoint: 401/403 key rejected"),
        "{}",
        report.render()
    );
}

#[tokio::test]
async fn wrong_base_url_reports_the_404_breakpoint_on_the_chat_probe() {
    // A typo'd path: nothing serves under it, so the catalog probe cannot
    // apply (marked) and the chat probe is the one that names the break.
    let server = MockServer::start().await;
    let report = run(
        &target(&format!("{}/api/v9", server.uri())),
        &options(ProbeLevel::Full, false, Duration::from_secs(5)),
    )
    .await;

    let catalog = ring(&report.rings, "catalog");
    assert_eq!(catalog.status, RingStatus::Note, "{}", catalog.detail);
    let chat = ring(&report.rings, "chat");
    assert_eq!(chat.status, RingStatus::Fail, "{}", chat.detail);
    assert_eq!(chat.breakpoint, Some(FailureClass::NotFound));
    assert!(!report.ok());
}

#[tokio::test]
async fn quota_429_reports_the_rate_limit_breakpoint() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(429).set_body_string("Rate limit exceeded"))
        .mount(&server)
        .await;

    let report = run(
        &target(&server.uri()),
        &options(ProbeLevel::Catalog, false, Duration::from_secs(5)),
    )
    .await;

    let catalog = ring(&report.rings, "catalog");
    assert_eq!(catalog.status, RingStatus::Fail);
    assert_eq!(catalog.breakpoint, Some(FailureClass::RateLimited));
    assert!(!report.ok());
    assert!(
        report
            .render()
            .contains("breakpoint: 429 rate limited / quota"),
        "{}",
        report.render()
    );
}

// ── network-down fixtures ──────────────────────────────────────────────

/// A transport that fails exactly the way `ReqwestHttpClient` reports a
/// dead network — the string shape is pinned in llm-trait's classifier tests.
struct ScriptedHttp {
    requests: Mutex<Vec<RawRequest>>,
    reply: Result<u16, String>,
    body: String,
}

#[async_trait]
impl HttpClient for ScriptedHttp {
    async fn send(&self, request: &RawRequest) -> Result<HttpResponse, LlmError> {
        self.requests.lock().unwrap().push(request.clone());
        match &self.reply {
            Ok(status) => Ok(HttpResponse::from_text(*status, self.body.clone())),
            Err(message) => Err(LlmError::llm(message.clone())),
        }
    }
}

#[tokio::test]
async fn a_dead_network_reports_the_dns_breakpoint() {
    let http = ScriptedHttp {
        requests: Mutex::new(Vec::new()),
        reply: Err(
            "HTTP request failed: error sending request for url (http://offline.invalid/v1/models): \
             dns error: failed to lookup address information: Name or service not known"
                .to_string(),
        ),
        body: String::new(),
    };
    let mut opts = options(ProbeLevel::Catalog, false, Duration::from_secs(5));
    opts.http = Some(std::sync::Arc::new(http));

    let report = run(&target("http://offline.invalid/v1"), &opts).await;

    let catalog = ring(&report.rings, "catalog");
    assert_eq!(catalog.status, RingStatus::Fail);
    assert_eq!(catalog.breakpoint, Some(FailureClass::Dns));
    assert!(!report.ok());
}

#[tokio::test]
async fn a_refused_connection_reports_the_connect_breakpoint() {
    // Live fixture: a port bound and released — nobody answers.
    let probe = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = probe.local_addr().expect("addr");
    drop(probe);

    let report = run(
        &target(&format!("http://{addr}")),
        &options(ProbeLevel::Catalog, false, Duration::from_secs(5)),
    )
    .await;

    let catalog = ring(&report.rings, "catalog");
    assert_eq!(catalog.status, RingStatus::Fail);
    assert_eq!(catalog.breakpoint, Some(FailureClass::Connect));
}

#[tokio::test]
async fn a_hanging_endpoint_reports_the_timeout_breakpoint() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(models_response(&["test-model"]))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(chat_text_response("never").set_delay(Duration::from_secs(3)))
        .mount(&server)
        .await;

    let report = run(
        &target(&server.uri()),
        &options(ProbeLevel::Full, false, Duration::from_millis(400)),
    )
    .await;

    let chat = ring(&report.rings, "chat");
    assert_eq!(chat.status, RingStatus::Fail, "{}", chat.detail);
    assert_eq!(chat.breakpoint, Some(FailureClass::Timeout));
}

// ── the "marked, never failed" knife ───────────────────────────────────

#[tokio::test]
async fn an_endpoint_without_a_catalog_is_marked_not_failed() {
    let server = MockServer::start().await;
    // No /v1/models mock: the endpoint answers 404 there.
    let report = run(
        &target(&server.uri()),
        &options(ProbeLevel::Catalog, false, Duration::from_secs(5)),
    )
    .await;

    let catalog = ring(&report.rings, "catalog");
    assert_eq!(catalog.status, RingStatus::Note, "{}", catalog.detail);
    assert!(
        catalog.detail.contains("not supported"),
        "{}",
        catalog.detail
    );
    assert!(report.ok(), "a note must not fail the run");
}

// ── full ring: chat + tool-call smoke ──────────────────────────────────

#[tokio::test]
async fn the_chat_probe_answers_small_and_is_accounted() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(models_response(&["test-model"]))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(chat_text_response("ok"))
        .mount(&server)
        .await;

    let report = run(
        &target(&server.uri()),
        &options(ProbeLevel::Full, false, Duration::from_secs(5)),
    )
    .await;

    let chat = ring(&report.rings, "chat");
    assert_eq!(chat.status, RingStatus::Pass, "{}", chat.detail);
    assert!(chat.detail.contains("ok"), "{}", chat.detail);
    assert!(chat.detail.contains("12 in / 1 out"), "{}", chat.detail);
    assert_eq!(
        report.rings.len(),
        3,
        "no tool ring without the flag: {:?}",
        report.rings
    );
    assert!(report.ok());
}

#[tokio::test]
async fn tool_call_smoke_passes_when_the_model_calls_the_tool() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(models_response(&["test-model"]))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("get_weather"))
        .respond_with(chat_tool_response())
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(chat_text_response("ok"))
        .mount(&server)
        .await;

    let report = run(
        &target(&server.uri()),
        &options(ProbeLevel::Full, true, Duration::from_secs(5)),
    )
    .await;

    let chat = ring(&report.rings, "chat");
    assert_eq!(chat.status, RingStatus::Pass, "{}", chat.detail);
    let tool = ring(&report.rings, "tool-call");
    assert_eq!(tool.status, RingStatus::Pass, "{}", tool.detail);
    assert!(tool.detail.contains("get_weather"), "{}", tool.detail);
    assert!(report.ok());
}

#[tokio::test]
async fn tool_call_smoke_fails_when_the_model_answers_with_text() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(models_response(&["test-model"]))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("get_weather"))
        .respond_with(chat_text_response("It is sunny in Paris."))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(chat_text_response("ok"))
        .mount(&server)
        .await;

    let report = run(
        &target(&server.uri()),
        &options(ProbeLevel::Full, true, Duration::from_secs(5)),
    )
    .await;

    let tool = ring(&report.rings, "tool-call");
    assert_eq!(tool.status, RingStatus::Fail, "{}", tool.detail);
    assert!(tool.detail.contains("text instead"), "{}", tool.detail);
    assert!(!report.ok());
}

// ── anti-drift: the catalog request travels under the chat's auth ──────

#[tokio::test]
async fn the_catalog_probe_sends_the_same_auth_headers_as_the_chat_request() {
    let config = LlmConfig {
        protocol: None,
        api_key: "sk-drift".to_string(),
        model: "test-model".to_string(),
        base_url: "https://api.openai.com/v1".to_string(),
        options: Default::default(),
    };
    let recorder = std::sync::Arc::new(ScriptedHttp {
        requests: Mutex::new(Vec::new()),
        reply: Ok(200),
        body: "{\"data\": []}".to_string(),
    });
    let mut opts = options(ProbeLevel::Catalog, false, Duration::from_secs(5));
    opts.http = Some(recorder.clone());

    let target = DoctorTarget {
        config: config.clone(),
        key_source: "config file".to_string(),
    };
    run(&target, &opts).await;

    // What the production request would carry.
    let adapter = OpenAiProtocol::from_config(&config);
    let raw = adapter
        .build_request(
            &ChatRequest::new(vec![ChatMessage::user("hi")]),
            CallMode::Once,
        )
        .expect("build_request");

    // What the probe actually sent.
    let sent = &recorder.requests.lock().unwrap()[0];
    assert_eq!(sent.url, "https://api.openai.com/v1/models");
    assert_eq!(
        sent.headers.get("Authorization"),
        raw.headers.get("Authorization")
    );
    assert_eq!(
        sent.headers.get("Authorization").map(String::as_str),
        Some("Bearer sk-drift")
    );
}
