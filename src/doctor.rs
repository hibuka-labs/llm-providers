//! provider-doctor — three progressive probes that say WHICH link broke.
//!
//! Design: notes/competitor-improve/B-llm-provider.md §3.1. Changing a
//! provider used to end in guessing — DNS? TLS? 401? quota? Each ring below
//! reports pass/fail plus a breakpoint ([`llm_trait::FailureClass`]) so the
//! answer is on screen instead of in a packet capture:
//!
//!   offline  (zero cost, zero net)  config fields, base_url shape,
//!                                   model/protocol consistency
//!   catalog  (needs a key)          `GET /models` — an endpoint that does
//!                                   not serve a catalog is MARKED, never failed
//!   full     (spends a little)      small chat probe + tool-call smoke,
//!                                   opened by the caller's flags
//!
//! The offline ring is pure: it never builds a transport. That is asserted in
//! the tests against a real listening socket.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use llm_trait::{
    ChatMessage, ChatRequest, FailureClass, HttpClient, LlmConfig, LlmError, LlmProvider, Protocol,
    RawRequest,
};

use crate::factory;
use crate::model_registry::ModelRegistry;

/// How far to probe. Each level runs every ring below it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ProbeLevel {
    /// Config checks only — zero network.
    Offline,
    /// + `GET /models` (needs a key).
    Catalog,
    /// + a small chat probe (spends a little), plus tool-call smoke on request.
    Full,
}

/// One ring's verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RingStatus {
    /// The link held.
    Pass,
    /// Not a failure: the probe cannot apply here (e.g. no catalog endpoint).
    Note,
    /// Did not run — an earlier ring already proved the endpoint broken.
    Skipped,
    /// The link broke.
    Fail,
}

/// One ring of the report.
#[derive(Debug, Clone)]
pub struct RingReport {
    /// "offline" | "catalog" | "chat" | "tool-call".
    pub name: &'static str,
    pub status: RingStatus,
    /// Where it broke, when it broke on the wire.
    pub breakpoint: Option<FailureClass>,
    /// One-line human detail (what was tried, what came back).
    pub detail: String,
}

/// The whole checkup.
#[derive(Debug, Clone)]
pub struct DoctorReport {
    /// One line naming the target: `model @ base_url (protocol)`.
    pub target: String,
    pub rings: Vec<RingReport>,
}

impl DoctorReport {
    /// `true` when nothing failed. Notes and skips do not fail the run —
    /// a CI gate on this flag stays green for unprobeable-but-working setups.
    pub fn ok(&self) -> bool {
        !self.rings.iter().any(|r| r.status == RingStatus::Fail)
    }

    /// Plain-text report (CLI and TUI both print this verbatim).
    pub fn render(&self) -> String {
        let mut out = format!("provider doctor: {}\n", self.target);
        for ring in &self.rings {
            let mark = match ring.status {
                RingStatus::Pass => "ok  ",
                RingStatus::Note => "note",
                RingStatus::Skipped => "skip",
                RingStatus::Fail => "FAIL",
            };
            out.push_str(&format!("  {mark}  {:<10}", ring.name));
            if let Some(class) = ring.breakpoint {
                out.push_str(&format!("[breakpoint: {}] ", breakpoint_label(class)));
            }
            out.push_str(&ring.detail);
            out.push('\n');
        }
        out.push_str(if self.ok() {
            "result: ok\n"
        } else {
            "result: FAIL\n"
        });
        out
    }
}

/// What to probe. The config is the already-resolved endpoint (the product
/// layer has done its `TierConfig`/pointer resolution and `${ENV:}` expansion).
pub struct DoctorTarget {
    pub config: LlmConfig,
    /// Where the api_key came from (`${ENV:OPENAI_API_KEY}`, "config file"),
    /// named in messages so a missing key points at the right line.
    pub key_source: String,
}

/// Probe knobs.
pub struct DoctorOptions {
    pub level: ProbeLevel,
    /// Also run the tool-call smoke (only meaningful at [`ProbeLevel::Full`]).
    pub tool_call: bool,
    /// Per-probe network budget.
    pub timeout: Duration,
    /// Transport override for tests; `None` builds a real one with `timeout`.
    pub http: Option<Arc<dyn HttpClient>>,
}

impl Default for DoctorOptions {
    fn default() -> Self {
        Self {
            level: ProbeLevel::Catalog,
            tool_call: false,
            timeout: Duration::from_secs(10),
            http: None,
        }
    }
}

/// Run the probes, progressively. Offline always runs; catalog runs at
/// [`ProbeLevel::Catalog`] and up; the chat probe at [`ProbeLevel::Full`].
/// A ring whose premise an earlier ring disproved is reported as skipped,
/// naming the breakpoint that killed it.
pub async fn run(target: &DoctorTarget, options: &DoctorOptions) -> DoctorReport {
    let registry = factory::registry();
    let mut rings = Vec::new();

    let offline = offline_ring(target, registry);
    let offline_ok = offline.status == RingStatus::Pass;
    rings.push(offline);

    let mut catalog_break: Option<FailureClass> = None;
    if options.level >= ProbeLevel::Catalog {
        let catalog = if offline_ok {
            catalog_ring(target, options).await
        } else {
            skip("catalog", "config errors above must be fixed first")
        };
        if catalog.status == RingStatus::Fail {
            catalog_break = catalog.breakpoint;
        }
        rings.push(catalog);
    }

    if options.level >= ProbeLevel::Full {
        let premise = if !offline_ok {
            Some("config errors above must be fixed first")
        } else if catalog_break.is_some() {
            Some("catalog already failed at the same endpoint")
        } else {
            None
        };
        match premise {
            Some(why) => {
                rings.push(skip("chat", why));
                if options.tool_call {
                    rings.push(skip("tool-call", why));
                }
            }
            None => {
                let chat = chat_ring(target, options).await;
                let chat_ok = chat.status == RingStatus::Pass;
                let chat_break = chat.breakpoint;
                rings.push(chat);
                if options.tool_call {
                    rings.push(if chat_ok {
                        tool_call_ring(target, options).await
                    } else {
                        skip(
                            "tool-call",
                            &format!(
                                "chat probe already broke ({})",
                                chat_break.map(breakpoint_label).unwrap_or("see above")
                            ),
                        )
                    });
                }
            }
        }
    }

    let effective = effective_protocol(target, registry);
    DoctorReport {
        target: format!(
            "{} @ {} (protocol {})",
            target.config.model,
            target.config.base_url.trim_end_matches('/'),
            effective.as_str()
        ),
        rings,
    }
}

// ── offline: pure checks, zero network ─────────────────────────────────

fn offline_ring(target: &DoctorTarget, registry: &ModelRegistry) -> RingReport {
    let mut problems: Vec<String> = Vec::new();
    let mut notes: Vec<String> = Vec::new();
    let config = &target.config;

    if config.api_key.trim().is_empty() {
        problems.push(format!("api_key is empty (source: {})", target.key_source));
    }
    if config.model.trim().is_empty() {
        problems.push("model is empty".to_string());
    }

    match check_base_url(&config.base_url) {
        Ok(shape_notes) => notes.extend(shape_notes),
        Err(problem) => problems.push(problem),
    }

    consistency_checks(config, registry, &mut problems, &mut notes);

    let mut detail = if problems.is_empty() {
        String::from("config parses; base_url shape ok")
    } else {
        problems.join("; ")
    };
    for note in &notes {
        detail.push_str(&format!("; {note}"));
    }
    RingReport {
        name: "offline",
        status: if problems.is_empty() {
            RingStatus::Pass
        } else {
            RingStatus::Fail
        },
        breakpoint: None,
        detail,
    }
}

/// base_url shape: parseable, real scheme, real host — and not a full
/// endpoint pasted where the API root belongs.
fn check_base_url(base_url: &str) -> Result<Vec<String>, String> {
    let base = base_url.trim();
    if base.is_empty() {
        return Err("base_url is empty".to_string());
    }
    let scheme_end = base
        .find("://")
        .ok_or_else(|| "base_url has no scheme (expected https://...)".to_string())?;
    let scheme = &base[..scheme_end];
    if scheme != "http" && scheme != "https" {
        return Err(format!("base_url scheme '{scheme}' is not http(s)"));
    }
    let rest = &base[scheme_end + 3..];
    let host_end = rest.find(['/', ':', '?', '#']).unwrap_or(rest.len());
    if rest[..host_end].is_empty() {
        return Err("base_url has no host".to_string());
    }

    let mut notes = Vec::new();
    let path = &rest[host_end..];
    if path.ends_with("/chat/completions") || path.ends_with("/messages") {
        return Err(
            "base_url looks like a full endpoint URL — list the API root instead \
             (drop the /chat/completions or /messages tail)"
                .to_string(),
        );
    }
    if crate::model_registry::azure::is_azure_endpoint(base) {
        notes.push(
            "Azure deployment endpoint detected (the deployment rides in the path)".to_string(),
        );
    }
    Ok(notes)
}

/// Model/protocol consistency. Only PROVABLE contradictions fail — a compat
/// proxy in front of another provider is legitimate and gets a note instead.
fn consistency_checks(
    config: &LlmConfig,
    registry: &ModelRegistry,
    problems: &mut Vec<String>,
    notes: &mut Vec<String>,
) {
    if config.model.trim().is_empty() || config.base_url.trim().is_empty() {
        return;
    }
    let effective = effective_protocol_from(config, registry);

    // Contradiction with the official domain of the other protocol.
    if let Some(explicit) = config.protocol {
        let contradicts = match explicit {
            Protocol::OpenAi => ModelRegistry::domain_matches(&config.base_url, "anthropic.com"),
            Protocol::Anthropic => ModelRegistry::domain_matches(&config.base_url, "openai.com"),
            _ => false,
        };
        if contradicts {
            problems.push(format!(
                "protocol '{}' contradicts base_url {} (that endpoint speaks the other protocol)",
                explicit.as_str(),
                config.base_url.trim_end_matches('/')
            ));
            return;
        }
    }

    if registry
        .lookup_known(&config.model, Some(&config.base_url), config.protocol)
        .is_some()
    {
        return; // known and consistent
    }

    // The model is unknown at the resolved protocol. Known under the other
    // one? Then the pairing is worth a look — a failure only where the
    // endpoint is provably the official domain of that protocol.
    let other = match effective {
        Protocol::Anthropic => Protocol::OpenAi,
        _ => Protocol::Anthropic,
    };
    if registry
        .lookup_known(&config.model, Some(&config.base_url), Some(other))
        .is_some()
    {
        let message = format!(
            "model '{}' is registered as {} but this config resolves {}",
            config.model,
            other.as_str(),
            effective.as_str()
        );
        let official = match effective {
            Protocol::Anthropic => ModelRegistry::domain_matches(&config.base_url, "anthropic.com"),
            _ => ModelRegistry::domain_matches(&config.base_url, "openai.com"),
        };
        if official {
            problems.push(format!("{message} — that endpoint does not serve it"));
        } else {
            notes.push(format!(
                "{message} (fine behind a compat proxy; wrong if unintended)"
            ));
        }
    } else {
        notes.push(format!(
            "model '{}' is not in the registry (custom model?) — no protocol facts to check",
            config.model
        ));
    }
}

fn effective_protocol(target: &DoctorTarget, registry: &ModelRegistry) -> Protocol {
    effective_protocol_from(&target.config, registry)
}

fn effective_protocol_from(config: &LlmConfig, registry: &ModelRegistry) -> Protocol {
    registry
        .lookup(&config.model, Some(&config.base_url), config.protocol)
        .protocol
}

// ── catalog: GET /models ───────────────────────────────────────────────

async fn catalog_ring(target: &DoctorTarget, options: &DoctorOptions) -> RingReport {
    let config = &target.config;
    if crate::model_registry::azure::is_azure_endpoint(&config.base_url) {
        return RingReport {
            name: "catalog",
            status: RingStatus::Note,
            breakpoint: None,
            detail:
                "catalog probe not applicable to Azure deployment endpoints — marked, not failed"
                    .to_string(),
        };
    }

    let effective = effective_protocol(target, factory::registry());
    let url = crate::protocol::openai::models_url(&config.base_url);
    let mut headers = auth_headers(&config.api_key, effective, &config.base_url);
    headers.insert("Accept".to_string(), "application/json".to_string());
    let request = RawRequest {
        url,
        method: llm_trait::HttpMethod::Get,
        headers,
        body: serde_json::json!({}),
        stream: false,
    };

    let client = match probe_http(options) {
        Ok(client) => client,
        Err(err) => {
            return fail("catalog", &err);
        }
    };
    let response = match client.send(&request).await {
        Ok(response) => response,
        Err(err) => {
            return fail("catalog", &err);
        }
    };
    let status = response.status();
    let body = response.text().await;
    match status {
        200..=299 => {
            let mut detail = format!("GET /models -> {status}");
            match catalog_models(&body) {
                Some(ids) => {
                    if ids.iter().any(|id| id == &config.model) {
                        detail.push_str("; model present in listing");
                    } else {
                        detail.push_str("; model NOT in listing (may still work — marked)");
                    }
                }
                None => detail.push_str("; listing not parseable (marked)"),
            }
            RingReport {
                name: "catalog",
                status: RingStatus::Pass,
                breakpoint: None,
                detail,
            }
        }
        404 | 405 | 501 => RingReport {
            name: "catalog",
            status: RingStatus::Note,
            breakpoint: None,
            detail: format!(
                "catalog not supported by this endpoint (GET /models -> {status}) — marked, not failed"
            ),
        },
        401 | 403 => fail_status(
            "catalog",
            FailureClass::Auth,
            &format!("GET /models -> {status} — key rejected: {}", brief(&body)),
        ),
        429 => fail_status(
            "catalog",
            FailureClass::RateLimited,
            &format!(
                "GET /models -> {status} — rate limited / quota: {}",
                brief(&body)
            ),
        ),
        500..=599 => fail_status(
            "catalog",
            FailureClass::ServerSide,
            &format!("GET /models -> {status}: {}", brief(&body)),
        ),
        400..=499 => fail_status(
            "catalog",
            FailureClass::BadRequest,
            &format!("GET /models -> {status}: {}", brief(&body)),
        ),
        _ => fail_status(
            "catalog",
            FailureClass::Unknown,
            &format!("GET /models -> {status}: {}", brief(&body)),
        ),
    }
}

/// The `data[].id` listing of a models response, when there is one. Tolerant
/// on purpose — every provider shapes this differently.
fn catalog_models(body: &str) -> Option<Vec<String>> {
    let value: serde_json::Value = serde_json::from_str(body).ok()?;
    let data = value.get("data")?.as_array()?;
    let ids: Vec<String> = data
        .iter()
        .filter_map(|entry| entry.get("id")?.as_str().map(str::to_string))
        .collect();
    (!ids.is_empty()).then_some(ids)
}

// ── full: chat probe + tool-call smoke ─────────────────────────────────

async fn chat_ring(target: &DoctorTarget, options: &DoctorOptions) -> RingReport {
    let provider = match probe_provider(target, options) {
        Ok(provider) => provider,
        Err(err) => {
            return fail("chat", &err);
        }
    };
    let request = ChatRequest::new(vec![ChatMessage::user("Reply with the single word: ok")]);
    match provider.chat(request).await {
        Ok(response) => {
            let mut detail = format!("chat probe answered: {}", brief(&response.content));
            let usage = &response.usage;
            if let (Some(prompt), Some(completion)) = (usage.prompt_tokens, usage.completion_tokens)
            {
                detail.push_str(&format!(" ({prompt} in / {completion} out)"));
            }
            RingReport {
                name: "chat",
                status: RingStatus::Pass,
                breakpoint: None,
                detail,
            }
        }
        Err(err) => fail("chat", &err),
    }
}

async fn tool_call_ring(target: &DoctorTarget, options: &DoctorOptions) -> RingReport {
    let provider = match probe_provider(target, options) {
        Ok(provider) => provider,
        Err(err) => {
            return fail("tool-call", &err);
        }
    };
    let tool = serde_json::json!({
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city",
            "parameters": {
                "type": "object",
                "properties": { "city": { "type": "string" } },
                "required": ["city"]
            }
        }
    });
    let request = ChatRequest::new(vec![ChatMessage::user(
        "Call the get_weather tool for Paris right now.",
    )])
    .with_tools(vec![tool]);
    match provider.chat(request).await {
        Ok(response) => {
            if response.tool_calls.is_empty() {
                fail_status(
                    "tool-call",
                    FailureClass::Unknown,
                    "tool-call smoke: model answered with text instead of calling get_weather",
                )
            } else {
                RingReport {
                    name: "tool-call",
                    status: RingStatus::Pass,
                    breakpoint: None,
                    detail: format!(
                        "tool-call smoke: called {}",
                        response
                            .tool_calls
                            .first()
                            .map(|call| call.name.as_str())
                            .unwrap_or("?")
                    ),
                }
            }
        }
        Err(err) => fail("tool-call", &err),
    }
}

// ── shared plumbing ────────────────────────────────────────────────────

/// The transport for the wire probes: the caller's override (tests), or a
/// real client under one total per-probe budget. Probes never retry — the
/// retry/backoff machinery exists for traffic, not for diagnosis.
fn probe_http(options: &DoctorOptions) -> Result<Arc<dyn HttpClient>, LlmError> {
    if let Some(http) = &options.http {
        return Ok(http.clone());
    }
    let client = reqwest::Client::builder()
        .connect_timeout(options.timeout)
        .timeout(options.timeout)
        .build()
        .map_err(|e| LlmError::config(format!("cannot build probe HTTP client: {e}")))?;
    Ok(Arc::new(llm_trait::ReqwestHttpClient::new(client)))
}

/// The provider for the full-tier probes: same assembly as production
/// traffic (registry profile included), zero retries, tiny output budget.
fn probe_provider(
    target: &DoctorTarget,
    options: &DoctorOptions,
) -> Result<Arc<dyn LlmProvider>, LlmError> {
    let mut config = target.config.clone();
    config
        .options
        .insert("max_tokens".to_string(), serde_json::json!(64));
    let provider_config = crate::generic::ProviderConfig {
        connect_timeout: options.timeout,
        request_timeout: options.timeout,
        max_retries: 0,
        retry_delay: Duration::ZERO,
        rate_limit_retry_delay: Duration::ZERO,
        client: None,
    };
    match &options.http {
        Some(http) => factory::create_provider_with(&config, provider_config, Some(http.clone())),
        None => {
            let client = reqwest::Client::builder()
                .connect_timeout(options.timeout)
                .timeout(options.timeout)
                .build()
                .map_err(|e| LlmError::config(format!("cannot build probe HTTP client: {e}")))?;
            let provider_config = crate::generic::ProviderConfig {
                client: Some(client),
                ..provider_config
            };
            factory::create_provider_with(&config, provider_config, None)
        }
    }
}

/// Auth headers per protocol — the same rules the chat request follows
/// (pinned against `build_request` in the tests to keep them from drifting).
fn auth_headers(api_key: &str, protocol: Protocol, base_url: &str) -> HashMap<String, String> {
    let mut headers = HashMap::new();
    if crate::model_registry::azure::is_azure_endpoint(base_url) {
        headers.insert(
            crate::model_registry::azure::AUTH_HEADER.to_string(),
            api_key.to_string(),
        );
    } else if protocol == Protocol::Anthropic {
        headers.insert("x-api-key".to_string(), api_key.to_string());
        headers.insert("anthropic-version".to_string(), "2023-06-01".to_string());
    } else {
        headers.insert("Authorization".to_string(), format!("Bearer {api_key}"));
    }
    headers
}

fn fail(name: &'static str, err: &LlmError) -> RingReport {
    fail_status(name, err.failure_class(), &err.to_string())
}

fn fail_status(name: &'static str, breakpoint: FailureClass, detail: &str) -> RingReport {
    RingReport {
        name,
        status: RingStatus::Fail,
        breakpoint: Some(breakpoint),
        detail: detail.to_string(),
    }
}

fn skip(name: &'static str, why: &str) -> RingReport {
    RingReport {
        name,
        status: RingStatus::Skipped,
        breakpoint: None,
        detail: format!("not run — {why}"),
    }
}

/// Breakpoint wording for the report (the design's diagnostic vocabulary).
fn breakpoint_label(class: FailureClass) -> &'static str {
    match class {
        FailureClass::Dns => "DNS lookup failed",
        FailureClass::Tls => "TLS handshake",
        FailureClass::Connect => "connection refused/unreachable",
        FailureClass::Timeout => "timeout",
        FailureClass::Auth => "401/403 key rejected",
        FailureClass::NotFound => "404 wrong path or model",
        FailureClass::RateLimited => "429 rate limited / quota",
        FailureClass::ServerSide => "5xx service-side",
        FailureClass::BadRequest => "4xx request error",
        FailureClass::Stream => "stream failure",
        FailureClass::Config => "config error",
        FailureClass::Unknown => "unrecognized failure",
    }
}

/// First 160 chars, flattened — wire bodies go in reports, not dumps.
fn brief(text: &str) -> String {
    let flat: String = text
        .chars()
        .map(|c| if c.is_ascii_control() { ' ' } else { c })
        .collect();
    let flat = flat.trim();
    if flat.chars().count() > 160 {
        let cut: String = flat.chars().take(160).collect();
        format!("{cut}…")
    } else {
        flat.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brief_truncates_and_flattens() {
        assert_eq!(brief("  a\nb\tc  "), "a b c");
        let long = "x".repeat(300);
        let cut = brief(&long);
        assert_eq!(cut.chars().count(), 161); // 160 + ellipsis
        assert!(cut.ends_with('…'));
    }

    #[test]
    fn base_url_shape_sweep() {
        for (url, want_ok) in [
            ("https://api.openai.com/v1", true),
            ("http://127.0.0.1:8080", true),
            ("https://api.anthropic.com/", true),
            ("", false),
            ("api.openai.com/v1", false),
            ("ftp://api.openai.com/v1", false),
            ("https://", false),
            ("https://api.openai.com/v1/chat/completions", false),
            ("https://api.anthropic.com/v1/messages", false),
        ] {
            let got = check_base_url(url);
            assert_eq!(got.is_ok(), want_ok, "base_url {url:?} -> {got:?}");
        }
    }

    #[test]
    fn breakpoint_labels_cover_the_designs_six() {
        for class in [
            FailureClass::Dns,
            FailureClass::Tls,
            FailureClass::Auth,
            FailureClass::NotFound,
            FailureClass::RateLimited,
            FailureClass::Timeout,
        ] {
            assert!(!breakpoint_label(class).is_empty());
        }
    }

    #[test]
    fn report_render_reads_line_per_ring() {
        let report = DoctorReport {
            target: "m @ http://x/v1 (protocol openai)".to_string(),
            rings: vec![
                RingReport {
                    name: "offline",
                    status: RingStatus::Pass,
                    breakpoint: None,
                    detail: "fine".to_string(),
                },
                fail_status("catalog", FailureClass::Auth, "401"),
            ],
        };
        let text = report.render();
        assert!(text.contains("  ok    offline"), "{text}");
        assert!(
            text.contains("[breakpoint: 401/403 key rejected]"),
            "{text}"
        );
        assert!(text.contains("result: FAIL"), "{text}");
        assert!(!report.ok());
    }
}
