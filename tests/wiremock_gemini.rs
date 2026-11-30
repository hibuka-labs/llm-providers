//! Wiremock integration tests for the Gemini OpenAI-compatible endpoint.
//!
//! Covers (design: `phimint/notes/competitor-improve/B-llm-provider.md` §3.0):
//! - URL shape: `…/v1beta/openai/chat/completions` — the base already names
//!   the API root, so no `/v1` segment is invented
//! - usage field differences: the Gemini-native spelling
//!   (`usageMetadata` / `promptTokenCount`, …) normalizes to the same
//!   `UsageInfo` as the OpenAI spelling, which keeps working unchanged
//!
//! Experimental / not live-tested — the endpoint's live behavior is pending a
//! Gemini account. These tests pin the wire contract we ship: both known
//! spellings parse, neither fabricates counts.

use llm_trait::{ChatMessage, ChatRequest, LlmProvider};
use llm_unified::{GenericProvider, OpenAiProtocol};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn base_response(usage: serde_json::Value, usage_key: &str) -> serde_json::Value {
    let mut body = serde_json::json!({
        "id": "chatcmpl-gemini",
        "object": "chat.completion",
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": "ok" },
            "finish_reason": "stop"
        }]
    });
    body[usage_key] = usage;
    body
}

async fn chat_usage(base: &str, body: serde_json::Value) -> llm_trait::UsageInfo {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(body))
        .expect(1)
        .mount(&server)
        .await;
    let provider = GenericProvider::new(Box::new(OpenAiProtocol::new(
        "sk-gemini",
        "gemini-2.5-pro",
        Some(&format!("{}{base}", server.uri())),
    )))
    .expect("client builds");
    let request = ChatRequest::new(vec![ChatMessage::user("hi")]);
    let response = provider.chat(request).await.expect("the mock answers");
    let requests = server.received_requests().await.expect("one request seen");
    assert!(
        requests[0].url.path().ends_with("/chat/completions"),
        "the base names the API root — no /v1 is invented: {}",
        requests[0].url
    );
    response.usage
}

/// protects: the Gemini base_url (`…/v1beta/openai`) keeps its shape on the
/// wire — the version segment is the base's own and the builder appends only
/// `/chat/completions`. fails_when: a `/v1` segment is auto-inserted and the
/// request goes to a path Gemini does not serve.
#[tokio::test]
async fn the_gemini_base_url_keeps_its_version_segment() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1beta/openai/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(base_response(
            serde_json::json!({ "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 }),
            "usage",
        )))
        .expect(1)
        .mount(&server)
        .await;
    let base = format!("{}/v1beta/openai", server.uri());
    let provider = GenericProvider::new(Box::new(OpenAiProtocol::new(
        "sk-gemini",
        "gemini-2.5-pro",
        Some(&base),
    )))
    .expect("client builds");
    let request = ChatRequest::new(vec![ChatMessage::user("hi")]);
    provider.chat(request).await.expect("the mock answers");
}

/// protects: the usage field difference is handled — the Gemini-native
/// spelling (`usageMetadata` with `promptTokenCount`/`candidatesTokenCount`/
/// `totalTokenCount`/`cachedContentTokenCount`/`thoughtsTokenCount`) parses to
/// the same `UsageInfo` the OpenAI spelling does. fails_when: the native names
/// are dropped (all counts read `None`) or mapped onto the wrong fields.
/// no_claim: which spelling the live endpoint emits (unverified — both are
/// accepted on purpose).
#[tokio::test]
async fn gemini_native_usage_fields_normalize() {
    let usage = chat_usage(
        "/v1beta/openai",
        base_response(
            serde_json::json!({
                "promptTokenCount": 12,
                "candidatesTokenCount": 8,
                "totalTokenCount": 20,
                "cachedContentTokenCount": 4,
                "thoughtsTokenCount": 3
            }),
            "usageMetadata",
        ),
    )
    .await;
    assert_eq!(usage.prompt_tokens, Some(12));
    assert_eq!(usage.completion_tokens, Some(8));
    assert_eq!(usage.total_tokens, Some(20));
    assert_eq!(usage.cache_read_tokens, Some(4));
    assert_eq!(usage.reasoning_tokens, Some(3));
}

/// protects: the OpenAI spelling keeps working unchanged (no regression from
/// the alias handling), including the nested detail pairs. fails_when: the
/// canonical fields stop parsing or the nested details are shadowed by the
/// alias table.
#[tokio::test]
async fn the_openai_usage_spelling_is_unchanged() {
    let usage = chat_usage(
        "/v1beta/openai",
        base_response(
            serde_json::json!({
                "prompt_tokens": 12,
                "completion_tokens": 8,
                "total_tokens": 20,
                "completion_tokens_details": { "reasoning_tokens": 3 },
                "prompt_tokens_details": { "cached_tokens": 4 }
            }),
            "usage",
        ),
    )
    .await;
    assert_eq!(usage.prompt_tokens, Some(12));
    assert_eq!(usage.completion_tokens, Some(8));
    assert_eq!(usage.total_tokens, Some(20));
    assert_eq!(usage.cache_read_tokens, Some(4));
    assert_eq!(usage.reasoning_tokens, Some(3));
}

/// protects: a mixed-spelling payload resolves field by field — each count is
/// read from whichever spelling carries it, and a count no spelling carries
/// stays `None` instead of being fabricated. fails_when: one spelling's field
/// blanks out the other's, or an absent count is invented.
#[tokio::test]
async fn mixed_spellings_resolve_per_field() {
    let usage = chat_usage(
        "/v1beta/openai",
        base_response(
            serde_json::json!({
                "prompt_tokens": 12,
                "candidatesTokenCount": 8
            }),
            "usage",
        ),
    )
    .await;
    assert_eq!(usage.prompt_tokens, Some(12));
    assert_eq!(usage.completion_tokens, Some(8));
    assert_eq!(
        usage.total_tokens, None,
        "no spelling carried it — none is read"
    );
}
