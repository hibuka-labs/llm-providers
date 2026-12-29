//! Wiremock scenarios for the OpenRouter dialect — the shape an
//! OpenRouter-routed deployment speaks: a vendor-prefixed model id, the
//! `reasoning` / `reasoning_details` response shape, and the OpenRouter
//! usage spellings.
//!
//! These pin the compatibility contract end to end through
//! `create_provider()`: a vendor-prefixed id must reach its brand profile
//! (and carry the effort control with it), and the reasoning the provider
//! returns must arrive as thinking instead of being dropped.

use llm_trait::{ChatMessage, ChatRequest, LlmConfig, ReasoningConfig, ReasoningEffort};
use llm_unified::create_provider;
use wiremock::matchers::{body_partial_json, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

/// The vendor-prefixed id an OpenRouter deployment asks for.
const MODEL: &str = "deepseek/deepseek-v4.1-flash";

// ── Helpers ──────────────────────────────────────────────────────────────────

fn config_for(server: &MockServer) -> LlmConfig {
    LlmConfig {
        protocol: None,
        api_key: "sk-test".to_string(),
        model: MODEL.to_string(),
        base_url: server.uri(),
        options: Default::default(),
    }
}

/// An OpenRouter completion carrying reasoning under `reasoning` (string) and
/// `reasoning_details` (parts: summary / text / encrypted).
fn openrouter_response() -> serde_json::Value {
    serde_json::json!({
        "id": "gen-mock",
        "object": "chat.completion",
        "model": MODEL,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "9.9",
                "reasoning": "compare the decimals",
                "reasoning_details": [
                    {"type": "reasoning.summary", "summary": "comparing decimals", "id": "rs-1", "index": 0},
                    {"type": "reasoning.text", "text": "compare the decimals", "signature": null, "id": "rs-2", "index": 1},
                    {"type": "reasoning.encrypted", "data": "ZW5jcnlwdGVk", "id": "rs-3", "index": 2}
                ]
            },
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": 32,
            "completion_tokens": 12,
            "total_tokens": 44,
            "prompt_tokens_details": {"cached_tokens": 16},
            "completion_tokens_details": {"reasoning_tokens": 8}
        }
    })
}

fn sse_data(data: &str) -> String {
    format!("data: {data}\n\n")
}

/// The same reasoning, streamed: the delta carries `reasoning_details` parts.
fn sse_reasoning_body() -> String {
    let mut body = String::new();
    body.push_str(&sse_data(
        &serde_json::json!({
            "id": "gen-mock-s",
            "object": "chat.completion.chunk",
            "model": MODEL,
            "choices": [{"index": 0, "delta": {"reasoning_details": [
                {"type": "reasoning.text", "text": "compare the decimals", "signature": null, "id": "rs-2", "index": 0}
            ]}, "finish_reason": null}]
        })
        .to_string(),
    ));
    body.push_str(&sse_data(
        &serde_json::json!({
            "id": "gen-mock-s",
            "object": "chat.completion.chunk",
            "model": MODEL,
            "choices": [{"index": 0, "delta": {"content": "9.9"}, "finish_reason": null}]
        })
        .to_string(),
    ));
    body.push_str(&sse_data(
        &serde_json::json!({
            "id": "gen-mock-s",
            "object": "chat.completion.chunk",
            "model": MODEL,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 32, "completion_tokens": 12, "total_tokens": 44,
                "prompt_tokens_details": {"cached_tokens": 16},
                "completion_tokens_details": {"reasoning_tokens": 8}
            }
        })
        .to_string(),
    ));
    body.push_str("data: [DONE]\n\n");
    body
}

// ── Scenarios ────────────────────────────────────────────────────────────────

/// A vendor-prefixed id must reach its brand profile, not the default one
/// (whose provider name is "openai" and whose reasoning mode is None).
#[tokio::test]
async fn openrouter_vendor_prefixed_id_resolves_its_brand() {
    let server = MockServer::start().await;

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(openrouter_response()))
        .expect(1)
        .mount(&server)
        .await;

    let provider = create_provider(&config_for(&server)).unwrap();

    assert_eq!(
        provider.info().name,
        "deepseek",
        "the vendor-prefixed id must resolve to its brand profile"
    );

    let response = provider
        .chat(ChatRequest::new(vec![ChatMessage::user("hi")]))
        .await
        .unwrap();
    assert_eq!(response.content, "9.9");
}

/// The effort control must ride on the wire for a vendor-prefixed id. The
/// mock answers only a body that carries it — an id that fell back to the
/// default profile sends no effort at all, and this mock never matches.
#[tokio::test]
async fn openrouter_request_carries_the_effort_control() {
    let server = MockServer::start().await;

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(serde_json::json!({
            "model": MODEL,
            "reasoning_effort": "medium"
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(openrouter_response()))
        .expect(1)
        .mount(&server)
        .await;

    let provider = create_provider(&config_for(&server)).unwrap();
    let request = ChatRequest::new(vec![ChatMessage::user("hi")]).with_reasoning(ReasoningConfig {
        effort: Some(ReasoningEffort::Medium),
        ..Default::default()
    });

    let response = provider.chat(request).await.unwrap();

    assert_eq!(response.content, "9.9");
    server.verify().await;
}

/// `reasoning` (OpenRouter's string spelling) must arrive as thinking.
#[tokio::test]
async fn openrouter_reasoning_string_becomes_thinking() {
    let server = MockServer::start().await;

    let body = serde_json::json!({
        "id": "gen-mock",
        "object": "chat.completion",
        "model": MODEL,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "9.9", "reasoning": "compare the decimals"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 32, "completion_tokens": 12, "total_tokens": 44}
    });

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(body))
        .expect(1)
        .mount(&server)
        .await;

    let provider = create_provider(&config_for(&server)).unwrap();
    let response = provider
        .chat(ChatRequest::new(vec![ChatMessage::user("hi")]))
        .await
        .unwrap();

    assert_eq!(
        response.reasoning_content.as_deref(),
        Some("compare the decimals"),
        "the reasoning must not be dropped"
    );
}

/// `reasoning_details` (OpenRouter's parts) must arrive as thinking too —
/// only its text parts carry recoverable reasoning.
#[tokio::test]
async fn openrouter_reasoning_details_become_thinking() {
    let server = MockServer::start().await;

    let body = serde_json::json!({
        "id": "gen-mock",
        "object": "chat.completion",
        "model": MODEL,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "9.9", "reasoning_details": [
                {"type": "reasoning.summary", "summary": "comparing decimals", "id": "rs-1", "index": 0},
                {"type": "reasoning.text", "text": "compare the decimals", "signature": null, "id": "rs-2", "index": 1},
                {"type": "reasoning.encrypted", "data": "ZW5jcnlwdGVk", "id": "rs-3", "index": 2}
            ]},
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": 32, "completion_tokens": 12, "total_tokens": 44,
            "prompt_tokens_details": {"cached_tokens": 16},
            "completion_tokens_details": {"reasoning_tokens": 8}
        }
    });

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(body))
        .expect(1)
        .mount(&server)
        .await;

    let provider = create_provider(&config_for(&server)).unwrap();
    let response = provider
        .chat(ChatRequest::new(vec![ChatMessage::user("hi")]))
        .await
        .unwrap();

    assert_eq!(
        response.reasoning_content.as_deref(),
        Some("compare the decimals"),
        "the text part must arrive; summary and encrypted parts carry no text"
    );
    // OpenRouter's usage spellings: the cache hit lives in the detail pair.
    assert_eq!(response.usage.cache_read_tokens, Some(16));
    assert_eq!(response.usage.reasoning_tokens, Some(8));
    assert_eq!(
        response.usage.cache_creation_tokens, None,
        "this dialect has no cache-write counter"
    );
}

/// The same reasoning, streamed: the delta's `reasoning_details` parts must
/// arrive as thinking.
#[tokio::test]
async fn openrouter_stream_reasoning_details_become_thinking() {
    let server = MockServer::start().await;

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_string(sse_reasoning_body())
                .insert_header("content-type", "text/event-stream"),
        )
        .expect(1)
        .mount(&server)
        .await;

    let provider = create_provider(&config_for(&server)).unwrap();
    let stream = provider
        .stream(ChatRequest::new(vec![ChatMessage::user("hi")]))
        .await
        .unwrap();
    let response = stream.collect_response().await.unwrap();

    assert_eq!(
        response.reasoning_content.as_deref(),
        Some("compare the decimals"),
        "the streamed reasoning must not be dropped"
    );
    assert_eq!(response.content, "9.9");
}

/// DeepSeek's native cache spelling must reach `cache_read_tokens` too —
/// some OpenRouter providers report the hit counter that way.
#[tokio::test]
async fn deepseek_cache_hit_counter_reaches_cache_read_tokens() {
    let server = MockServer::start().await;

    let body = serde_json::json!({
        "id": "gen-mock",
        "object": "chat.completion",
        "model": MODEL,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "9.9"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
                  "prompt_cache_hit_tokens": 6, "prompt_cache_miss_tokens": 4}
    });

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(body))
        .expect(1)
        .mount(&server)
        .await;

    let provider = create_provider(&config_for(&server)).unwrap();
    let response = provider
        .chat(ChatRequest::new(vec![ChatMessage::user("hi")]))
        .await
        .unwrap();

    assert_eq!(response.usage.cache_read_tokens, Some(6));
    assert_eq!(
        response.usage.cache_creation_tokens, None,
        "the miss counter is uncached input, not a cache write"
    );
}
