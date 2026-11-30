//! Wiremock integration tests for the Azure OpenAI endpoint profile.
//!
//! Covers (design: `phimint/notes/competitor-improve/B-llm-provider.md` §3.0):
//! - Azure URL construction: the deployment-shaped path + `?api-version=…`
//! - The deployment mapping: the URL carries the deployment name, the body
//!   keeps the model name — they are deliberately different identities
//! - `api-key` authentication instead of `Authorization: Bearer`
//! - The missing-deployment shape fails loudly
//!
//! Experimental / not live-tested — these tests pin the wire contract we
//! ship; a live Azure resource verifies it later.

use llm_trait::{ChatMessage, ChatRequest, LlmProvider};
use llm_unified::{GenericProvider, OpenAiProtocol};
use wiremock::matchers::method;
use wiremock::{Mock, MockServer, ResponseTemplate};

fn text_response() -> serde_json::Value {
    serde_json::json!({
        "id": "chatcmpl-azure",
        "object": "chat.completion",
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": "ok" },
            "finish_reason": "stop"
        }],
        "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 }
    })
}

async fn one_chat(provider: &GenericProvider) {
    let request = ChatRequest::new(vec![ChatMessage::user("hi")]);
    provider.chat(request).await.expect("the mock answers");
}

/// protects: the Azure URL shape is constructed from the base_url's
/// deployment path — `{base}/chat/completions?api-version=…` — and the
/// deployment name and the model name stay distinct identities (the URL slot
/// takes the deployment, the body keeps the model). Also: the `api-key`
/// header authenticates, not a Bearer token. fails_when: the URL is built
/// like a standard OpenAI endpoint, the deployment is taken from the model
/// (or vice versa), the version query is dropped, or a Bearer header leaks
/// onto the wire. no_claim: what Azure does with the request (live
/// verification is pending).
#[tokio::test]
async fn azure_url_construction_and_deployment_mapping() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(text_response()))
        .expect(1)
        .mount(&server)
        .await;

    // The deployment name and the model name are different on purpose.
    let base = format!("{}/openai/deployments/gpt-4o-deploy", server.uri());
    let provider = GenericProvider::new(Box::new(OpenAiProtocol::new(
        "sk-azure",
        "gpt-4o",
        Some(&base),
    )))
    .expect("client builds");
    one_chat(&provider).await;

    let requests = server.received_requests().await.expect("one request seen");
    let request = &requests[0];
    let url = request.url.to_string();
    assert!(
        url.ends_with("/openai/deployments/gpt-4o-deploy/chat/completions?api-version=2024-06-01"),
        "the deployment lands in the URL slot with the api-version query: {url}"
    );
    assert!(
        url.contains("gpt-4o-deploy") && !url.contains("/chat/completions/gpt-4o"),
        "the URL shape is not a standard /v1 one: {url}"
    );

    let body: serde_json::Value = serde_json::from_slice(&request.body).expect("json body");
    assert_eq!(
        body["model"], "gpt-4o",
        "the BODY keeps the model name — deployment ≠ model: {body}"
    );

    let headers = &request.headers;
    assert_eq!(
        headers.get("api-key").map(|v| v.to_str().unwrap_or("")),
        Some("sk-azure"),
        "Azure authenticates with the api-key header"
    );
    assert!(
        headers.get("authorization").is_none(),
        "no Bearer token rides the Azure wire"
    );
}

/// protects: a hand-written base_url can pin its own `api-version` (the
/// escape hatch for preview API versions) and it is kept verbatim.
/// fails_when: the pinned version is silently replaced with the default.
#[tokio::test]
async fn a_base_url_api_version_override_survives() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(text_response()))
        .expect(1)
        .mount(&server)
        .await;

    let base = format!(
        "{}/openai/deployments/d?api-version=2025-01-01-preview",
        server.uri()
    );
    let provider =
        GenericProvider::new(Box::new(OpenAiProtocol::new("sk-azure", "m", Some(&base))))
            .expect("client builds");
    one_chat(&provider).await;

    let requests = server.received_requests().await.expect("one request seen");
    let url = requests[0].url.to_string();
    assert!(
        url.ends_with("/openai/deployments/d/chat/completions?api-version=2025-01-01-preview"),
        "the user's api-version wins: {url}"
    );
}

/// protects: an Azure host without the deployment path fails with the shape
/// named — the one thing the URL builder cannot invent is reported, not
/// guessed. fails_when: a wrong-shaped base_url silently builds a broken URL.
#[tokio::test]
async fn an_azure_host_without_a_deployment_fails_loudly() {
    let server = MockServer::start().await;
    let base = format!("{}/openai/deployments", server.uri());
    let provider =
        GenericProvider::new(Box::new(OpenAiProtocol::new("sk-azure", "m", Some(&base))))
            .expect("client builds");
    let request = ChatRequest::new(vec![ChatMessage::user("hi")]);
    let err = provider
        .chat(request)
        .await
        .expect_err("no deployment to name");
    let text = err.to_string();
    assert!(
        text.contains("openai/deployments"),
        "the error names the missing shape: {text}"
    );
}
