//! Offline-ring fixtures: zero network, broken key, model/protocol consistency.
//!
//! The zero-network assertion is the ring's contract (design §3.1: offline
//! spends nothing and touches nothing) — proven against a real listening
//! socket that must see no connection at all.

use std::net::TcpListener;

use llm_trait::LlmConfig;
use llm_unified::doctor::{DoctorOptions, DoctorTarget, ProbeLevel, RingStatus, run};

fn target(api_key: &str, model: &str, base_url: &str, protocol: Option<&str>) -> DoctorTarget {
    DoctorTarget {
        config: LlmConfig {
            protocol: protocol.map(|p| p.parse().expect("protocol")),
            api_key: api_key.to_string(),
            model: model.to_string(),
            base_url: base_url.to_string(),
            options: Default::default(),
        },
        key_source: "${ENV:TEST_API_KEY}".to_string(),
    }
}

fn offline_options() -> DoctorOptions {
    DoctorOptions {
        level: ProbeLevel::Offline,
        ..Default::default()
    }
}

#[tokio::test]
async fn offline_ring_touches_no_network() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    listener.set_nonblocking(true).expect("nonblocking");
    let addr = listener.local_addr().expect("addr");

    // Point the target at a real, listening endpoint — and stay offline.
    let target = target("sk-test", "gpt-4o", &format!("http://{addr}/v1"), None);
    let report = run(&target, &offline_options()).await;

    assert_eq!(report.rings.len(), 1);
    assert_eq!(report.rings[0].name, "offline");
    match listener.accept() {
        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {}
        other => panic!("offline ring opened a connection: {other:?}"),
    }
}

#[tokio::test]
async fn a_missing_key_fails_offline_naming_the_source() {
    let target = target("", "gpt-4o", "https://api.openai.com/v1", None);
    let report = run(&target, &offline_options()).await;

    let ring = &report.rings[0];
    assert_eq!(ring.status, RingStatus::Fail);
    assert!(ring.detail.contains("api_key is empty"), "{}", ring.detail);
    assert!(
        ring.detail.contains("${ENV:TEST_API_KEY}"),
        "{}",
        ring.detail
    );
    assert!(!report.ok());
}

#[tokio::test]
async fn model_protocol_contradiction_on_the_official_domain_fails() {
    // gpt-4o on api.anthropic.com is provably wrong — that endpoint does not
    // serve it. The model is registered under the other protocol.
    let target = target("sk-test", "gpt-4o", "https://api.anthropic.com", None);
    let report = run(&target, &offline_options()).await;

    let ring = &report.rings[0];
    assert_eq!(ring.status, RingStatus::Fail, "{}", ring.detail);
    assert!(
        ring.detail.contains("registered as openai"),
        "{}",
        ring.detail
    );
    assert!(!report.ok());
}

#[tokio::test]
async fn explicit_protocol_contradicting_the_official_domain_fails() {
    let target = target(
        "sk-test",
        "claude-sonnet-4",
        "https://api.anthropic.com",
        Some("openai"),
    );
    let report = run(&target, &offline_options()).await;

    let ring = &report.rings[0];
    assert_eq!(ring.status, RingStatus::Fail, "{}", ring.detail);
    assert!(
        ring.detail.contains("contradicts base_url"),
        "{}",
        ring.detail
    );
}

#[tokio::test]
async fn the_same_pairing_behind_a_compat_proxy_is_only_a_note() {
    // claude through an OpenAI-compat proxy is legitimate: note, never fail.
    let target = target(
        "sk-test",
        "claude-sonnet-4",
        "https://proxy.example.com/v1",
        Some("openai"),
    );
    let report = run(&target, &offline_options()).await;

    let ring = &report.rings[0];
    assert_eq!(ring.status, RingStatus::Pass, "{}", ring.detail);
    assert!(ring.detail.contains("compat proxy"), "{}", ring.detail);
    assert!(report.ok());
}

#[tokio::test]
async fn an_unknown_custom_model_is_not_a_failure() {
    let target = target(
        "sk-test",
        "my-finetune-9000",
        "https://proxy.example.com/v1",
        None,
    );
    let report = run(&target, &offline_options()).await;

    let ring = &report.rings[0];
    assert_eq!(ring.status, RingStatus::Pass, "{}", ring.detail);
    assert!(
        ring.detail.contains("not in the registry"),
        "{}",
        ring.detail
    );
    assert!(report.ok());
}

#[tokio::test]
async fn a_full_endpoint_pasted_as_base_url_fails_offline() {
    let target = target(
        "sk-test",
        "gpt-4o",
        "https://api.openai.com/v1/chat/completions",
        None,
    );
    let report = run(&target, &offline_options()).await;

    let ring = &report.rings[0];
    assert_eq!(ring.status, RingStatus::Fail, "{}", ring.detail);
    assert!(ring.detail.contains("full endpoint URL"), "{}", ring.detail);
}
