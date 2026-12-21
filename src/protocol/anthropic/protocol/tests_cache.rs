//! Prompt-cache contract for the Anthropic message conversion: only leading
//! System messages belong in the top-level `system` prompt, because that field
//! sits in front of the whole cached prefix. A later System message (ephemeral
//! budget reminder, rotation note, late notice) renders in place so appending
//! it does not invalidate the conversation prefix.

use super::*;
use llm_trait::{CallMode, ChatMessage};

fn proto() -> AnthropicProtocol {
    AnthropicProtocol::new("sk-test", "claude-sonnet", None)
}

/// Drop every `cache_control` marker so two requests can be compared by their
/// prompt payload alone (the docs' "strip markers before diffing" rule).
fn strip_breakpoint(v: &serde_json::Value) -> serde_json::Value {
    match v {
        serde_json::Value::Object(map) => serde_json::Value::Object(
            map.iter()
                .filter(|(k, _)| k.as_str() != "cache_control")
                .map(|(k, v)| (k.clone(), strip_breakpoint(v)))
                .collect(),
        ),
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.iter().map(strip_breakpoint).collect())
        }
        other => other.clone(),
    }
}

#[test]
fn leading_multiple_systems_still_join_the_top_level_system() {
    let msgs = vec![
        ChatMessage::system("first"),
        ChatMessage::system("second"),
        ChatMessage::user("hi"),
    ];
    let (sys, out) = AnthropicProtocol::convert_messages(&msgs);
    assert_eq!(sys.as_deref(), Some("first\nsecond"));
    assert_eq!(out.len(), 1);
    assert_eq!(out[0]["role"], "user");
}

#[test]
fn mid_conversation_system_stays_in_place_not_in_system() {
    let msgs = vec![
        ChatMessage::system("base prompt"),
        ChatMessage::user("u1"),
        ChatMessage::assistant("a1"),
        ChatMessage::user("u2"),
        ChatMessage::system("reminder note"),
    ];
    let (sys, out) = AnthropicProtocol::convert_messages(&msgs);
    assert_eq!(sys.as_deref(), Some("base prompt"));
    let last = out.last().expect("messages rendered");
    assert_eq!(last["role"], "user");
    let text = last["content"]
        .as_array()
        .expect("user content blocks")
        .iter()
        .filter_map(|b| b["text"].as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("u2"), "{last}");
    assert!(text.contains("reminder note"), "{last}");
}

#[test]
fn ephemeral_reminder_keeps_system_and_prefix_bytes() {
    let base = vec![
        ChatMessage::system("stable system"),
        ChatMessage::user("first"),
        ChatMessage::assistant("answer"),
    ];
    let mut with_reminder = base.clone();
    with_reminder.push(ChatMessage::system_ephemeral("remaining: 42000"));

    let a = proto()
        .build_request(
            &ChatRequest::new(base).with_cache_through(2),
            CallMode::Once,
        )
        .unwrap();
    let b = proto()
        .build_request(
            &ChatRequest::new(with_reminder).with_cache_through(3),
            CallMode::Once,
        )
        .unwrap();

    assert_eq!(a.body["system"], b.body["system"]);
    assert_eq!(a.body["system"], "stable system");

    let am = a.body["messages"].as_array().unwrap();
    let bm = b.body["messages"].as_array().unwrap();
    assert_eq!(
        bm.len(),
        am.len() + 1,
        "reminder rendered as one new message"
    );
    for (x, y) in am.iter().zip(bm.iter()) {
        // The moving breakpoint is not an invalidator; compare the payload
        // without its cache_control marker.
        assert_eq!(
            strip_breakpoint(x),
            strip_breakpoint(y),
            "history prefix must stay byte-identical"
        );
    }
    assert!(
        bm.last().unwrap()["content"][0]["cache_control"].is_object(),
        "the breakpoint stays on the last message after in-place conversion"
    );
}

#[test]
fn breakpoint_stays_on_the_persistent_block_when_an_ephemeral_tail_merges() {
    // The persistent user turn and the transient tail collapse into one
    // converted user message (consecutive-user merge). The marker must sit on
    // the persistent block so the next call — whose tail differs — still hits
    // the whole persistent history.
    let msgs = vec![
        ChatMessage::system("stable system"),
        ChatMessage::user("first"),
        ChatMessage::assistant("answer"),
        ChatMessage::user("persistent last"),
        ChatMessage::user_ephemeral(
            "<reply-language>\nThe user writes in English.\n</reply-language>",
        ),
    ];
    let req = ChatRequest::new(msgs).with_cache_through(3);
    let raw = proto().build_request(&req, CallMode::Once).unwrap();
    let messages = raw.body["messages"].as_array().unwrap();
    let last = messages.last().expect("merged user turn");
    let blocks = last["content"].as_array().expect("block list");
    assert_eq!(blocks.len(), 2, "persistent turn + merged transient tail");
    assert!(
        blocks[0]["cache_control"].is_object(),
        "the breakpoint sits on the persistent block: {last}"
    );
    assert!(
        blocks[1].get("cache_control").is_none(),
        "the transient tail is not the breakpoint: {last}"
    );
}

fn claude_profile() -> ModelProfile {
    use llm_trait::{Capabilities, Protocol, ReasoningMode};
    ModelProfile {
        protocol: Protocol::Anthropic,
        provider_name: "anthropic",
        capabilities: Capabilities {
            supports_streaming: true,
            supports_tools: true,
            supports_vision: true,
            supports_thinking: true,
            max_context_tokens: Some(1_000_000),
            max_output_tokens: Some(16_384),
        },
        reasoning_mode: ReasoningMode::Thinking,
        supported_extra_params: &[],
    }
}

#[test]
fn native_anthropic_marks_a_stable_system_breakpoint_with_the_tail() {
    let proto = AnthropicProtocol::new("sk-test", "claude-sonnet", None)
        .with_model_profile(claude_profile());
    let req = ChatRequest::new(vec![
        ChatMessage::system("stable system"),
        ChatMessage::user("first"),
    ])
    .with_cache_through(1);
    let raw = proto.build_request(&req, CallMode::Once).unwrap();
    let system = raw.body["system"].as_array().expect("system blocks");
    assert_eq!(system[0]["text"], "stable system");
    assert_eq!(system[0]["cache_control"]["type"], "ephemeral");
    let messages = raw.body["messages"].as_array().unwrap();
    assert!(
        messages[0]["content"][0]["cache_control"].is_object(),
        "the moving message breakpoint stays too"
    );
    let markers = raw.body.to_string().matches("cache_control").count();
    assert!(
        markers <= 4,
        "Anthropic allows at most 4 breakpoints, got {markers}"
    );
}

#[test]
fn clipped_provider_keeps_the_plain_string_system() {
    let mut profile = claude_profile();
    profile.provider_name = "minimax";
    let proto =
        AnthropicProtocol::new("sk-test", "MiniMax-M3.1-Flash", None).with_model_profile(profile);
    let req = ChatRequest::new(vec![
        ChatMessage::system("stable system"),
        ChatMessage::user("first"),
    ])
    .with_cache_through(1);
    let raw = proto.build_request(&req, CallMode::Once).unwrap();
    assert_eq!(raw.body["system"], "stable system");
}
