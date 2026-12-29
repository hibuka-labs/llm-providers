//! Cache accounting for the OpenAI dialect (`usage_from_json`): which wire
//! spellings map to `cache_read_tokens`, and why `cache_creation_tokens` has
//! no spelling to map here.

use super::*;

#[test]
fn openrouter_usage_populates_cache_read_tokens_end_to_end() {
    let body = serde_json::json!({
        "choices": [{"message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "prompt_tokens_details": {"cached_tokens": 6}
        }
    });
    let resp = OpenAiProtocol::parse_openai_response(serde_json::to_vec(&body).unwrap().as_slice())
        .unwrap();
    assert_eq!(resp.usage.cache_read_tokens, Some(6));
}

#[test]
fn cache_read_tokens_falls_back_to_deepseek_prompt_cache_hit() {
    let usage = response::usage_from_json(&serde_json::json!({
        "prompt_cache_hit_tokens": 6,
        "prompt_cache_miss_tokens": 4
    }));
    assert_eq!(usage.cache_read_tokens, Some(6));
}

#[test]
fn cache_read_tokens_prefer_the_openai_spellings_over_deepseek() {
    let usage = response::usage_from_json(&serde_json::json!({
        "prompt_tokens_details": {"cached_tokens": 3},
        "cache_read_tokens": 2,
        "prompt_cache_hit_tokens": 1
    }));
    assert_eq!(
        usage.cache_read_tokens,
        Some(3),
        "detail pair leads the chain"
    );

    let usage = response::usage_from_json(&serde_json::json!({
        "cache_read_tokens": 2,
        "prompt_cache_hit_tokens": 1
    }));
    assert_eq!(
        usage.cache_read_tokens,
        Some(2),
        "cache_read_tokens is read before the DeepSeek counter"
    );
}

#[test]
fn cache_creation_tokens_have_no_openai_dialect_spelling() {
    // DeepSeek's `prompt_cache_miss_tokens` counts uncached input, not a
    // cache write — mapping it would report a write that never happened.
    let usage = response::usage_from_json(&serde_json::json!({
        "prompt_cache_hit_tokens": 6,
        "prompt_cache_miss_tokens": 4
    }));
    assert_eq!(usage.cache_creation_tokens, None);
}
