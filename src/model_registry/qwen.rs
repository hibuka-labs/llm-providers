//! Qwen (Tongyi Qianwen) model profiles.

use super::ModelProfile;
use llm_trait::{Capabilities, Protocol, ReasoningMode};

fn brand_defaults() -> ModelProfile {
    ModelProfile {
        protocol: Protocol::OpenAi,
        provider_name: "qwen",
        capabilities: Capabilities {
            supports_streaming: true,
            supports_tools: true,
            supports_vision: false,
            supports_thinking: false,
            max_context_tokens: Some(1_000_000),
            max_output_tokens: Some(16_384),
        },
        reasoning_mode: ReasoningMode::None,
        supported_extra_params: &[],
    }
}

pub fn profiles() -> Vec<(&'static str, ModelProfile)> {
    vec![
        ("qwen@openai", brand_defaults()),
        // qwen3.8-flash (2026-12-11, measured via the proxy): answers plain
        // text — no thinking blocks on the anthropic-compatible route — and
        // accepts max_tokens up to at least 131072. The name does NOT match
        // the `qwen-` brand prefix ("qwen3." ≠ "qwen-"), so without this
        // exact entry it falls to the protocol default profile's 16K output
        // ceiling — and phimint's 128K request gets clamped right back to
        // 16K, recreating the MiniMax truncation trap (see minimax.rs).
        (
            "qwen3.8-flash@anthropic",
            ModelProfile {
                protocol: Protocol::Anthropic,
                provider_name: "qwen",
                capabilities: Capabilities {
                    supports_streaming: true,
                    supports_tools: true,
                    supports_vision: false,
                    supports_thinking: false,
                    max_context_tokens: Some(1_000_000),
                    max_output_tokens: Some(128_000),
                },
                reasoning_mode: ReasoningMode::None,
                supported_extra_params: &[],
            },
        ),
        ("qwen-plus@openai", brand_defaults()),
        (
            "qwen-max@openai",
            ModelProfile {
                capabilities: Capabilities {
                    max_output_tokens: Some(32_768),
                    ..brand_defaults().capabilities
                },
                ..brand_defaults()
            },
        ),
        (
            "qwen-vl@openai",
            ModelProfile {
                capabilities: Capabilities {
                    supports_vision: true,
                    ..brand_defaults().capabilities
                },
                ..brand_defaults()
            },
        ),
    ]
}

pub fn brand_prefixes() -> Vec<(&'static str, &'static str)> {
    vec![("qwen-", "qwen")]
}
