//! MiniMax model profiles (Anthropic-compatible endpoint).
//!
//! Facts this file encodes, all measured or documented upstream:
//!
//! - The Anthropic-compatible endpoint serves **MiniMax-M3.1-Flash** and
//!   **MiniMax-M3** only (llm-proxy/.env: "Anthropic 兼容接口仅支持
//!   MiniMax-M3.1-Flash / MiniMax-M3 两个模型").
//! - **MiniMax-M3.1-Flash forces thinking on.** `{"type":"disabled"}` is
//!   rejected upstream with a 400, and omitting the field does NOT turn it
//!   off — the endpoint reads the missing field as "keep thinking". So a
//!   phimint run against it can only lower the thinking budget, never
//!   disable thinking.
//! - **MiniMax-M3 defaults thinking off** and opens it with
//!   `{"type":"adaptive"}`.
//! - Output ceiling: 131072 was accepted upstream (2026-12-11, measured via
//!   the proxy); 128_000 is what phimint asks for, below that.
//!
//! Why the entry exists at all: without one the model fell back to the
//! Anthropic default profile, which says 16_384 output — and phimint's
//! generous cap was then overridden by that fallback. The 2026-12-11
//! MiniMax runs truncated at 24_576 with `finish_reason: max_tokens`,
//! which the react loop read as a degenerate "reasoning only" turn.
//!
//! Note the OpenAI endpoint is NOT covered here: the Anthropic-compatible
//! one is what the proxy routes (ROUTE_MINIMAX=minimax-*), and the model
//! names arrive with their own capitalisation.

use super::ModelProfile;
use llm_trait::{Capabilities, Protocol, ReasoningMode};

fn anthropic_defaults(reasoning_mode: ReasoningMode) -> ModelProfile {
    ModelProfile {
        protocol: Protocol::Anthropic,
        provider_name: "minimax",
        capabilities: Capabilities {
            supports_streaming: true,
            supports_tools: true,
            supports_vision: false,
            supports_thinking: true,
            max_context_tokens: Some(1_000_000),
            // Measured: the endpoint accepted max_tokens=131072 (2026-12-11).
            max_output_tokens: Some(128_000),
        },
        reasoning_mode,
        supported_extra_params: &[],
    }
}

pub fn profiles() -> Vec<(&'static str, ModelProfile)> {
    vec![
        // M3.1-Flash: thinking is forced on and cannot be switched off.
        (
            "MiniMax-M3.1-Flash@anthropic",
            anthropic_defaults(ReasoningMode::Thinking),
        ),
        // M3: thinking off by default, opened with {"type":"adaptive"}.
        (
            "MiniMax-M3@anthropic",
            anthropic_defaults(ReasoningMode::Thinking),
        ),
    ]
}

/// Brand prefixes for the fallback chain. The proxy's route glob is
/// `minimax-*` (lowercase); the model names arrive capitalised
/// (`MiniMax-M3.1-Flash`), so both spellings are listed.
pub fn brand_prefixes() -> Vec<(&'static str, &'static str)> {
    vec![("MiniMax", "minimax"), ("minimax-", "minimax")]
}
