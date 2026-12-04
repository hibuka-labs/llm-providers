//! Gemini model profiles — the Google Gemini family behind its
//! OpenAI-compatible endpoint.
//!
//! `base_url = https://generativelanguage.googleapis.com/v1beta/openai`
//! speaks the OpenAI Chat Completions dialect through
//! [`OpenAiProtocol`](crate::OpenAiProtocol)
//! (factory path unchanged — no new protocol module). This module is the
//! family's difference profile: the quirks half of the knowledge lives here
//! (see `model_registry`), never in the endpoint preset table
//! (`crate::endpoint_presets`), which only maps name → endpoint.
//!
//! # Known wire differences — **experimental, not live-tested**
//!
//! Verified against a live account is pending (design:
//! `phimint/notes/competitor-improve/B-llm-provider.md` §3.0 — wire-and-merge
//! now, verify later, fix the rest on bug report). Three axes are known to
//! differ from plain OpenAI:
//!
//! 1. **usage field names** — the Gemini family spells token counts in two
//!    dialects: the OpenAI `usage` object (`prompt_tokens`, …) and the native
//!    `usageMetadata` object (`promptTokenCount`, `candidatesTokenCount`,
//!    `cachedContentTokenCount`, `thoughtsTokenCount`). Which spelling the
//!    OpenAI-compatible endpoint emits is unverified, so the wire parser
//!    normalizes BOTH — [`USAGE_FIELD_ALIASES`] is the table it consults and
//!    the mock-wire tests pin both directions.
//! 2. **system instruction** — the native API carries instructions in a
//!    dedicated `systemInstruction` slot and the compat layer is documented to
//!    transcribe `system` messages into it. We emit plain `system` roles and
//!    transcribe nothing; if a live report shows the endpoint mishandling
//!    them, the fix lands here.
//! 3. **tool schema dialect** — Gemini's function parameters accept a strict
//!    JSON Schema subset (e.g. `additionalProperties` is rejected). The fix is
//!    the schema-dialect layer (a per-provider accepted-subset), which is
//!    trigger-gated in the B design: it ships when a real schema 400 pins the
//!    exact rejections. Nothing is stripped speculatively.

use super::ModelProfile;
use llm_trait::{Capabilities, Protocol, ReasoningMode};

/// Usage-object field aliases: the Gemini-native spelling → the canonical
/// OpenAI spelling the parser stores in [`llm_trait::UsageInfo`]. Consumed by
/// the OpenAI wire parser as the fallback dialect: a response speaking either
/// spelling parses to the same numbers. Top-level names — the native
/// `usageMetadata` object carries them flat, where OpenAI nests the detail
/// pairs (`completion_tokens_details.reasoning_tokens`,
/// `prompt_tokens_details.cached_tokens`).
pub const USAGE_FIELD_ALIASES: &[(&str, &str)] = &[
    ("promptTokenCount", "prompt_tokens"),
    ("candidatesTokenCount", "completion_tokens"),
    ("totalTokenCount", "total_tokens"),
    ("cachedContentTokenCount", "cache_read_tokens"),
    ("thoughtsTokenCount", "reasoning_tokens"),
];

/// The native usage OBJECT key, where OpenAI spells it `usage`.
pub const USAGE_OBJECT_ALIAS: &str = "usageMetadata";

fn brand_defaults() -> ModelProfile {
    ModelProfile {
        protocol: Protocol::OpenAi,
        provider_name: "gemini",
        capabilities: Capabilities {
            supports_streaming: true,
            supports_tools: true,
            supports_vision: true,
            supports_thinking: true,
            max_context_tokens: Some(1_000_000),
            max_output_tokens: Some(65_536),
        },
        // The compat layer's `reasoning_effort` mapping to a thinking budget is
        // unverified — nothing reasoning-shaped is sent until a live account
        // confirms it (thinking itself runs at the model's default budget).
        reasoning_mode: ReasoningMode::None,
        supported_extra_params: &[],
    }
}

pub fn profiles() -> Vec<(&'static str, ModelProfile)> {
    vec![
        ("gemini@openai", brand_defaults()),
        ("gemini-2.5-pro@openai", brand_defaults()),
        (
            "gemini-2.5-flash@openai",
            ModelProfile {
                capabilities: Capabilities {
                    max_output_tokens: Some(65_536),
                    ..brand_defaults().capabilities
                },
                ..brand_defaults()
            },
        ),
    ]
}

pub fn brand_prefixes() -> Vec<(&'static str, &'static str)> {
    vec![("gemini-", "gemini")]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// protects: the alias table maps every native spelling to a canonical
    /// UsageInfo field the parser knows. fails_when: an alias points at a name
    /// the parser never reads (the difference silently half-works).
    #[test]
    fn usage_aliases_point_at_canonical_fields() {
        let canonical = [
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "cache_read_tokens",
            "reasoning_tokens",
        ];
        for (alias, target) in USAGE_FIELD_ALIASES {
            assert!(
                canonical.contains(target),
                "{alias} maps to unknown field {target}"
            );
            assert!(!alias.is_empty(), "an alias must name a wire field");
        }
    }
}
