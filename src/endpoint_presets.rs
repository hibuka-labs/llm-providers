//! Endpoint presets — the "name → endpoint" half of the provider knowledge.
//!
//! A **data table**, not a code ecosystem: `name → base_url + the API-key
//! environment variable + the recommended model`. Adding a provider is adding
//! one row — no branches, no new modules. This is the product's onboarding
//! last mile ("pick DeepSeek, never copy a URL"), surfaced by the `/model`
//! picker.
//!
//! Division of labor (design: `phimint/notes/competitor-improve/B-llm-provider.md`
//! §3.0): this table names ENDPOINTS only. Behavior differences (wire quirks)
//! live in [`crate::model_registry`] — never here. And the config escape hatch
//! stays open: a hand-written `base_url` in `config.json` always works
//! (custom endpoints and internal proxies ride it), presets are sugar.
//!
//! **Status: experimental / not live-tested.** The rows are wired and
//! mock-tested; live verification is pending (a Gemini account, then the
//! rest on bug report). Docs must say "experimental support", never
//! "supported".
//!
//! The API key never lives in this table — only the environment variable
//! NAME. Consumers write the reference into the config file (the family's
//! `${ENV:VAR}` spelling) and resolve it at provider build, so the secret
//! stays off disk.

/// One endpoint preset row.
pub struct EndpointPreset {
    /// Stable machine id (`gemini`, `azure`, …). Product layers may derive
    /// their own answer keys from it; it is never a model name.
    pub id: &'static str,
    /// Display name — what a picker shows and a human picks.
    pub name: &'static str,
    /// Base URL template. `{deployment}` is filled from [`Self::deployment`];
    /// any other slot (`{resource}`) stays a labeled placeholder the user
    /// edits — their resource name cannot be guessed.
    pub base_url: &'static str,
    /// Environment variable that holds the API key (never the key itself).
    pub api_key_env: &'static str,
    /// The recommended model name — editable at the product layer.
    pub model: &'static str,
    /// The explicit model → deployment mapping for endpoints where the URL's
    /// deployment name is NOT the model name (Azure). Fills the
    /// `{deployment}` slot; `None` for endpoints without the distinction.
    pub deployment: Option<&'static str>,
    /// Wire protocol spelling as it lands in the config file (`openai` /
    /// `anthropic`). Explicit per row so the written config is self-describing.
    pub protocol: &'static str,
    /// Experimental / not live-tested — the honest marking, on the record.
    pub experimental: bool,
}

impl EndpointPreset {
    /// The base URL this row installs: the `{deployment}` slot filled from the
    /// explicit mapping (the URL carries the deployment name — never the
    /// model), every other slot left for the user. Split out as its own value
    /// so the row data stays the single source.
    pub fn resolved_base_url(&self) -> String {
        match self.deployment {
            Some(deployment) => self.base_url.replace("{deployment}", deployment),
            None => self.base_url.to_string(),
        }
    }
}

/// The preset table. The first two rows are the OpenAI-compatible variants
/// this iteration added (B §3.0's pilot pair); the established endpoints
/// follow. Order is table order — presentation is the product layer's call.
pub const PRESETS: &[EndpointPreset] = &[
    EndpointPreset {
        id: "gemini",
        name: "Gemini",
        base_url: "https://generativelanguage.googleapis.com/v1beta/openai",
        api_key_env: "GEMINI_API_KEY",
        model: "gemini-2.5-pro",
        deployment: None,
        protocol: "openai",
        experimental: true,
    },
    EndpointPreset {
        id: "azure",
        name: "Azure OpenAI",
        base_url: "https://{resource}.openai.azure.com/openai/deployments/{deployment}",
        api_key_env: "AZURE_OPENAI_API_KEY",
        model: "gpt-5.4-mini",
        // Azure's portal names a deployment after its model by default — the
        // explicit mapping, editable when the deployment is named otherwise.
        // The body keeps the model name; the URL carries this deployment.
        deployment: Some("gpt-5.4-mini"),
        protocol: "openai",
        experimental: true,
    },
    EndpointPreset {
        id: "openai",
        name: "OpenAI",
        base_url: "https://api.openai.com/v1",
        api_key_env: "OPENAI_API_KEY",
        model: "gpt-5.4-mini",
        deployment: None,
        protocol: "openai",
        experimental: false,
    },
    EndpointPreset {
        id: "deepseek",
        name: "DeepSeek",
        base_url: "https://api.deepseek.com/v1",
        api_key_env: "DEEPSEEK_API_KEY",
        model: "deepseek-chat",
        deployment: None,
        protocol: "openai",
        experimental: false,
    },
    EndpointPreset {
        id: "anthropic",
        name: "Anthropic",
        base_url: "https://api.anthropic.com",
        api_key_env: "ANTHROPIC_API_KEY",
        model: "claude-opus-4",
        deployment: None,
        protocol: "anthropic",
        experimental: false,
    },
    EndpointPreset {
        id: "qwen",
        name: "Qwen",
        base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key_env: "DASHSCOPE_API_KEY",
        model: "qwen-plus",
        deployment: None,
        protocol: "openai",
        experimental: false,
    },
];

/// The row with this id, if the table knows it.
pub fn by_id(id: &str) -> Option<&'static EndpointPreset> {
    PRESETS.iter().find(|p| p.id == id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_registry::ModelRegistry;

    /// protects: every row fills the table's contract — a name, an endpoint,
    /// an environment variable (never a key), a model, a wire spelling — and
    /// the ids are unique so a picker answer can name a row. fails_when: a
    /// row is half-filled, an id collides, or a literal secret creeps into the
    /// table.
    #[test]
    fn every_row_fills_the_contract() {
        let mut ids: Vec<&str> = Vec::new();
        for preset in PRESETS {
            assert!(!preset.name.is_empty(), "{}: name", preset.id);
            assert!(
                preset.base_url.starts_with("https://"),
                "{}: base_url is an endpoint root",
                preset.id
            );
            assert!(
                preset
                    .api_key_env
                    .chars()
                    .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'),
                "{}: api_key_env is a variable NAME, never a key",
                preset.id
            );
            assert!(!preset.model.is_empty(), "{}: model", preset.id);
            assert!(
                matches!(preset.protocol, "openai" | "anthropic"),
                "{}: protocol spelling",
                preset.id
            );
            assert!(!ids.contains(&preset.id), "duplicate id {}", preset.id);
            ids.push(preset.id);
        }
    }

    /// protects: the pilot pair is the table's head two rows and both carry
    /// the honest experimental marking — wired and mock-tested, not
    /// live-verified. fails_when: the pair moves out of the head or a row
    /// claims a verification it does not have.
    #[test]
    fn the_pilot_pair_is_the_head_two_rows_and_marked_experimental() {
        assert_eq!(PRESETS[0].id, "gemini");
        assert_eq!(PRESETS[1].id, "azure");
        assert!(PRESETS[0].experimental && PRESETS[1].experimental);
        assert!(
            PRESETS[2..].iter().all(|p| !p.experimental),
            "the established endpoints make no experimental claim either way"
        );
    }

    /// protects: the Gemini row pins the design's endpoint URL — the
    /// OpenAI-compatible path the existing protocol eats unchanged.
    /// fails_when: the URL drifts from the one the wire tests exercise.
    #[test]
    fn the_gemini_row_pins_the_design_url() {
        let gemini = by_id("gemini").expect("row");
        assert_eq!(
            gemini.resolved_base_url(),
            "https://generativelanguage.googleapis.com/v1beta/openai"
        );
    }

    /// protects: the Azure row's deployment mapping is explicit data — the
    /// URL slot is filled from the mapping and never from the model name, and
    /// the `{resource}` slot survives for the user to edit. fails_when: the
    /// deployment is invented from the model, the mapping is dropped, or the
    /// resource placeholder is filled with fiction.
    #[test]
    fn the_azure_row_maps_deployment_explicitly() {
        let azure = by_id("azure").expect("row");
        let deployment = azure.deployment.expect("the mapping is explicit");
        let url = azure.resolved_base_url();
        assert!(
            url.contains(&format!("/openai/deployments/{deployment}")),
            "the URL carries the mapped deployment: {url}"
        );
        assert!(
            !url.contains("{deployment}"),
            "the slot is filled, not left literal: {url}"
        );
        assert!(
            url.contains("{resource}"),
            "the user's resource is their own to fill: {url}"
        );
    }

    /// protects: recommended models are models the registry knows, so a pick
    /// shows capability facts instead of "unknown". fails_when: a row
    /// recommends a name the registry has never heard of.
    #[test]
    fn recommended_models_are_registry_known() {
        let registry = ModelRegistry::builtin();
        for preset in PRESETS {
            let url = preset.resolved_base_url();
            let known = registry.lookup_known(
                preset.model,
                Some(url.as_str()),
                preset.protocol.parse().ok(),
            );
            assert!(
                known.is_some(),
                "{} recommends unknown model {}",
                preset.id,
                preset.model
            );
        }
    }
}
