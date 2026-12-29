use serde_json::Value;

use llm_trait::{ChatResponse, FinishReason, LlmError, ToolCall, UsageInfo};

use super::OpenAiProtocol;

/// The usage object of a response body, under either known spelling: the
/// OpenAI `usage` key or the Gemini-native `usageMetadata` one
/// (`model_registry::gemini` owns the quirk table).
pub(super) fn usage_object(json: &Value) -> Option<&Value> {
    json.get("usage")
        .or_else(|| json.get(crate::model_registry::gemini::USAGE_OBJECT_ALIAS))
}

/// Parse a usage object into [`UsageInfo`], normalizing the two known field
/// spellings: the OpenAI names are canonical (including the nested detail
/// pairs), and the Gemini-native flat names
/// (`model_registry::gemini::USAGE_FIELD_ALIASES`) fill in what the canonical
/// spelling leaves absent. A response may mix spellings; each field resolves
/// independently and never fabricates a count the payload did not carry.
pub(super) fn usage_from_json(u: &Value) -> UsageInfo {
    UsageInfo {
        prompt_tokens: num(u, "prompt_tokens"),
        completion_tokens: num(u, "completion_tokens"),
        total_tokens: num(u, "total_tokens"),
        reasoning_tokens: u
            .get("completion_tokens_details")
            .and_then(|d| d.get("reasoning_tokens"))
            .and_then(|t| t.as_u64())
            .map(|n| n as u32)
            .or_else(|| num(u, "reasoning_tokens")),
        // OpenAI caches the prompt prefix automatically — there is no
        // request-side marker to send — but the hit count comes back
        // here. `None` when the provider omits the detail object.
        cache_read_tokens: u
            .get("prompt_tokens_details")
            .and_then(|d| d.get("cached_tokens"))
            .and_then(|t| t.as_u64())
            .map(|n| n as u32)
            .or_else(|| num(u, "cache_read_tokens"))
            // DeepSeek's native spelling (and some OpenRouter providers).
            // `prompt_cache_miss_tokens` is uncached input, not a cache write,
            // so it maps to nothing here.
            .or_else(|| num(u, "prompt_cache_hit_tokens")),
        // OpenAI's implicit cache has no write counter.
        cache_creation_tokens: None,
    }
}

/// One usage count: the canonical OpenAI name first, then the alias table's
/// spelling for the same field.
fn num(u: &Value, canonical: &str) -> Option<u32> {
    let direct = u.get(canonical).and_then(|t| t.as_u64());
    let aliased = crate::model_registry::gemini::USAGE_FIELD_ALIASES
        .iter()
        .find(|(_, target)| *target == canonical)
        .and_then(|(alias, _)| u.get(*alias).and_then(|t| t.as_u64()));
    direct.or(aliased).map(|n| n as u32)
}

/// The reasoning of one message or stream delta, whichever spelling the
/// dialect carries: DeepSeek's `reasoning_content`, OpenRouter's `reasoning`
/// string, or OpenRouter's `reasoning_details` parts — in that precedence.
/// The non-empty guard is kept per spelling: an empty one never shadows a
/// populated lower-precedence spelling.
pub(super) fn reasoning_from(value: &Value) -> Option<String> {
    if let Some(s) = value.get("reasoning_content").and_then(|r| r.as_str())
        && !s.is_empty()
    {
        return Some(s.to_string());
    }
    if let Some(s) = value.get("reasoning").and_then(|r| r.as_str())
        && !s.is_empty()
    {
        return Some(s.to_string());
    }
    reasoning_details_text(value)
}

/// `reasoning_details` joined from its text parts (a bare string part, or an
/// object's `text` field — encrypted parts carry no text). The parts are
/// fragments of one stream, so they concatenate without a separator.
fn reasoning_details_text(value: &Value) -> Option<String> {
    let joined: String = value
        .get("reasoning_details")?
        .as_array()?
        .iter()
        .filter_map(|part| {
            part.as_str()
                .or_else(|| part.get("text").and_then(|t| t.as_str()))
        })
        .collect();
    if joined.is_empty() {
        None
    } else {
        Some(joined)
    }
}

impl OpenAiProtocol {
    /// Parse a non-streaming OpenAI response into ChatResponse.
    pub(super) fn parse_openai_response(body: &[u8]) -> Result<ChatResponse, LlmError> {
        let json: Value = serde_json::from_slice(body)
            .map_err(|e| LlmError::llm(format!("Failed to parse response: {e}")))?;

        if let Some(error) = json.get("error") {
            let msg = error
                .get("message")
                .and_then(|m| m.as_str())
                .unwrap_or("unknown error");
            let err_type = error
                .get("type")
                .and_then(|t| t.as_str())
                .unwrap_or("api_error");
            return Err(LlmError::llm(format!("{err_type}: {msg}")));
        }

        let choice = json
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|arr| arr.first())
            .ok_or_else(|| LlmError::llm("No choices in response"))?;

        let message = choice
            .get("message")
            .ok_or_else(|| LlmError::llm("No message in choice"))?;

        let content = message
            .get("content")
            .and_then(|c| c.as_str())
            .unwrap_or("")
            .to_string();

        // Extract reasoning (for o1/o3-style, DeepSeek and OpenRouter models)
        let reasoning_content = reasoning_from(message);

        let tool_calls = message
            .get("tool_calls")
            .and_then(|tc| tc.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|tc| {
                        let id = tc.get("id")?.as_str()?.to_string();
                        let function = tc.get("function")?;
                        let name = function.get("name")?.as_str()?.to_string();
                        let arguments = function
                            .get("arguments")
                            .and_then(|a| a.as_str())
                            .unwrap_or("{}")
                            .to_string();
                        Some(ToolCall {
                            id,
                            name,
                            arguments,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();

        let usage = usage_object(&json).map(usage_from_json).unwrap_or_default();

        let finish_reason = choice
            .get("finish_reason")
            .and_then(|r| r.as_str())
            .map(|r| match r {
                "stop" => FinishReason::Stop,
                "length" => FinishReason::Length,
                "tool_calls" => FinishReason::ToolCalls,
                "content_filter" => FinishReason::ContentFilter,
                other => FinishReason::Other(other.to_string()),
            })
            .unwrap_or(FinishReason::Stop);

        Ok(ChatResponse {
            content,
            reasoning_content,
            thinking_signature: None, // OpenAI doesn't use thinking signatures
            tool_calls,
            usage,
            finish_reason,
            raw: Some(json),
        })
    }
}
