use serde_json::Value;

use llm_trait::{ChatMessage, ChatRequest, ImageAttachment, LlmError, ReasoningSpec};

use super::AnthropicProtocol;

/// One attachment → one Anthropic `image` content block. The same shape
/// wherever a picture rides a message: a user turn or a tool_result.
/// Mark a message's last content block as a cache breakpoint.
///
/// `cache_control: {"type": "ephemeral"}` is Anthropic's "cache the prefix up
/// to and including this block" marker. One marker is enough: the cache covers
/// everything before the LAST marked block, so marking the caller's
/// `cache_through` message captures the system prompt and tool definitions too.
fn mark_cache_break(msg: &mut Value) {
    if let Some(obj) = msg
        .get_mut("content")
        .and_then(Value::as_array_mut)
        .and_then(|b| b.last_mut())
        .and_then(Value::as_object_mut)
    {
        obj.insert(
            "cache_control".to_string(),
            serde_json::json!({"type": "ephemeral"}),
        );
    }
}

fn image_block(img: &ImageAttachment) -> Value {
    match img {
        ImageAttachment::Url { url, .. } => serde_json::json!({
            "type": "image",
            "source": { "type": "url", "url": url }
        }),
        ImageAttachment::Base64 {
            data, media_type, ..
        } => {
            let media_type = media_type.as_deref().unwrap_or("image/jpeg");
            serde_json::json!({
                "type": "image",
                "source": { "type": "base64", "media_type": media_type, "data": data }
            })
        }
    }
}

impl AnthropicProtocol {
    /// Build Anthropic MessagesRequest from ChatRequest.
    pub(super) fn build_anthropic_request(
        &self,
        request: &ChatRequest,
        stream: bool,
    ) -> Result<Value, LlmError> {
        let (system, messages) = Self::convert_messages(&request.messages);
        let mut tools = Self::convert_tools(&request.tools);

        tracing::debug!(
            model = %self.model,
            msg_count = messages.len(),
            tool_count = tools.len(),
            has_system = system.is_some(),
            has_reasoning = request.reasoning.is_some(),
            stream = stream,
            "building Anthropic request"
        );

        // Priority: user config > profile > default — but the MODEL'S ceiling
        // wins over both.
        //
        // The user's number may be lower (they mean it) or higher (they set a
        // generous cap for long reasoning). Higher is only meaningful up to
        // what the model accepts: asking a 16K-output model for 128K is a
        // provider-side 400, not a bigger budget. So: take the user's number
        // when they set one, otherwise the profile's, then CLAMP to the
        // profile's advertised ceiling.
        //
        // 2026-12-11: phimint raised its cap to 128K for coding work
        // (a reasoning model's thinking must fit before the answer does), and
        // MiniMax-M3.1-Flash's thinking ate the whole 24K cap and the
        // response was truncated into "reasoning only" (finish_reason
        // max_tokens) — which the react loop read as a degenerate turn.
        let requested_max_tokens = if self.max_tokens != 16_384 {
            // User explicitly set max_tokens — it wins over the profile.
            self.max_tokens
        } else {
            // User didn't set explicitly, use profile value or default
            self.profile
                .as_ref()
                .and_then(|p| p.capabilities.max_output_tokens)
                .unwrap_or(self.max_tokens)
        };
        let effective_max_tokens = match self
            .profile
            .as_ref()
            .and_then(|p| p.capabilities.max_output_tokens)
        {
            Some(ceiling) => requested_max_tokens.min(ceiling),
            None => requested_max_tokens,
        };

        // Use request.model if specified, otherwise use default model
        let effective_model = request.model.as_deref().unwrap_or(&self.model);

        // Cache breakpoint: mark the last content block of the caller's
        // `cache_through` message. Anthropic caches the request prefix up to
        // the LAST marked block, so one marker covers the system prompt, the
        // tool definitions and every message before it — the whole stable
        // prefix the caller claimed. No messages means the prefix is the tools,
        // and the marker goes on the last of those.
        let mut messages = messages;
        if let Some(through) = request.cache_through {
            let target = through.min(messages.len().saturating_sub(1));
            if let Some(msg) = messages.get_mut(target) {
                mark_cache_break(msg);
            } else if let Some(obj) = tools.last_mut().and_then(Value::as_object_mut) {
                obj.insert(
                    "cache_control".to_string(),
                    serde_json::json!({"type": "ephemeral"}),
                );
            }
        }

        let mut body = serde_json::json!({
            "model": effective_model,
            "max_tokens": effective_max_tokens,
            "messages": messages,
            "stream": stream,
        });

        if let Some(sys) = system {
            body["system"] = Value::String(sys);
        }

        if !tools.is_empty() {
            body["tools"] = serde_json::to_value(&tools)
                .map_err(|e| LlmError::llm(format!("Failed to serialize tools: {e}")))?;
            body["tool_choice"] = serde_json::json!({"type": "auto"});
        }

        // Handle reasoning: only send if profile says this model supports Thinking mode
        if let Some(ref rc) = request.reasoning
            && let Some(ref profile) = self.profile
        {
            let spec = rc.to_spec(profile.reasoning_mode);
            tracing::debug!(
                model = %self.model,
                reasoning_mode = ?profile.reasoning_mode,
                spec = ?spec,
                "Anthropic reasoning config resolved"
            );
            if let ReasoningSpec::Thinking { budget_tokens } = spec {
                let budget = budget_tokens as u32;
                body["thinking"] = serde_json::json!({
                    "type": "enabled",
                    "budget_tokens": budget
                });
                if budget >= effective_max_tokens {
                    tracing::warn!(
                        budget_tokens = budget,
                        original_max_tokens = self.max_tokens,
                        "budget_tokens >= max_tokens, auto-increasing max_tokens to budget+1"
                    );
                    body["max_tokens"] = Value::Number((budget + 1).into());
                }
            }
        }

        Ok(body)
    }

    /// Convert ChatMessages to Anthropic message format.
    pub(super) fn convert_messages(messages: &[ChatMessage]) -> (Option<String>, Vec<Value>) {
        let mut system_prompt: Option<String> = None;
        let mut result: Vec<Value> = Vec::new();

        for msg in messages {
            match msg {
                ChatMessage::System { content, .. } => match &mut system_prompt {
                    Some(existing) => {
                        existing.push('\n');
                        existing.push_str(content);
                    }
                    None => {
                        system_prompt = Some(content.clone());
                    }
                },
                ChatMessage::User {
                    content, images, ..
                } => {
                    let mut blocks = vec![serde_json::json!({
                        "type": "text",
                        "text": content
                    })];

                    for img in images {
                        blocks.push(image_block(img));
                    }

                    result.push(serde_json::json!({
                        "role": "user",
                        "content": blocks
                    }));
                }
                ChatMessage::Assistant {
                    content,
                    reasoning_content,
                    thinking_signature,
                    tool_calls,
                } => {
                    let mut blocks = Vec::new();

                    // Replay the prior thinking: without it every turn is
                    // amnesiac and re-derives the whole mechanism (the 8x
                    // "let me understand the bug" tax). The signature rides
                    // only when the provider issued one (Anthropic does;
                    // deepseek-via-proxy does not) — its absence must not
                    // drop the thinking.
                    if let Some(thinking) =
                        reasoning_content.as_ref().filter(|t| !t.trim().is_empty())
                    {
                        let mut block = serde_json::json!({
                            "type": "thinking",
                            "thinking": thinking,
                        });
                        if let Some(sig) = thinking_signature {
                            block["signature"] = serde_json::Value::String(sig.clone());
                        }
                        blocks.push(block);
                    }

                    if let Some(text) = content.as_ref().filter(|t| !t.is_empty()) {
                        blocks.push(serde_json::json!({
                            "type": "text",
                            "text": text
                        }));
                    }

                    if let Some(tc) = tool_calls {
                        for t in tc {
                            let input: Value = serde_json::from_str(&t.arguments)
                                .unwrap_or(Value::Object(Default::default()));
                            blocks.push(serde_json::json!({
                                "type": "tool_use",
                                "id": t.id,
                                "name": t.name,
                                "input": input
                            }));
                        }
                    }

                    if !blocks.is_empty() {
                        result.push(serde_json::json!({
                            "role": "assistant",
                            "content": blocks
                        }));
                    }
                }
                ChatMessage::Tool {
                    tool_call_id,
                    content,
                    images,
                    ..
                } => {
                    // A tool_result's content may be a block list, so the
                    // pictures a tool handed back travel beside its words —
                    // the model looks at them in the same turn as the result.
                    let body = if images.is_empty() {
                        serde_json::Value::String(content.clone())
                    } else {
                        let mut blocks = vec![serde_json::json!({
                            "type": "text",
                            "text": content
                        })];
                        for img in images {
                            blocks.push(image_block(img));
                        }
                        serde_json::Value::Array(blocks)
                    };
                    result.push(serde_json::json!({
                        "role": "user",
                        "content": [{
                            "type": "tool_result",
                            "tool_use_id": tool_call_id,
                            "content": body
                        }]
                    }));
                }
                ChatMessage::Custom { .. } => {
                    // Custom messages are metadata-only, not forwarded to LLM
                }
            }
        }

        // Merge consecutive same-role messages
        let mut merged: Vec<Value> = Vec::with_capacity(result.len());
        for msg in result {
            let role = msg.get("role").and_then(|r| r.as_str()).unwrap_or("");

            let can_merge = if let Some(prev) = merged.last() {
                let prev_role = prev.get("role").and_then(|r| r.as_str()).unwrap_or("");
                // Merge consecutive user or assistant messages
                (role == "user" && prev_role == "user")
                    || (role == "assistant" && prev_role == "assistant")
            } else {
                false
            };

            if can_merge
                && let Some(prev) = merged.last_mut()
                && let (Some(prev_content), Some(new_content)) = (
                    prev.get_mut("content").and_then(|c| c.as_array_mut()),
                    msg.get("content").and_then(|c| c.as_array()),
                )
            {
                prev_content.extend(new_content.iter().cloned());
                continue;
            }

            merged.push(msg);
        }

        (system_prompt, merged)
    }

    /// Convert OpenAI-style tools to Anthropic tool format.
    pub(super) fn convert_tools(tools: &[Value]) -> Vec<Value> {
        tools
            .iter()
            .filter_map(|tool| {
                let func = tool.get("function")?;
                let name = func.get("name")?.as_str()?;
                let description = func
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let input_schema = func
                    .get("parameters")
                    .cloned()
                    .unwrap_or_else(|| serde_json::json!({"type": "object"}));
                Some(serde_json::json!({
                    "name": name,
                    "description": description,
                    "input_schema": input_schema
                }))
            })
            .collect()
    }
}
