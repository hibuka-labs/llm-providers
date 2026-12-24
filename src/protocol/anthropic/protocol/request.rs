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
fn mark_cache_break(msg: &mut Value) -> bool {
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
        true
    } else {
        false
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
        let (system, mut messages, mut marked) =
            Self::convert_messages_with_breakpoint(&request.messages, request.cache_through);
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

        // Cache breakpoint: the converter marked the last content block of
        // the caller's `cache_through` message (original `request.messages`
        // index) before consecutive-message merging. That ordering matters:
        // an ephemeral request-local tail appended after the persistent
        // history (language anchor, late notice, budget reminder) merges into
        // the same converted user message, so the marker must sit on the
        // persistent block — the next call's prefix is the persistent history
        // plus a fresh tail. Without a boundary-carrying message (folded
        // leading System, or no messages) fall back to the last converted
        // message, then to the last tool definition.
        if request.cache_through.is_some() && !marked {
            if let Some(msg) = messages.last_mut() {
                marked = mark_cache_break(msg);
            }
            if !marked && let Some(obj) = tools.last_mut().and_then(Value::as_object_mut) {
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
            // A stable breakpoint on the system block caches the static
            // tools+system prefix independently of the moving message
            // breakpoint: if the message tail ever rewrites, the shared prefix
            // still hits. Block form is native-Anthropic only (Claude-
            // compatible endpoints keep the plain string form), and nothing is
            // marked when the caller makes no cache claim.
            let native_system_blocks = self
                .profile
                .as_ref()
                .is_some_and(|p| p.provider_name == "anthropic");
            if native_system_blocks && request.cache_through.is_some() {
                body["system"] = serde_json::json!([{
                    "type": "text",
                    "text": sys,
                    "cache_control": {"type": "ephemeral"}
                }]);
            } else {
                body["system"] = Value::String(sys);
            }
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
    ///
    /// Only the **leading contiguous** `System` messages fold into the
    /// top-level `system` prompt. The top-level system sits at the front of
    /// the cached prefix: hoisting a later `System` message there (an
    /// ephemeral reminder, a rotation note, a late notice) rewrites the bytes
    /// ahead of the whole conversation and invalidates every cached turn.
    /// Later `System` messages are rendered in place as a user text block
    /// instead, so appends stay append-only.
    #[cfg(any(test, feature = "fuzzing"))]
    pub(super) fn convert_messages(messages: &[ChatMessage]) -> (Option<String>, Vec<Value>) {
        let (system, merged, _) = Self::convert_messages_with_breakpoint(messages, None);
        (system, merged)
    }

    /// [`Self::convert_messages`] plus cache-breakpoint placement: when
    /// `cache_through` names an original message index, the last content block
    /// produced by that message is marked `cache_control` **before** the
    /// consecutive-message merge runs, so a merged tail appended later never
    /// moves the marker off the persistent history. Returns whether a marker
    /// was placed.
    fn convert_messages_with_breakpoint(
        messages: &[ChatMessage],
        cache_through: Option<usize>,
    ) -> (Option<String>, Vec<Value>, bool) {
        let boundary = cache_through.map(|n| n.min(messages.len().saturating_sub(1)));
        let mut marked = false;
        let mut system_prompt: Option<String> = None;
        let mut result: Vec<Value> = Vec::new();
        // True until the first non-System message is rendered: only Systems
        // seen while this holds belong in the top-level `system` field.
        let mut leading = true;

        for (idx, msg) in messages.iter().enumerate() {
            let at_boundary = boundary == Some(idx);
            match msg {
                ChatMessage::System { content, .. } if leading => match &mut system_prompt {
                    Some(existing) => {
                        existing.push('\n');
                        existing.push_str(content);
                    }
                    None => {
                        system_prompt = Some(content.clone());
                    }
                },
                ChatMessage::System { content, .. } => {
                    // Mid-conversation System: keep it where it is. A role
                    // "user" text block is the portable in-place carrier
                    // (the consecutive-user merge below folds it into its
                    // neighbouring user turn, exactly like any appended
                    // user content).
                    let mut value = serde_json::json!({
                        "role": "user",
                        "content": [{
                            "type": "text",
                            "text": content
                        }]
                    });
                    if at_boundary {
                        marked |= mark_cache_break(&mut value);
                    }
                    result.push(value);
                }
                ChatMessage::User {
                    content, images, ..
                } => {
                    leading = false;
                    let mut blocks = vec![serde_json::json!({
                        "type": "text",
                        "text": content
                    })];

                    for img in images {
                        blocks.push(image_block(img));
                    }

                    let mut value = serde_json::json!({
                        "role": "user",
                        "content": blocks
                    });
                    if at_boundary {
                        marked |= mark_cache_break(&mut value);
                    }
                    result.push(value);
                }
                ChatMessage::Assistant {
                    content,
                    reasoning_content,
                    thinking_signature,
                    tool_calls,
                } => {
                    leading = false;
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
                        let mut value = serde_json::json!({
                            "role": "assistant",
                            "content": blocks
                        });
                        if at_boundary {
                            marked |= mark_cache_break(&mut value);
                        }
                        result.push(value);
                    }
                }
                ChatMessage::Tool {
                    tool_call_id,
                    content,
                    images,
                    ..
                } => {
                    leading = false;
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
                    let mut value = serde_json::json!({
                        "role": "user",
                        "content": [{
                            "type": "tool_result",
                            "tool_use_id": tool_call_id,
                            "content": body
                        }]
                    });
                    if at_boundary {
                        marked |= mark_cache_break(&mut value);
                    }
                    result.push(value);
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

        (system_prompt, merged, marked)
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
