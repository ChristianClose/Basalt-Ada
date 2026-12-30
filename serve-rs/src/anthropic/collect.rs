#[allow(unused_imports)]
use super::*;

/// The default message shell a stream without a `message_start` collects into — with the stop reason
/// the caller's `end_turn` decides.
pub(super) fn default_message(stop_reason: Value) -> Value {
    json!({
        "id": "",
        "type": "message",
        "role": "assistant",
        "model": "",
        "content": [],
        "stop_reason": stop_reason,
        "stop_sequence": null,
        "usage": { "input_tokens": 0, "output_tokens": 0 },
    })
}

/// Append the held text pieces to the open block's `text`/`thinking` member. Mirrors
/// `flush_text_and_thinking` in `anthropic_collect`.
pub(super) fn flush_parts(blocks: &mut [Value], text_parts: &mut Vec<String>, thinking_parts: &mut Vec<String>) {
    let Some(block) = blocks.last_mut() else { return };
    if !text_parts.is_empty() {
        let joined: String = text_parts.concat();
        append_member(block, "text", &joined);
        text_parts.clear();
    }
    if !thinking_parts.is_empty() {
        let joined: String = thinking_parts.concat();
        append_member(block, "thinking", &joined);
        thinking_parts.clear();
    }
}

/// Append text to a block's string member, creating it when the block does not carry one.
pub(super) fn append_member(block: &mut Value, member: &str, text: &str) {
    let current = block.get(member).and_then(Value::as_str).unwrap_or("");
    block[member] = json!(format!("{current}{text}"));
}

/// Take a block's string member without reordering the survivors.
pub(super) fn take_member(block: &mut Value, member: &str) -> String {
    block
        .as_object_mut()
        .and_then(|object| object.shift_remove(member))
        .and_then(|value| value.as_str().map(str::to_string))
        .unwrap_or_default()
}

/// The non-streaming collection of a Messages event stream — the port of `anthropic_collect` in
/// `serve/api/anthropic.py`. Tool-call argument pieces are parsed when their block closes; a call the
/// output ended inside (its JSON incomplete) is dropped rather than served half-built.
pub fn collect(events: &[AnthropicEvent]) -> Value {
    let mut msg: Option<Value> = None;
    let mut blocks: Vec<Value> = Vec::new();
    let mut text_parts: Vec<String> = Vec::new();
    let mut thinking_parts: Vec<String> = Vec::new();
    let mut json_parts: Vec<String> = Vec::new();
    let mut has_json = false;
    // Basalt's logprobs, when the request asked.
    let mut lps: Option<Vec<LpEntry>> = None;
    let mut lps_reasoning: Vec<LpEntry> = Vec::new();
    let mut lps_tools: BTreeMap<usize, Vec<LpEntry>> = BTreeMap::new();
    let mut tool_n: i64 = -1;

    for event in events {
        let value = &event.value;
        match event.name.as_str() {
            "content_block_delta" => {
                let delta = value.get("delta");
                let delta_type = delta.and_then(|delta| delta.get("type")).and_then(Value::as_str);
                let entries = value.get("logprobs");
                match delta_type {
                    Some("text_delta") => {
                        let text = delta.and_then(|delta| delta.get("text")).and_then(Value::as_str).unwrap_or("");
                        if !text.is_empty() {
                            text_parts.push(text.to_string());
                        }
                        // The answer's entries collect into the content list.
                        if entries.is_some() {
                            lps.get_or_insert_with(Vec::new).extend(logprobs::entries_from_json(entries));
                        }
                    }
                    Some("thinking_delta") => {
                        let text =
                            delta.and_then(|delta| delta.get("thinking")).and_then(Value::as_str).unwrap_or("");
                        if !text.is_empty() {
                            thinking_parts.push(text.to_string());
                        }
                        if entries.is_some() {
                            lps_reasoning.extend(logprobs::entries_from_json(entries));
                        }
                    }
                    // input_json_delta pieces: parsed when complete.
                    _ => {
                        has_json = true;
                        let piece =
                            delta.and_then(|delta| delta.get("partial_json")).and_then(Value::as_str).unwrap_or("");
                        if !piece.is_empty() {
                            json_parts.push(piece.to_string());
                        }
                        if entries.is_some() {
                            lps.get_or_insert_with(Vec::new);
                            lps_tools.entry(tool_n.max(0) as usize).or_default().extend(
                                logprobs::entries_from_json(entries),
                            );
                        }
                    }
                }
            }
            "content_block_stop" => {
                if !blocks.is_empty() {
                    if !text_parts.is_empty() || !thinking_parts.is_empty() {
                        flush_parts(&mut blocks, &mut text_parts, &mut thinking_parts);
                    }
                    let held_json = blocks.last().is_some_and(|block| block.get("_json").is_some());
                    if has_json || held_json {
                        // The raw JSON: the held pieces, or the ones a block start parked on the block.
                        let raw = if has_json {
                            let joined: String = json_parts.concat();
                            json_parts.clear();
                            has_json = false;
                            joined
                        } else {
                            take_member(blocks.last_mut().unwrap(), "_json")
                        };
                        let source = if raw.is_empty() { "{}" } else { raw.as_str() };
                        match serde_json::from_str::<Value>(source) {
                            Ok(parsed) => {
                                if let Some(block) = blocks.last_mut() {
                                    block["input"] = parsed;
                                }
                            }
                            // a call the output ended inside: it has no input to give
                            Err(_) => {
                                blocks.pop();
                            }
                        }
                    }
                }
            }
            "content_block_start" => {
                if !blocks.is_empty() {
                    if !text_parts.is_empty() || !thinking_parts.is_empty() {
                        flush_parts(&mut blocks, &mut text_parts, &mut thinking_parts);
                    }
                    if has_json {
                        let joined: String = json_parts.concat();
                        json_parts.clear();
                        has_json = false;
                        if let Some(block) = blocks.last_mut() {
                            block["_json"] = json!(joined);
                        }
                    }
                }
                let mut block = value.get("content_block").cloned().unwrap_or_else(|| json!({}));
                if block.get("type").and_then(Value::as_str) == Some("tool_use") {
                    tool_n += 1;
                }
                if block.get("_json").is_some() {
                    has_json = true;
                    let parked = take_member(&mut block, "_json");
                    if !parked.is_empty() {
                        json_parts.push(parked);
                    }
                }
                blocks.push(block);
            }
            "message_start" => {
                msg = value.get("message").cloned();
            }
            "message_delta" => {
                if let Some(part) = value.get("logprobs") {
                    lps.get_or_insert_with(Vec::new).extend(logprobs::entries_from_json(part.get("content")));
                    let reasoning = part.get("reasoning_content");
                    if reasoning.and_then(Value::as_array).is_some_and(|entries| !entries.is_empty()) {
                        lps_reasoning.extend(logprobs::entries_from_json(reasoning));
                    }
                    if let Some(calls) = part.get("tool_calls").and_then(Value::as_array) {
                        if !calls.is_empty() {
                            for call in calls {
                                let index = call.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                                lps_tools.entry(index).or_default().extend(
                                    logprobs::entries_from_json(call.get("content")),
                                );
                            }
                        }
                    }
                }
                let msg = msg.get_or_insert_with(|| default_message(Value::Null));
                msg["stop_reason"] =
                    value.pointer("/delta/stop_reason").cloned().unwrap_or(Value::Null);
                msg["stop_sequence"] =
                    value.pointer("/delta/stop_sequence").cloned().unwrap_or(Value::Null);
                // The usage update: existing members keep their place, new ones ride at the end.
                if let (Some(usage), Some(update)) = (msg.get_mut("usage"), value.get("usage")) {
                    if let (Some(usage), Some(update)) = (usage.as_object_mut(), update.as_object()) {
                        for (key, entry) in update {
                            usage.insert(key.clone(), entry.clone());
                        }
                    }
                }
                if let Some(timings) = value.get("timings").filter(|timings| is_truthy(timings)) {
                    msg["timings"] = timings.clone();
                }
            }
            // Anything else (a ping, a message_stop) rides through.
            _ => {}
        }
    }
    if !blocks.is_empty() {
        if !text_parts.is_empty() || !thinking_parts.is_empty() {
            flush_parts(&mut blocks, &mut text_parts, &mut thinking_parts);
        }
        let held_json = blocks.last().is_some_and(|block| block.get("_json").is_some());
        if has_json || held_json {
            blocks.pop();
        }
    }
    let mut msg = match msg {
        Some(msg) => msg,
        None => default_message(json!("end_turn")),
    };
    if msg.get("stop_reason") == Some(&Value::Null) || msg.get("stop_reason").is_none() {
        msg["stop_reason"] = json!("end_turn");
    }
    msg["content"] = json!(blocks);
    if let Some(lps) = lps {
        msg["logprobs"] = logprobs::logprobs_part(&lps, &lps_reasoning, &lps_tools);
    }
    msg
}
