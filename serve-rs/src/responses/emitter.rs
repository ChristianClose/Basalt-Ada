#[allow(unused_imports)]
use super::*;

impl Assembler {
    /// Fold one output event into the response. Mirrors `Assembler.feed`.
    pub fn feed(&mut self, ev: &Event) -> Vec<Value> {
        let mut out = Vec::new();
        match ev.kind {
            EventKind::Reasoning => {
                if ev.text.is_empty() {
                    return out;
                }
                let is_reasoning = self.open && self.item_type() == "reasoning";
                if !is_reasoning {
                    out.extend(self.close("completed"));
                    let mut item = json!({"id": new_id("rs"), "type": "reasoning", "status": "in_progress", "summary": []});
                    if self.summary_channel {
                        item["summary"].as_array_mut().unwrap().push(json!({"type": "summary_text", "text": ""}));
                    } else {
                        item["content"] = json!([{"type": "reasoning_text", "text": ""}]);
                    }
                    out.extend(self.open_item(item));
                    if self.summary_channel {
                        let part = self
                            .output_last()
                            .and_then(|item| item.get("summary"))
                            .and_then(Value::as_array)
                            .and_then(|parts| parts.first())
                            .cloned()
                            .unwrap_or_else(|| json!({}));
                        out.push(self.event(
                            "response.reasoning_summary_part.added",
                            json!({"item_id": self.last_id(), "output_index": self.index(), "summary_index": 0, "part": part}),
                        ));
                    }
                }
                self.chunks.push(ev.text.clone());
                let mut extra: Option<Value> = None;
                if self.want_lp {
                    let held = std::mem::take(&mut self.lps_reasoning);
                    if !held.is_empty() {
                        if let Some(entries) = self
                            .output_last_mut()
                            .and_then(|item| item.get_mut("logprobs"))
                            .and_then(Value::as_array_mut)
                        {
                            entries.extend(held.iter().cloned());
                        }
                    }
                    extra = Some(Value::Array(held));
                }
                let item_id = self.last_id();
                out.push(self.reasoning_delta(&item_id, &ev.text, extra));
            }
            EventKind::Content => {
                if ev.text.is_empty() {
                    return out;
                }
                let is_message = self.open && self.item_type() == "message";
                if !is_message {
                    out.extend(self.close("completed"));
                    out.extend(self.open_item(json!({
                        "id": new_id("msg"),
                        "type": "message",
                        "status": "in_progress",
                        "role": "assistant",
                        "content": [],
                    })));
                }
                self.chunks.push(ev.text.clone());
                let held = if !self.lps.is_empty() {
                    let held = std::mem::take(&mut self.lps);
                    if let Some(entries) = self
                        .output_last_mut()
                        .and_then(|item| item.get_mut("content"))
                        .and_then(Value::as_array_mut)
                        .and_then(|content| content.first_mut())
                        .and_then(|part| part.get_mut("logprobs"))
                        .and_then(Value::as_array_mut)
                    {
                        entries.extend(held.iter().cloned());
                    }
                    held
                } else {
                    Vec::new()
                };
                let item_id = self.last_id();
                out.push(self.event(
                    "response.output_text.delta",
                    json!({"item_id": item_id, "output_index": self.index(), "content_index": 0, "delta": ev.text, "logprobs": held}),
                ));
            }
            EventKind::ToolStart => {
                out.extend(self.close("completed"));
                let item = self.call_item(ev);
                out.extend(self.open_item(item));
            }
            EventKind::ToolArgs => {
                let Some(call) = ev.call.as_ref() else { return out };
                let matches = self.open
                    && self.output_last().map_or(false, |item| {
                        item.get("call_id").and_then(Value::as_str) == Some(call.id.as_str())
                    });
                if !matches {
                    return out;
                }
                if self.item_type() == "function_call" {
                    if !ev.text.is_empty() {
                        self.chunks.push(ev.text.clone());
                    }
                    let mut extra: Option<Value> = None;
                    if let Some(call_idx) = self.call_idx {
                        let held = self.lps_tools.remove(&call_idx).unwrap_or_default();
                        if !held.is_empty() {
                            if let Some(entries) = self
                                .output_last_mut()
                                .and_then(|item| item.get_mut("logprobs"))
                                .and_then(Value::as_array_mut)
                            {
                                entries.extend(held.iter().cloned());
                            }
                        }
                        extra = Some(Value::Array(held));
                    }
                    let item_id = self.last_id();
                    let mut data = json!({"item_id": item_id, "output_index": self.index(), "delta": ev.text});
                    if let Some(logprobs) = extra {
                        data["logprobs"] = logprobs;
                    }
                    out.push(self.event("response.function_call_arguments.delta", data));
                }
            }
            EventKind::ToolCall => {
                let Some(call) = ev.call.as_ref() else { return out };
                let matches = self.open
                    && self.output_last().map_or(false, |item| {
                        item.get("call_id").and_then(Value::as_str) == Some(call.id.as_str())
                    });
                if !matches {
                    out.extend(self.close("completed"));
                    let item = self.call_item(ev);
                    out.extend(self.open_item(item));
                    if self.item_type() == "function_call" {
                        let arguments = py_json_dump(&Value::Object(call.arguments.clone()));
                        self.output_last_mut().unwrap()["arguments"] = json!(arguments.clone());
                        let item_id = self.last_id();
                        out.push(self.event(
                            "response.function_call_arguments.delta",
                            json!({"item_id": item_id, "output_index": self.index(), "delta": arguments}),
                        ));
                    }
                }
                let item_type = self.item_type();
                if item_type == "tool_search_call" {
                    let arguments = search_arguments(Some(&Value::Object(call.arguments.clone())));
                    self.output_last_mut().unwrap()["arguments"] = arguments;
                }
                if item_type == "custom_tool_call" {
                    let value = call.arguments.get("input").cloned();
                    let input = match &value {
                        Some(Value::String(text)) => text.clone(),
                        _ => py_json_dump(&Value::Object(call.arguments.clone())),
                    };
                    self.output_last_mut().unwrap()["input"] = json!(input.clone());
                    let item_id = self.last_id();
                    out.push(self.event(
                        "response.custom_tool_call_input.delta",
                        json!({"item_id": item_id, "output_index": self.index(), "delta": input}),
                    ));
                }
                out.extend(self.close("completed"));
            }
        }
        out
    }

    /// The call item a tool event opens. Mirrors `Assembler._call_item`.
    pub(super) fn call_item(&self, ev: &Event) -> Value {
        let Some(call) = ev.call.as_ref() else {
            return json!({"id": new_id("fc"), "type": "function_call", "status": "in_progress", "call_id": "", "name": "", "arguments": ""});
        };
        let (namespace, name, kind) = self
            .names
            .get(&call.name)
            .cloned()
            .unwrap_or((None, call.name.clone(), "function".to_string()));
        let mut item = match kind.as_str() {
            "custom" => json!({
                "id": new_id("ctc"),
                "type": "custom_tool_call",
                "status": "in_progress",
                "call_id": call.id,
                "name": name,
                "input": "",
            }),
            "tool_search" => json!({
                "id": new_id("tsc"),
                "type": "tool_search_call",
                "status": "in_progress",
                "call_id": call.id,
                "execution": "client",
                "arguments": {},
            }),
            _ => json!({
                "id": new_id("fc"),
                "type": "function_call",
                "status": "in_progress",
                "call_id": call.id,
                "name": name,
                "arguments": "",
            }),
        };
        if let Some(namespace) = namespace.filter(|namespace| !namespace.is_empty()) {
            item["namespace"] = json!(namespace);
        }
        item
    }

    /// Close open items, then complete the response or mark a cut-off reply incomplete. Mirrors `Assembler.finish`.
    pub fn finish(&mut self, done: &Value) -> Vec<Value> {
        let mut out = Vec::new();
        let length = done.get("finish").and_then(Value::as_str) == Some("length");
        let unfinished = self.open
            && matches!(self.item_type().as_str(), "function_call" | "custom_tool_call" | "tool_search_call");
        out.extend(self.close(if length || unfinished { "incomplete" } else { "completed" }));
        if !self.lps.is_empty() {
            let held = std::mem::take(&mut self.lps);
            if let Some(output) = self.response["output"].as_array_mut() {
                if let Some(index) = output.iter().rposition(|item| {
                    item.get("type").and_then(Value::as_str) == Some("message")
                }) {
                    if let Some(entries) = output[index]
                        .get_mut("content")
                        .and_then(Value::as_array_mut)
                        .and_then(|content| content.first_mut())
                        .and_then(|part| part.get_mut("logprobs"))
                        .and_then(Value::as_array_mut)
                    {
                        entries.extend(held);
                    }
                }
            }
        }
        if !self.lps_reasoning.is_empty() {
            let held = std::mem::take(&mut self.lps_reasoning);
            if self.want_lp {
                if let Some(output) = self.response["output"].as_array_mut() {
                    if let Some(index) = output.iter().rposition(|item| {
                        item.get("type").and_then(Value::as_str) == Some("reasoning")
                    }) {
                        if let Some(entries) = output[index]
                            .get_mut("logprobs")
                            .and_then(Value::as_array_mut)
                        {
                            entries.extend(held);
                        }
                    }
                }
            }
        }
        let mut keys: Vec<usize> = self.lps_tools.keys().copied().collect();
        keys.sort_unstable();
        for key in keys {
            if let Some(entries) = self.lps_tools.get(&key).cloned() {
                if key < self.calls.len() {
                    let output_index = self.calls[key];
                    if let Some(entries_slot) = self
                        .response["output"]
                        .as_array_mut()
                        .and_then(|output| output.get_mut(output_index))
                        .and_then(|item| item.get_mut("logprobs"))
                        .and_then(Value::as_array_mut)
                    {
                        entries_slot.extend(entries);
                    }
                }
            }
        }
        self.lps_tools.clear();
        let completion_tokens = done.get("completion_tokens").and_then(Value::as_i64).unwrap_or(0);
        let prompt = done.get("prompt_tokens").and_then(Value::as_i64).unwrap_or(self.prompt_tokens);
        let reused = done.get("reused").and_then(Value::as_i64).unwrap_or(0);
        let reasoning_tokens = done.get("reasoning_tokens").and_then(Value::as_i64).unwrap_or(0);
        self.response["usage"] = json!({
            "input_tokens": prompt,
            "input_tokens_details": {"cached_tokens": reused.min(prompt)},
            "output_tokens": completion_tokens,
            "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
            "total_tokens": prompt + completion_tokens,
        });
        if let Some(wrap_up) = done.get("reasoning_wrap_up").filter(|value| is_truthy(value)) {
            self.response["usage"]["output_tokens_details"]["reasoning_wrap_up"] = wrap_up.clone();
        }
        if length || unfinished {
            self.response["status"] = json!("incomplete");
            if length {
                self.response["incomplete_details"] = json!({"reason": "max_output_tokens"});
            }
            let response = self.snapshot();
            out.push(self.event("response.incomplete", json!({"response": response})));
            return out;
        }
        self.response["status"] = json!("completed");
        self.response["completed_at"] = json!(now_epoch());
        let response = self.snapshot();
        out.push(self.event("response.completed", json!({"response": response})));
        out
    }

    /// response.failed: an error after the stream started (the HTTP status is already sent). Mirrors `Assembler.failed`.
    pub fn failed(&mut self, message: &str, code: &str) -> Value {
        if self.open {
            self.flush_text();
            if let Some(item) = self.output_last_mut() {
                item["status"] = json!("incomplete");
            }
            self.open = false;
            self.call_idx = None;
        }
        self.response["status"] = json!("failed");
        self.response["error"] = json!({"code": code, "message": message});
        let response = self.snapshot();
        self.event("response.failed", json!({"response": response}))
    }
}

/// The non-streaming answer: the latest response object in `events` (None if none was emitted). Mirrors `collect`.
pub fn collect(events: &[Value]) -> Option<Value> {
    let mut last = None;
    for event in events {
        if let Some(object) = event.as_object() {
            if let Some(response) = object.get("response") {
                last = Some(response.clone());
            }
        }
    }
    last
}
