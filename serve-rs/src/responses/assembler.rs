#[allow(unused_imports)]
use super::*;

// ------------------------------------------------------------------------------------------------ output -> response

/// The current wall-clock time in whole seconds, as the response's `created_at` / `completed_at`.
pub(super) fn now_epoch() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs() as i64)
}

/// Builds one response's output items and typed events from the service's output events.
///
/// Mirrors the `Assembler` class in `api/responses.py`. The open output item lives as the last entry
/// of `response.output`; `open` says whether one is currently open (Python's `self.item is not None`).
pub struct Assembler {
    pub(super) names: HashMap<String, ToolDecl>,
    pub(super) encrypted: bool,
    pub(super) prompt_tokens: i64,
    pub(super) seq: i64,
    pub(super) open: bool,
    pub(super) chunks: Vec<String>,
    pub(super) call_idx: Option<usize>,
    pub(super) lps: Vec<Value>,
    pub(super) want_lp: bool,
    pub(super) lps_reasoning: Vec<Value>,
    pub(super) lps_tools: HashMap<usize, Vec<Value>>,
    pub(super) calls: Vec<usize>,
    pub(super) summary_channel: bool,
    pub(super) response: Value,
}

impl Assembler {
    /// Build an assembler for one response. `names` is the request's `{template name: (namespace, name, kind)}`;
    /// `rid` overrides the generated response id (tests). Mirrors `Assembler.__init__`.
    pub fn new(
        req: &Value,
        model: &str,
        prompt_tokens: i64,
        names: HashMap<String, ToolDecl>,
        encrypted: bool,
        rid: Option<&str>,
    ) -> Self {
        let want_lp = req.get("_logprobs").map_or(false, |value| !value.is_null());
        Self::new_with_logprobs(req, model, prompt_tokens, names, encrypted, rid, want_lp)
    }

    pub(crate) fn new_with_logprobs(
        req: &Value,
        model: &str,
        prompt_tokens: i64,
        names: HashMap<String, ToolDecl>,
        encrypted: bool,
        rid: Option<&str>,
        want_lp: bool,
    ) -> Self {
        let reasoning = req.get("reasoning").filter(|value| value.is_object());
        let response_id = rid.map(str::to_string).unwrap_or_else(|| new_id("resp"));
        let summary_channel = reasoning
            .and_then(|reasoning| reasoning.get("summary"))
            .and_then(Value::as_str)
            .map_or(false, |summary| SUMMARY_LEVELS.contains(&summary));
        let response = json!({
            "id": response_id,
            "object": "response",
            "created_at": now_epoch(),
            "status": "in_progress",
            "background": false,
            "error": null,
            "incomplete_details": null,
            "instructions": req.get("instructions").cloned().unwrap_or(Value::Null),
            "max_output_tokens": req.get("max_output_tokens").cloned().unwrap_or(Value::Null),
            "model": model,
            "output": [],
            "parallel_tool_calls": req.get("parallel_tool_calls").cloned().unwrap_or(json!(true)),
            "previous_response_id": null,
            "reasoning": {
                "effort": reasoning.and_then(|r| r.get("effort")).cloned().unwrap_or(Value::Null),
                "summary": reasoning.and_then(|r| r.get("summary")).cloned().unwrap_or(Value::Null),
            },
            "store": false,
            "temperature": req.get("temperature").cloned().unwrap_or(Value::Null),
            "text": req.get("text").filter(|value| value.is_object()).cloned()
                .unwrap_or_else(|| json!({"format": {"type": "text"}})),
            "tool_choice": req.get("tool_choice").cloned().unwrap_or(json!("auto")),
            "tools": req.get("tools").filter(|value| is_truthy(value)).cloned()
                .unwrap_or_else(|| json!([])),
            "top_p": req.get("top_p").cloned().unwrap_or(Value::Null),
            "top_logprobs": req.get("top_logprobs").cloned().unwrap_or(Value::Null),
            "truncation": "disabled",
            "usage": null,
            "user": null,
            "metadata": req.get("metadata").filter(|value| is_truthy(value)).cloned()
                .unwrap_or_else(|| json!({})),
        });
        Self {
            names,
            encrypted,
            prompt_tokens,
            seq: 0,
            open: false,
            chunks: Vec::new(),
            call_idx: None,
            lps: Vec::new(),
            want_lp,
            lps_reasoning: Vec::new(),
            lps_tools: HashMap::new(),
            calls: Vec::new(),
            summary_channel,
            response,
        }
    }

    // --- internal state access

    pub(super) fn output_len(&self) -> usize {
        self.response["output"].as_array().map_or(0, |output| output.len())
    }

    pub(super) fn index(&self) -> i64 {
        self.output_len() as i64 - 1
    }

    pub(super) fn output_last(&self) -> Option<&Value> {
        self.response["output"].as_array().and_then(|output| output.last())
    }

    pub(super) fn output_last_mut(&mut self) -> Option<&mut Value> {
        self.response["output"].as_array_mut().and_then(|output| output.last_mut())
    }

    pub(super) fn item_type(&self) -> String {
        self.output_last()
            .and_then(|item| item.get("type"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string()
    }

    pub(super) fn last_id(&self) -> String {
        self.output_last()
            .and_then(|item| item.get("id"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string()
    }

    // --- events

    /// One typed event: `{"type": kind, "sequence_number": seq, ...data}`. Mirrors `Assembler.event`.
    pub(super) fn event(&mut self, kind: &str, data: Value) -> Value {
        let mut event = json!({"type": kind, "sequence_number": self.seq});
        if let (Some(target), Some(source)) = (event.as_object_mut(), data.as_object()) {
            for (key, value) in source {
                target.insert(key.clone(), value.clone());
            }
        }
        self.seq += 1;
        event
    }

    /// Materialize buffered deltas into the open item. Mirrors `Assembler._flush_text`.
    pub(super) fn flush_text(&mut self) {
        if self.chunks.is_empty() || !self.open {
            return;
        }
        let chunk = self.chunks.concat();
        self.chunks.clear();
        let kind = self.item_type();
        match kind.as_str() {
            "message" | "reasoning" => {
                let use_summary = kind == "reasoning" && self.summary_channel;
                let current = {
                    let Some(item) = self.output_last() else { return };
                    let part = if use_summary {
                        item.get("summary").and_then(Value::as_array).and_then(|parts| parts.first())
                    } else {
                        item.get("content").and_then(Value::as_array).and_then(|parts| parts.first())
                    };
                    part.and_then(|part| part.get("text")).and_then(Value::as_str).unwrap_or("").to_string()
                };
                let merged = if current.is_empty() { chunk } else { format!("{current}{chunk}") };
                if let Some(item) = self.output_last_mut() {
                    let part = if use_summary {
                        item.get_mut("summary").and_then(Value::as_array_mut).and_then(|parts| parts.first_mut())
                    } else {
                        item.get_mut("content").and_then(Value::as_array_mut).and_then(|parts| parts.first_mut())
                    };
                    if let Some(part) = part {
                        part["text"] = json!(merged);
                    }
                }
            }
            "function_call" => {
                let current = self
                    .output_last()
                    .and_then(|item| item.get("arguments"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let merged = if current.is_empty() { chunk } else { format!("{current}{chunk}") };
                if let Some(item) = self.output_last_mut() {
                    item["arguments"] = json!(merged);
                }
            }
            _ => {}
        }
    }

    /// A reasoning delta on the channel the request asked for. Mirrors `Assembler._reasoning_delta`.
    pub(super) fn reasoning_delta(&mut self, item_id: &str, delta: &str, logprobs: Option<Value>) -> Value {
        let mut data = if self.summary_channel {
            json!({"item_id": item_id, "output_index": self.index(), "summary_index": 0, "delta": delta})
        } else {
            json!({"item_id": item_id, "output_index": self.index(), "content_index": 0, "delta": delta})
        };
        if let Some(logprobs) = logprobs {
            data["logprobs"] = logprobs;
        }
        let kind = if self.summary_channel {
            "response.reasoning_summary_text.delta"
        } else {
            "response.reasoning_text.delta"
        };
        self.event(kind, data)
    }

    /// A deep copy of the response with buffered deltas flushed. Mirrors `Assembler.snapshot`.
    pub fn snapshot(&mut self) -> Value {
        self.flush_text();
        self.response.clone()
    }

    /// The opening events. Mirrors `Assembler.start`.
    pub fn start(&mut self) -> Vec<Value> {
        let first = self.snapshot();
        let created = self.event("response.created", json!({"response": first}));
        let second = self.snapshot();
        let in_progress = self.event("response.in_progress", json!({"response": second}));
        vec![created, in_progress]
    }

    /// A keep-alive event; SSE comments would not reset a client's idle timer. Mirrors `Assembler.in_progress`.
    #[allow(dead_code)] // staged: the responses assembler's keep-alive event rides the streaming wiring.
    pub fn in_progress(&mut self) -> Value {
        let response = self.snapshot();
        self.event("response.in_progress", json!({"response": response}))
    }

    /// Append and open an output item, emitting its `added` events. Mirrors `Assembler._open`.
    pub(super) fn open_item(&mut self, item: Value) -> Vec<Value> {
        let mut out = Vec::new();
        self.response["output"].as_array_mut().unwrap().push(item);
        self.open = true;
        self.chunks.clear();
        self.call_idx = None;
        let item_type = self.item_type();
        if self.want_lp
            && matches!(item_type.as_str(), "reasoning" | "function_call" | "custom_tool_call" | "tool_search_call")
        {
            self.output_last_mut().unwrap()["logprobs"] = json!([]);
            if item_type != "reasoning" {
                self.call_idx = Some(self.calls.len());
                self.calls.push(self.output_len() - 1);
            }
        }
        let added = self.event(
            "response.output_item.added",
            json!({"output_index": self.index(), "item": self.output_last().unwrap().clone()}),
        );
        out.push(added);
        if item_type == "message" {
            let part = json!({"type": "output_text", "text": "", "annotations": [], "logprobs": []});
            self.output_last_mut().unwrap()["content"]
                .as_array_mut()
                .unwrap()
                .push(part.clone());
            out.push(self.event(
                "response.content_part.added",
                json!({
                    "item_id": self.last_id(),
                    "output_index": self.index(),
                    "content_index": 0,
                    "part": part,
                }),
            ));
        }
        out
    }

    /// Close the open item, emitting its `done` events. Mirrors `Assembler.close`.
    pub(super) fn close(&mut self, status: &str) -> Vec<Value> {
        let mut out = Vec::new();
        if !self.open {
            return out;
        }
        self.flush_text();
        let call_idx = self.call_idx.take();
        self.open = false;
        let at = self.index();
        if let Some(item) = self.output_last_mut() {
            item["status"] = json!(status);
        }
        if let Some(call_idx) = call_idx {
            if let Some(held) = self.lps_tools.remove(&call_idx) {
                if !held.is_empty() {
                    if let Some(entries) = self
                        .output_last_mut()
                        .and_then(|item| item.get_mut("logprobs"))
                        .and_then(Value::as_array_mut)
                    {
                        entries.extend(held);
                    }
                }
            }
        }
        let item_type = self.item_type();
        match item_type.as_str() {
            "message" => {
                let item_id = self.last_id();
                if !self.lps.is_empty() {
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
                    out.push(self.event(
                        "response.output_text.delta",
                        json!({"item_id": item_id, "output_index": at, "content_index": 0, "delta": "", "logprobs": held}),
                    ));
                }
                let (text, logprobs) = self
                    .output_last()
                    .and_then(|item| item.get("content"))
                    .and_then(Value::as_array)
                    .and_then(|content| content.first())
                    .map_or((String::new(), json!([])), |part| {
                        (
                            part.get("text").and_then(Value::as_str).unwrap_or("").to_string(),
                            part.get("logprobs").cloned().unwrap_or_else(|| json!([])),
                        )
                    });
                out.push(self.event(
                    "response.output_text.done",
                    json!({"item_id": item_id, "output_index": at, "content_index": 0, "text": text, "logprobs": logprobs}),
                ));
                let part = self
                    .output_last()
                    .and_then(|item| item.get("content"))
                    .and_then(Value::as_array)
                    .and_then(|content| content.first())
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                out.push(self.event(
                    "response.content_part.done",
                    json!({"item_id": item_id, "output_index": at, "content_index": 0, "part": part}),
                ));
            }
            "reasoning" => {
                let item_id = self.last_id();
                if self.want_lp && !self.lps_reasoning.is_empty() {
                    let held = std::mem::take(&mut self.lps_reasoning);
                    if let Some(entries) = self
                        .output_last_mut()
                        .and_then(|item| item.get_mut("logprobs"))
                        .and_then(Value::as_array_mut)
                    {
                        entries.extend(held.iter().cloned());
                    }
                    out.push(self.reasoning_delta(&item_id, "", Some(Value::Array(held))));
                }
                let text = self.output_last().map_or(String::new(), |item| {
                    let part = if self.summary_channel {
                        item.get("summary").and_then(Value::as_array).and_then(|parts| parts.first())
                    } else {
                        item.get("content").and_then(Value::as_array).and_then(|parts| parts.first())
                    };
                    part.and_then(|part| part.get("text")).and_then(Value::as_str).unwrap_or("").to_string()
                });
                if self.summary_channel {
                    out.push(self.event(
                        "response.reasoning_summary_text.done",
                        json!({"item_id": item_id, "output_index": at, "summary_index": 0, "text": text.clone()}),
                    ));
                    let part = self
                        .output_last()
                        .and_then(|item| item.get("summary"))
                        .and_then(Value::as_array)
                        .and_then(|parts| parts.first())
                        .cloned()
                        .unwrap_or_else(|| json!({}));
                    out.push(self.event(
                        "response.reasoning_summary_part.done",
                        json!({"item_id": item_id, "output_index": at, "summary_index": 0, "part": part}),
                    ));
                } else {
                    out.push(self.event(
                        "response.reasoning_text.done",
                        json!({"item_id": item_id, "output_index": at, "content_index": 0, "text": text.clone()}),
                    ));
                }
                if self.encrypted {
                    let payload = py_json_dump(&json!({"text": text}));
                    let encoded = base64::engine::general_purpose::STANDARD.encode(payload.as_bytes());
                    if let Some(item) = self.output_last_mut() {
                        item["encrypted_content"] = json!(format!("{ENCRYPTED_PREFIX}{encoded}"));
                    }
                }
            }
            "function_call" => {
                let (item_id, name, arguments) = self.output_last().map_or(
                    (String::new(), String::new(), json!("")),
                    |item| {
                        (
                            item.get("id").and_then(Value::as_str).unwrap_or("").to_string(),
                            item.get("name").and_then(Value::as_str).unwrap_or("").to_string(),
                            item.get("arguments").cloned().unwrap_or_else(|| json!("")),
                        )
                    },
                );
                out.push(self.event(
                    "response.function_call_arguments.done",
                    json!({"item_id": item_id, "output_index": at, "name": name, "arguments": arguments}),
                ));
            }
            "custom_tool_call" => {
                let (item_id, input) = self.output_last().map_or(
                    (String::new(), json!("")),
                    |item| {
                        (
                            item.get("id").and_then(Value::as_str).unwrap_or("").to_string(),
                            item.get("input").cloned().unwrap_or_else(|| json!("")),
                        )
                    },
                );
                out.push(self.event(
                    "response.custom_tool_call_input.done",
                    json!({"item_id": item_id, "output_index": at, "input": input}),
                ));
            }
            _ => {}
        }
        let item = self.output_last().cloned().unwrap_or_else(|| json!({}));
        out.push(self.event("response.output_item.done", json!({"output_index": at, "item": item})));
        out
    }

    /// A generated token's logprobs. Mirrors `Assembler.logprob`.
    #[allow(dead_code)] // staged: the assembler's logprob capture rides the streaming wiring.
    pub fn logprob(&mut self, channel: &str, entry: Value, index: Option<usize>) {
        match channel {
            "content" => self.lps.push(entry),
            "reasoning" => self.lps_reasoning.push(entry),
            _ => {
                let index = index.unwrap_or(0);
                self.lps_tools.entry(index).or_default().push(entry);
            }
        }
    }
}
