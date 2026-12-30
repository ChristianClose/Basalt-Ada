#[allow(unused_imports)]
use super::*;

impl Monitor {
    /// Fold one streamed chunk into the record. Python's `_eat`.
    #[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this records a response item.
    pub fn eat(&self, record: &RecordHandle, api: &str, item: &Value) {
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut usage: Option<Value> = None;
        let mut timings: Option<Value> = None;
        // (slot, id, name, arguments fragment, whole)
        let mut calls: Vec<(SlotKey, Option<String>, Option<String>, String, bool)> = Vec::new();

        if api == "openai" {
            if let Some(item_obj) = item.as_object() {
                let choice = item_obj
                    .get("choices")
                    .and_then(Value::as_array)
                    .and_then(|a| a.first())
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                let delta = choice
                    .as_object()
                    .and_then(|c| c.get("delta"))
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default();
                content = delta
                    .get("content")
                    .filter(|v| truthy(v))
                    .map(py_str)
                    .unwrap_or_default();
                reasoning = delta
                    .get("reasoning_content")
                    .filter(|v| truthy(v))
                    .map(py_str)
                    .unwrap_or_default();
                usage = item_obj.get("usage").cloned();
                timings = item_obj.get("timings").cloned();
                if let Some(parts) = delta.get("tool_calls").and_then(Value::as_array) {
                    for part in parts {
                        let part_obj = part.as_object();
                        let index = part_obj
                            .and_then(|p| p.get("index"))
                            .map(slot_key)
                            .unwrap_or(SlotKey::Index(0));
                        let id = part_obj
                            .and_then(|p| p.get("id"))
                            .filter(|v| truthy(v))
                            .map(py_str);
                        let fn_obj = part_obj.and_then(|p| p.get("function")).and_then(Value::as_object);
                        let name = fn_obj
                            .and_then(|f| f.get("name"))
                            .filter(|v| truthy(v))
                            .map(py_str);
                        let args = fn_obj
                            .and_then(|f| f.get("arguments"))
                            .filter(|v| truthy(v))
                            .map(py_str)
                            .unwrap_or_default();
                        calls.push((index, id, name, args, false));
                    }
                }
            }
        } else if api == "anthropic" {
            // A two-element `[name, data]` array stands in for Python's `(name, data)` tuple.
            if let Some(arr) = item.as_array() {
                if arr.len() == 2 {
                    let name_ev = arr[0].as_str().unwrap_or("");
                    let data = &arr[1];
                    let data_obj = data.as_object();
                    let delta = data_obj
                        .and_then(|d| d.get("delta"))
                        .and_then(Value::as_object)
                        .cloned()
                        .unwrap_or_default();
                    let kind = delta.get("type").and_then(Value::as_str).unwrap_or("");
                    if kind == "text_delta" {
                        content = delta
                            .get("text")
                            .filter(|v| truthy(v))
                            .map(py_str)
                            .unwrap_or_default();
                    } else if kind == "thinking_delta" {
                        reasoning = delta
                            .get("thinking")
                            .filter(|v| truthy(v))
                            .map(py_str)
                            .unwrap_or_default();
                    } else if kind == "input_json_delta" {
                        let index = data_obj
                            .and_then(|d| d.get("index"))
                            .map(slot_key)
                            .unwrap_or(SlotKey::Index(0));
                        let args = delta
                            .get("partial_json")
                            .filter(|v| truthy(v))
                            .map(py_str)
                            .unwrap_or_default();
                        calls.push((index, None, None, args, false));
                    }
                    let block = data_obj
                        .and_then(|d| d.get("content_block"))
                        .and_then(Value::as_object)
                        .cloned()
                        .unwrap_or_default();
                    if name_ev == "content_block_start"
                        && block.get("type").and_then(Value::as_str) == Some("tool_use")
                    {
                        let index = data_obj
                            .and_then(|d| d.get("index"))
                            .map(slot_key)
                            .unwrap_or(SlotKey::Index(0));
                        let id = block.get("id").filter(|v| truthy(v)).map(py_str);
                        let name = block.get("name").filter(|v| truthy(v)).map(py_str);
                        calls.push((index, id, name, String::new(), false));
                    }
                    if name_ev == "message_delta" {
                        usage = data_obj.and_then(|d| d.get("usage")).cloned();
                    }
                }
            }
        } else if api == "responses" {
            if let Some(item_obj) = item.as_object() {
                let kind = item_obj.get("type").and_then(Value::as_str).unwrap_or("");
                if kind == "response.output_text.delta" {
                    content = item_obj
                        .get("delta")
                        .filter(|v| truthy(v))
                        .map(py_str)
                        .unwrap_or_default();
                } else if kind == "response.reasoning_text.delta"
                    || kind == "response.reasoning_summary_text.delta"
                {
                    reasoning = item_obj
                        .get("delta")
                        .filter(|v| truthy(v))
                        .map(py_str)
                        .unwrap_or_default();
                } else if kind == "response.output_item.added"
                    && item_obj
                        .get("item")
                        .and_then(Value::as_object)
                        .map_or(false, |it| {
                            it.get("type").and_then(Value::as_str) == Some("function_call")
                        })
                {
                    let it = item_obj.get("item").and_then(Value::as_object).cloned().unwrap();
                    let index = item_obj
                        .get("output_index")
                        .map(slot_key)
                        .unwrap_or_else(|| {
                            it.get("id").map(slot_key).unwrap_or(SlotKey::Index(0))
                        });
                    let id = it
                        .get("call_id")
                        .filter(|v| truthy(v))
                        .or_else(|| it.get("id").filter(|v| truthy(v)))
                        .map(py_str);
                    let name = it.get("name").filter(|v| truthy(v)).map(py_str);
                    calls.push((index, id, name, String::new(), false));
                } else if kind == "response.function_call_arguments.delta" {
                    let index = item_obj
                        .get("output_index")
                        .map(slot_key)
                        .unwrap_or_else(|| {
                            item_obj.get("item_id").map(slot_key).unwrap_or(SlotKey::Index(0))
                        });
                    let args = item_obj
                        .get("delta")
                        .filter(|v| truthy(v))
                        .map(py_str)
                        .unwrap_or_default();
                    calls.push((index, None, None, args, false));
                } else if kind == "response.output_item.done"
                    && item_obj
                        .get("item")
                        .and_then(Value::as_object)
                        .map_or(false, |it| {
                            it.get("type").and_then(Value::as_str) == Some("function_call")
                        })
                {
                    let it = item_obj.get("item").and_then(Value::as_object).cloned().unwrap();
                    let index = item_obj
                        .get("output_index")
                        .map(slot_key)
                        .unwrap_or_else(|| {
                            it.get("id").map(slot_key).unwrap_or(SlotKey::Index(0))
                        });
                    let id = it
                        .get("call_id")
                        .filter(|v| truthy(v))
                        .or_else(|| it.get("id").filter(|v| truthy(v)))
                        .map(py_str);
                    let name = it.get("name").filter(|v| truthy(v)).map(py_str);
                    let args = argument_text(it.get("arguments").unwrap_or(&Value::Null));
                    calls.push((index, id, name, args, true));
                } else if kind == "response.completed" || kind == "response.incomplete" {
                    usage = item_obj
                        .get("response")
                        .and_then(Value::as_object)
                        .and_then(|r| r.get("usage"))
                        .cloned();
                }
            }
        }

        if content.is_empty()
            && reasoning.is_empty()
            && usage.is_none()
            && timings.is_none()
            && calls.is_empty()
        {
            return;
        }
        let _g = self.lock.lock().unwrap();
        let mut rec = record.lock().unwrap();
        if !calls.is_empty() {
            for (slot, call_id, name, arguments, whole) in &calls {
                self.call_inner(
                    &mut rec,
                    slot.clone(),
                    call_id.as_deref(),
                    name.as_deref(),
                    arguments,
                    *whole,
                );
            }
        }
        if !content.is_empty() || !reasoning.is_empty() {
            if rec.bufs.is_none() {
                let (output, reasoning, calls) =
                    (rec.output.clone(), rec.reasoning.clone(), rec.tool_calls.clone());
                rec.bufs = Some(Bufs::new(self.chars, &output, &reasoning, &calls));
            }
            let (out_cut, reason_cut);
            {
                let bufs = rec.bufs.as_mut().unwrap();
                out_cut = !content.is_empty() && bufs.output.append(&content);
                reason_cut = !reasoning.is_empty() && bufs.reasoning.append(&reasoning);
            }
            if out_cut {
                rec.output_truncated = true;
            }
            if reason_cut {
                rec.reasoning_truncated = true;
            }
        }
        if let Some(u) = usage {
            if truthy(&u) {
                rec.usage = u;
            }
        }
        if let Some(t) = timings {
            if truthy(&t) {
                rec.timings = t;
            }
        }
        if rec.first_token_s.is_none() && (!content.is_empty() || !reasoning.is_empty() || !calls.is_empty())
        {
            rec.first_token_s = Some(round3(rec.clock.elapsed().as_secs_f64()));
            rec.state = "generating".to_string();
        }
    }

    /// The handler's JSON reply for the request in flight, if any: raw body, status, usage and
    /// errors. Python's `json`.
    #[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this records a JSON reply.
    pub fn json(&self, code: i64, obj: &Value) {
        let record = match self.trace_get() {
            Some(r) => r,
            None => return,
        };
        let raw = serde_json::to_string(obj).unwrap_or_else(|_| py_str(obj));
        let (body, cut) = truncate(&raw, self.chars);
        let mut error: Option<Value> = None;
        if code >= 400 {
            if let Some(o) = obj.as_object() {
                if let Some(detail) = o.get("error") {
                    if let Some(d) = detail.as_object() {
                        let message = d
                            .get("message")
                            .filter(|v| truthy(v))
                            .or_else(|| d.get("type").filter(|v| truthy(v)))
                            .map(py_str)
                            .unwrap_or_else(|| "error".to_string());
                        error = Some(json!({ "message": message }));
                    } else if truthy(detail) {
                        error = Some(json!({ "message": py_str(detail) }));
                    }
                }
            }
        }
        let _g = self.lock.lock().unwrap();
        let mut rec = record.lock().unwrap();
        rec.http_status = Some(code);
        rec.response = body;
        rec.response_truncated = cut;
        if let Some(e) = error {
            rec.error = Some(e);
            rec.state = "error".to_string();
        }
        if let Some(o) = obj.as_object() {
            if rec.tool_calls.is_empty() {
                for (n, (call_id, name, arguments)) in replied_calls(obj).iter().enumerate() {
                    let name_or_tool = name
                        .as_deref()
                        .filter(|s| !s.is_empty())
                        .unwrap_or("tool");
                    self.call_inner(
                        &mut rec,
                        SlotKey::Index(n as i64),
                        call_id.as_deref(),
                        Some(name_or_tool),
                        arguments,
                        true,
                    );
                }
            }
            if o.get("usage").map_or(false, |u| u.is_object()) {
                rec.usage = o.get("usage").cloned().unwrap();
            }
            if o.get("timings").map_or(false, |t| t.is_object()) {
                rec.timings = o.get("timings").cloned().unwrap();
            }
        }
    }

    // ------------------------------------------------------------------ read side

    /// This model's records, newest first.
    pub fn snapshot(&self) -> Value {
        let _g = self.lock.lock().unwrap();
        let in_flight = self.host.live_reqs();
        let requests: Vec<Value> = self
            .records
            .lock()
            .unwrap()
            .iter()
            .rev()
            .map(|r| {
                let rec = r.lock().unwrap();
                summary(&rec)
            })
            .collect();
        json!({ "requests": requests, "in_flight": in_flight })
    }

    /// With an id, that one record in full, or None.
    pub fn snapshot_id(&self, request_id: &str) -> Option<Value> {
        let _g = self.lock.lock().unwrap();
        for r in self.records.lock().unwrap().iter().rev() {
            if r.lock().unwrap().id == request_id {
                let mut rec = r.lock().unwrap();
                return Some(detail(&mut rec));
            }
        }
        None
    }

    // Python's `Monitor.summary(record)` / `Monitor.detail(record)` instance methods: lock, then
    // the record's summary/detail. The handler calls these; no pure test does, so they read as
    // dead until p4-handler wires them up.
    #[allow(dead_code)]
    pub fn summary(&self, record: &RecordHandle) -> Value {
        let _g = self.lock.lock().unwrap();
        summary(&record.lock().unwrap())
    }

    #[allow(dead_code)]
    pub fn detail(&self, record: &RecordHandle) -> Value {
        let _g = self.lock.lock().unwrap();
        detail(&mut record.lock().unwrap())
    }
}
