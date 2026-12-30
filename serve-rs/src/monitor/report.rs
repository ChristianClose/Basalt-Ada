#[allow(unused_imports)]
use super::*;

/// Wraps an API's chunks, recording each as it passes. Python's `capture` generator.
#[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this accumulates a streamed reply.
pub struct Capture<'a> {
    pub(super) mon: &'a Monitor,
    pub(super) api: &'a str,
    pub(super) items: Box<dyn Iterator<Item = Value> + 'a>,
    pub(super) record: Option<RecordHandle>,
    pub(super) finished: bool,
}

impl<'a> Iterator for Capture<'a> {
    type Item = Value;

    fn next(&mut self) -> Option<Value> {
        if let Some(item) = self.items.next() {
            if let Some(record) = &self.record {
                if !item.is_null() {
                    self.mon.eat(record, self.api, &item);
                }
            }
            Some(item)
        } else {
            None
        }
    }
}

impl Drop for Capture<'_> {
    fn drop(&mut self) {
        if !self.finished {
            self.finished = true;
            if let Some(record) = &self.record {
                let _g = self.mon.lock.lock().unwrap();
                let mut rec = record.lock().unwrap();
                flush(&mut rec, false);
            }
        }
    }
}

/// Materialise buffered stream chunks into the record; the lock is held. Python's `_flush`.
#[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this materialises the buffers into a record.
pub(super) fn flush(rec: &mut Record, final_: bool) {
    if let Some(bufs) = rec.bufs.as_mut() {
        rec.output = bufs.output.text();
        rec.reasoning = bufs.reasoning.text();
        for (call, buf) in rec.tool_calls.iter_mut().zip(bufs.calls.iter_mut()) {
            call.arguments = buf.text();
        }
        if final_ {
            rec.bufs = None;
            rec.slots.clear();
        }
    }
}

/// (id, name, arguments) of the tool calls in a finished reply of any of the three APIs. Python's
/// `_replied_calls`.
#[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this reads a reply's tool calls.
pub(super) fn replied_calls(obj: &Value) -> Vec<(Option<String>, Option<String>, String)> {
    let mut out = Vec::new();
    let obj = match obj.as_object() {
        Some(o) => o,
        None => return out,
    };
    if let Some(choices) = obj.get("choices").and_then(Value::as_array) {
        for choice in choices {
            let calls = choice
                .as_object()
                .and_then(|c| c.get("message"))
                .and_then(Value::as_object)
                .and_then(|m| m.get("tool_calls"))
                .and_then(Value::as_array);
            if let Some(calls) = calls {
                for call in calls {
                    let call_obj = call.as_object();
                    let id = call_obj
                        .and_then(|c| c.get("id"))
                        .filter(|v| truthy(v))
                        .map(py_str);
                    let fn_obj = call_obj.and_then(|c| c.get("function")).and_then(Value::as_object);
                    let name = fn_obj.and_then(|f| f.get("name")).filter(|v| truthy(v)).map(py_str);
                    let args =
                        argument_text(fn_obj.and_then(|f| f.get("arguments")).unwrap_or(&Value::Null));
                    out.push((id, name, args));
                }
            }
        }
    }
    if let Some(content) = obj.get("content").and_then(Value::as_array) {
        for block in content {
            if block
                .as_object()
                .map_or(false, |b| b.get("type").and_then(Value::as_str) == Some("tool_use"))
            {
                let b = block.as_object().unwrap();
                let id = b.get("id").filter(|v| truthy(v)).map(py_str);
                let name = b.get("name").filter(|v| truthy(v)).map(py_str);
                let args = argument_text(b.get("input").unwrap_or(&Value::Null));
                out.push((id, name, args));
            }
        }
    }
    if let Some(output) = obj.get("output").and_then(Value::as_array) {
        for part in output {
            if part
                .as_object()
                .map_or(false, |p| p.get("type").and_then(Value::as_str) == Some("function_call"))
            {
                let p = part.as_object().unwrap();
                let id = p
                    .get("call_id")
                    .filter(|v| truthy(v))
                    .or_else(|| p.get("id").filter(|v| truthy(v)))
                    .map(py_str);
                let name = p.get("name").filter(|v| truthy(v)).map(py_str);
                let args = argument_text(p.get("arguments").unwrap_or(&Value::Null));
                out.push((id, name, args));
            }
        }
    }
    out
}

/// A record without the fields' full text. Python's `_summary`.
pub(super) fn summary(rec: &Record) -> Value {
    let mut out = Map::new();
    out.insert("id".into(), json!(rec.id.clone()));
    out.insert("path".into(), json!(rec.path.clone()));
    out.insert("model".into(), json!(rec.model.clone()));
    out.insert("started_at".into(), json!(rec.started_at));
    out.insert("finished_at".into(), opt_f64(rec.finished_at));
    out.insert("state".into(), json!(rec.state.clone()));
    out.insert("stream".into(), json!(rec.stream));
    out.insert("response_format".into(), opt_str(rec.response_format.as_deref()));
    out.insert("input_truncated".into(), json!(rec.input_truncated));
    out.insert("output_truncated".into(), json!(rec.output_truncated));
    out.insert("reasoning_truncated".into(), json!(rec.reasoning_truncated));
    out.insert("response_truncated".into(), json!(rec.response_truncated));
    out.insert("tool_calls_truncated".into(), json!(rec.tool_calls_truncated));
    out.insert("error".into(), rec.error.clone().unwrap_or(Value::Null));
    out.insert("http_status".into(), opt_i64(rec.http_status));
    out.insert("usage".into(), rec.usage.clone());
    out.insert("timings".into(), rec.timings.clone());
    out.insert("wallclock_s".into(), opt_f64(rec.wallclock_s));
    out.insert("first_token_s".into(), opt_f64(rec.first_token_s));
    // Python copies the dict-valued fields; the JSON values are already owned.
    let _ = &SUMMARY_SKIP;
    Value::Object(out)
}

/// A record in full, the buffered fields materialised and the timings' rate added. Python's
/// `_detail`.
pub(super) fn detail(rec: &mut Record) -> Value {
    let mut out = Map::new();
    out.insert("id".into(), json!(rec.id.clone()));
    out.insert("path".into(), json!(rec.path.clone()));
    out.insert("model".into(), json!(rec.model.clone()));
    out.insert("started_at".into(), json!(rec.started_at));
    out.insert("finished_at".into(), opt_f64(rec.finished_at));
    out.insert("state".into(), json!(rec.state.clone()));
    out.insert("stream".into(), json!(rec.stream));
    out.insert("response_format".into(), opt_str(rec.response_format.as_deref()));
    out.insert("input".into(), json!(rec.input.clone()));
    out.insert("input_truncated".into(), json!(rec.input_truncated));
    let (output, reasoning, tool_calls);
    if let Some(bufs) = rec.bufs.as_mut() {
        output = bufs.output.text();
        reasoning = bufs.reasoning.text();
        tool_calls = rec
            .tool_calls
            .iter()
            .zip(bufs.calls.iter_mut())
            .map(|(call, buf)| {
                json!({
                    "id": call.id.clone(),
                    "name": call.name.clone(),
                    "arguments": buf.text(),
                })
            })
            .collect::<Vec<_>>();
    } else {
        output = rec.output.clone();
        reasoning = rec.reasoning.clone();
        tool_calls = rec
            .tool_calls
            .iter()
            .map(|call| {
                json!({
                    "id": call.id.clone(),
                    "name": call.name.clone(),
                    "arguments": call.arguments.clone(),
                })
            })
            .collect();
    }
    out.insert("output".into(), json!(output));
    out.insert("output_truncated".into(), json!(rec.output_truncated));
    out.insert("reasoning".into(), json!(reasoning));
    out.insert("reasoning_truncated".into(), json!(rec.reasoning_truncated));
    out.insert("response".into(), json!(rec.response.clone()));
    out.insert("response_truncated".into(), json!(rec.response_truncated));
    out.insert("tools".into(), json!(rec.tools.clone()));
    out.insert("tool_calls".into(), json!(tool_calls));
    out.insert("tool_calls_truncated".into(), json!(rec.tool_calls_truncated));
    out.insert("error".into(), rec.error.clone().unwrap_or(Value::Null));
    out.insert("http_status".into(), opt_i64(rec.http_status));
    out.insert("usage".into(), rec.usage.clone());
    // The timings, with the decode rate added where the engine did not send one.
    let mut timings = rec.timings.clone();
    if !truthy(&timings) {
        timings = json!({});
    }
    if timings.is_object() {
        let t = timings.as_object_mut().unwrap();
        if !t.contains_key("predicted_per_second") {
            let generated = t.get("generated").filter(|v| v.is_number());
            let decode_ms = t.get("decode_ms").filter(|v| v.is_number());
            if let (Some(g), Some(d)) = (generated, decode_ms) {
                let g = g.as_f64().unwrap_or(0.0);
                let d = d.as_f64().unwrap_or(0.0);
                if d != 0.0 {
                    let pps = round1(g / (d / 1000.0));
                    t.insert("predicted_per_second".into(), json!(pps));
                }
            }
        }
    }
    out.insert("timings".into(), timings);
    out.insert("wallclock_s".into(), opt_f64(rec.wallclock_s));
    out.insert("first_token_s".into(), opt_f64(rec.first_token_s));
    Value::Object(out)
}

// ---------------------------------------------------------------------------
// The module-level helpers the handler calls
// ---------------------------------------------------------------------------

/// Clear every configured model's finished requests; the count left are those still in flight.
/// Python's `clear(services)`, which reads `svc.monitor`.
pub fn clear(monitors: &[&Monitor]) -> Value {
    let remaining: usize = monitors.iter().map(|m| m.clear()).sum();
    json!({ "remaining": remaining })
}

/// The monitor's answer over every configured model: one list, newest first, each record naming its
/// model. Python's `gather(services, request_id)`.
pub fn gather(monitors: &[&Monitor], request_id: Option<&str>) -> Option<Value> {
    if let Some(id) = request_id {
        for mon in monitors {
            if let Some(found) = mon.snapshot_id(id) {
                return Some(found);
            }
        }
        return None;
    }
    let parts: Vec<Value> = monitors.iter().map(|m| m.snapshot()).collect();
    let mut requests: Vec<Value> = parts
        .iter()
        .flat_map(|p| p.get("requests").and_then(Value::as_array).cloned().unwrap_or_default())
        .collect();
    // Python's `sorted(..., key=started_at, reverse=True)`: a stable sort, newest first.
    requests.sort_by(|a, b| {
        let ta = a.get("started_at").and_then(Value::as_f64).unwrap_or(0.0);
        let tb = b.get("started_at").and_then(Value::as_f64).unwrap_or(0.0);
        tb.partial_cmp(&ta).unwrap_or(std::cmp::Ordering::Equal)
    });
    let in_flight: usize = parts
        .iter()
        .map(|p| p.get("in_flight").and_then(Value::as_u64).unwrap_or(0) as usize)
        .sum();
    Some(json!({
        "requests": requests,
        "in_flight": in_flight,
        "capacity": RECORDS * monitors.len(),
    }))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------
