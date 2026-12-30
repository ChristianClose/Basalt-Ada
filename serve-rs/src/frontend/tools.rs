#[allow(unused_imports)]
use super::*;

// ------------------------------------------------------------------------- tool lists

/// Python's `_tool_list`: a request's tools as named objects, in the OpenAI shape (`wrapper` "function") or
/// Anthropic's (None); anything else is an error, no value is no tools.
pub(super) fn tool_list(value: Option<&Value>, wrapper: Option<&str>) -> Result<Vec<Value>, String> {
    let value = match value {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(v) => v,
    };
    if !is_truthy(value) {
        return Ok(Vec::new());
    }
    let shape = match wrapper {
        Some(_) => "{\"type\": \"function\", \"function\": {\"name\": ..., \"parameters\": {...}}}",
        None => "{\"name\": ..., \"input_schema\": {...}}",
    };
    let mut tools = match object_list(Some(value), "tools") {
        Ok(tools) => tools,
        Err(_) => return Err(format!("tools must be a list of tool objects, each {shape}")),
    };
    let key = if wrapper.is_some() { "parameters" } else { "input_schema" };
    for i in 0..tools.len() {
        let t = tools[i].clone();
        // Python: `fn = t.get(wrapper, t) if wrapper and t.get("type") == wrapper else t`; `fn_is_t` records
        // whether `fn` is `t` itself (so the MCP normalisation can rebuild the right object).
        let (fn_val, fn_is_t): (Value, bool) = match wrapper {
            Some(w) if t.get("type").and_then(Value::as_str) == Some(w) => match t.get(w) {
                Some(sub) => (sub.clone(), false),
                None => (t.clone(), true),
            },
            _ => (t.clone(), true),
        };
        let name_ok = matches!(fn_val.get("name"), Some(Value::String(s)) if !s.is_empty());
        if !fn_val.is_object() || !name_ok {
            return Err(format!("tools[{i}] has no name: each tool must be {shape}"));
        }
        let mut fn_val = fn_val;
        // MCP tools/list entries can arrive as "inputSchema"; normalise to the native key before validation.
        if fn_val.get("inputSchema").is_some() && fn_val.get(key).is_none() {
            let mut normalized = fn_val.clone();
            let schema = normalized.as_object_mut().and_then(|obj| obj.remove("inputSchema"));
            if let Some(schema) = schema {
                if let Some(obj) = normalized.as_object_mut() {
                    obj.insert(key.to_string(), schema);
                }
            }
            tools[i] = match wrapper {
                Some(w) if !fn_is_t => {
                    let mut rebuilt = t.clone();
                    if let Some(obj) = rebuilt.as_object_mut() {
                        obj.insert(w.to_string(), normalized.clone());
                    }
                    rebuilt
                }
                _ => normalized.clone(),
            };
            fn_val = normalized;
        }
        let schema = fn_val.get(key).filter(|s| !s.is_null());
        if let Some(schema) = schema {
            if !schema.is_object() {
                let name = fn_val.get("name").and_then(Value::as_str).unwrap_or("");
                return Err(format!(
                    "tools[{i}] ({name}): \"{key}\" must be an object (the JSON schema of its parameters), not {}",
                    py_type_name(schema)
                ));
            }
            if let Some(props) = schema.get("properties").filter(|p| !p.is_null()) {
                if !props.is_object() {
                    let name = fn_val.get("name").and_then(Value::as_str).unwrap_or("");
                    return Err(format!(
                        "tools[{i}] ({name}): \"{key}.properties\" must be an object, not {}",
                        py_type_name(props)
                    ));
                }
            }
        }
    }
    Ok(tools)
}

/// Python's `stable_tool_order`: put `tools` in the order their names were first seen, so a client that lists the
/// same tools in another order keeps the prompt prefix. The closest remembered order sharing at least half the
/// names decides; a tool set with no such relative, a single tool, or duplicate names is left as sent.
pub(crate) fn stable_tool_order(tools: Vec<Value>, name_of: impl Fn(&Value) -> String) -> Vec<Value> {
    if tools.len() < 2 {
        return tools;
    }
    let names: Vec<String> = tools.iter().map(&name_of).collect();
    let have: HashSet<String> = names.iter().cloned().collect();
    if have.len() != names.len() {
        return tools;
    }
    let result: Vec<String> = {
        let mut orders = TOOL_ORDERS.lock().unwrap_or_else(|e| e.into_inner());
        let mut best: Option<Vec<String>> = None;
        let mut shared = 0usize;
        for order in orders.iter().rev() {
            let n = order.iter().filter(|name| have.contains(*name)).count();
            if n > shared {
                best = Some(order.clone());
                shared = n;
            }
        }
        let result = match best {
            Some(best) if shared * 2 >= names.len() => {
                let known: HashSet<String> = best.iter().cloned().collect();
                let mut r: Vec<String> = best.iter().filter(|n| have.contains(*n)).cloned().collect();
                r.extend(names.iter().filter(|n| !known.contains(*n)).cloned());
                r
            }
            _ => names.clone(),
        };
        orders.retain(|o| *o != result);
        orders.push_back(result.clone());
        while orders.len() > TOOL_ORDERS_MAX {
            orders.pop_front();
        }
        result
    };
    if result == names {
        return tools;
    }
    let pos: HashMap<String, usize> = result.iter().enumerate().map(|(k, n)| (n.clone(), k)).collect();
    let mut indexed: Vec<(usize, Value)> = tools
        .into_iter()
        .map(|t| (pos.get(&name_of(&t)).copied().unwrap_or(usize::MAX), t))
        .collect();
    indexed.sort_by_key(|(k, _)| *k);
    indexed.into_iter().map(|(_, t)| t).collect()
}

// ------------------------------------------------------------------------- message helpers

/// Python's `_order_chat_tool_results`: restore a complete, unambiguous run of tool results to its assistant's
/// call order, then drop the private `_call_id` keys.
pub(super) fn order_chat_tool_results(messages: &mut Vec<Value>) {
    let len = messages.len();
    let mut i = 0usize;
    while i < len {
        if messages[i].get("role").and_then(Value::as_str) != Some("tool") {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < len && messages[j].get("role").and_then(Value::as_str) == Some("tool") {
            j += 1;
        }
        let prev_calls: Vec<Value> = if i > 0 {
            let prev = &messages[i - 1];
            if prev.get("role").and_then(Value::as_str) == Some("assistant") {
                prev.get("tool_calls").and_then(Value::as_array).cloned().unwrap_or_default()
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        let calls: Vec<Value> = prev_calls
            .iter()
            .map(|c| c.get("_call_id").cloned().unwrap_or(Value::Null))
            .collect();
        let results: Vec<Value> = messages[i..j]
            .iter()
            .map(|m| m.get("_call_id").cloned().unwrap_or(Value::Null))
            .collect();
        let all_str = calls
            .iter()
            .chain(results.iter())
            .all(|cid| cid.as_str().is_some_and(|s| !s.is_empty()));
        if calls.len() == results.len() && all_str {
            let call_set: HashSet<&Value> = calls.iter().collect();
            let result_set: HashSet<&Value> = results.iter().collect();
            if call_set.len() == calls.len() && result_set.len() == results.len() && call_set == result_set {
                let mut rank: HashMap<String, usize> = HashMap::new();
                for (n, cid) in calls.iter().enumerate() {
                    if let Some(s) = cid.as_str() {
                        rank.insert(s.to_string(), n);
                    }
                }
                let mut run: Vec<Value> = messages[i..j].to_vec();
                run.sort_by(|a, b| {
                    let ra = a
                        .get("_call_id")
                        .and_then(Value::as_str)
                        .and_then(|s| rank.get(s))
                        .copied()
                        .unwrap_or(usize::MAX);
                    let rb = b
                        .get("_call_id")
                        .and_then(Value::as_str)
                        .and_then(|s| rank.get(s))
                        .copied()
                        .unwrap_or(usize::MAX);
                    ra.cmp(&rb)
                });
                for (slot, item) in messages[i..j].iter_mut().zip(run.into_iter()) {
                    *slot = item;
                }
            }
        }
        i = j;
    }
    for message in messages.iter_mut() {
        if let Some(obj) = message.as_object_mut() {
            obj.remove("_call_id");
            if let Some(calls) = obj.get_mut("tool_calls").and_then(Value::as_array_mut) {
                for call in calls.iter_mut() {
                    if let Some(call_obj) = call.as_object_mut() {
                        call_obj.remove("_call_id");
                    }
                }
            }
        }
    }
}

/// Python's `_checked_tool_call`: validate a tool call's function name and normalize non-dict arguments for the
/// Jinja templates.
pub(super) fn checked_tool_call(call: &Value, label: &str) -> Result<Value, String> {
    let fn_obj = match call.get("function") {
        Some(f) if f.is_object() => f,
        _ => return Err(format!("{label} must have a string name")),
    };
    let name = match fn_obj.get("name") {
        Some(Value::String(s)) if !s.is_empty() => s.clone(),
        _ => return Err(format!("{label} must have a string name")),
    };
    let args = match fn_obj.get("arguments") {
        None | Some(Value::Null) => json!({}),
        Some(args) if args.is_object() => args.clone(),
        Some(args) => json!({"arguments": args}),
    };
    let mut out = call.as_object().cloned().unwrap_or_default();
    out.insert("function".to_string(), json!({"name": name, "arguments": args}));
    Ok(Value::Object(out))
}

/// Python's `place_late_system`: system messages after the first keep their role where the template takes a
/// system turn anywhere (`keep`); else they become user messages in place.
pub(crate) fn place_late_system(messages: Vec<Value>, keep: bool) -> Vec<Value> {
    messages
        .into_iter()
        .enumerate()
        .map(|(i, mut m)| {
            let is_system = m.get("role").and_then(Value::as_str) == Some("system");
            let content_is_str = m.get("content").is_some_and(|c| c.is_string());
            if is_system && i > 0 && !(keep && content_is_str) {
                if let Some(obj) = m.as_object_mut() {
                    obj.insert("role".to_string(), Value::String("user".to_string()));
                }
            }
            m
        })
        .collect()
}

// ------------------------------------------------------------------------- billing stamp

/// Python's `pin_billing_stamp`: pin Claude Code's per-request billing stamp so the system prompt is the same on
/// every turn. Only a header at the very start of the system text is touched, inside its first 160 characters.
pub(super) fn pin_billing_stamp(system: &str) -> String {
    if !system.starts_with(BILLING_HEADER) {
        return system.to_string();
    }
    let mut chars: Vec<char> = system.chars().collect();
    let header_len = BILLING_HEADER.chars().count();
    if let Some(cch) = find_subseq(&chars, "cch=", header_len).filter(|&c| c <= 160) {
        let v = cch + 4;
        if let Some(end) = find_subseq(&chars, ";", v) {
            if end > v && end - v <= 16 {
                for slot in chars.iter_mut().take(end).skip(v) {
                    *slot = 'f';
                }
            }
        }
    }
    if let Some(cv) = find_subseq(&chars, "cc_version=", 0).filter(|&c| c <= 160) {
        let v = cv + "cc_version=".chars().count();
        if let Some(end) = find_subseq(&chars, ";", cv) {
            if v < end && end - v <= 64 {
                let seg: String = chars[v..end].iter().collect();
                let parts: Vec<&str> = seg.split('.').collect();
                if parts.len() > 3 {
                    let head = parts[..3].join(".");
                    let tail = v + head.chars().count() + 1;
                    for slot in chars.iter_mut().take(end).skip(tail) {
                        *slot = 'f';
                    }
                }
            }
        }
    }
    chars.into_iter().collect()
}

/// The first index at or after `from` where `needle` occurs in `chars`, Python's `str.find`.
pub(super) fn find_subseq(chars: &[char], needle: &str, from: usize) -> Option<usize> {
    let needle: Vec<char> = needle.chars().collect();
    if needle.is_empty() || from > chars.len() {
        return None;
    }
    (from..chars.len() + 1).find(|&i| {
        i + needle.len() <= chars.len() && chars[i..i + needle.len()] == needle[..]
    })
}

// ------------------------------------------------------------------------- kwargs shaping

/// Apply one `EffortChoice` to a kwargs map: off sets `enable_thinking: false`, a level sets `reasoning_effort`.
pub(super) fn apply_choice_to_map(choice: EffortChoice, map: &mut Map<String, Value>) {
    match choice {
        EffortChoice::None => {}
        EffortChoice::Off => {
            map.insert("enable_thinking".to_string(), Value::Bool(false));
        }
        EffortChoice::Tier(tier) => {
            map.insert("reasoning_effort".to_string(), Value::String(tier.to_string()));
        }
        EffortChoice::Number(number) => {
            map.insert("reasoning_effort".to_string(), json!(number));
        }
    }
}

/// Render the typed `ThinkingKwargs` `qwen4::thinking_kwargs` resolved to the JSON object the template takes.
pub(super) fn thinking_kwargs_to_value(kwargs: &ThinkingKwargs) -> Value {
    let mut map = Map::new();
    if kwargs.enable_thinking == Some(false) {
        map.insert("enable_thinking".to_string(), Value::Bool(false));
    }
    if let Some(level) = &kwargs.reasoning_effort {
        map.insert("reasoning_effort".to_string(), level.clone());
    }
    if let Some(keep) = kwargs.preserve_reasoning {
        map.insert("preserve_reasoning".to_string(), Value::Bool(keep));
    }
    Value::Object(map)
}

// ------------------------------------------------------------------------- deferred tools

/// Whether a content part is a tool reference.
pub(super) fn is_tool_reference(part: &Value) -> bool {
    part.is_object() && part.get("type").and_then(Value::as_str) == Some("tool_reference")
}

/// Python's `ToolsWithDeferred`'s deferred half: the deferred tools by name and the shared expansion budget. Its
/// `result` replaces adjacent tool references with the definitions the search found, in result order.
pub struct DeferredTools {
    pub(super) by_name: HashMap<String, Value>,
    pub(super) remaining: i64,
}

impl DeferredTools {
    pub(super) fn new(deferred: &[Value]) -> Self {
        Self::with_budget(deferred, MAX_TOOL_REFERENCE_BYTES)
    }

    /// A resolver with a non-default expansion budget — the Rust counterpart of a test patching
    /// `MAX_TOOL_REFERENCE_BYTES` (Python's `serve.frontend.MAX_TOOL_REFERENCE_BYTES`).
    pub(super) fn with_budget(deferred: &[Value], budget: i64) -> Self {
        let mut by_name = HashMap::new();
        for t in deferred {
            if let Some(name) = t.get("name").and_then(Value::as_str) {
                by_name.insert(name.to_string(), t.clone());
            }
        }
        DeferredTools {
            by_name,
            remaining: budget,
        }
    }

    /// Python's `ToolsWithDeferred.result`: replace adjacent tool references with the definitions the search
    /// found, in result order, bounded by the shared expansion budget.
    pub fn result(&mut self, content: &Value) -> Result<Value, String> {
        let mut content = content.clone();
        if content.is_object() {
            content = Value::Array(vec![content]);
        }
        if !content.is_array() {
            return parts_of(&content);
        }
        let parts = content.as_array().unwrap().clone();
        let mut out: Vec<Value> = Vec::new();
        let mut i = 0usize;
        while i < parts.len() {
            let is_ref = is_tool_reference(&parts[i]);
            let mut j = i + 1;
            while j < parts.len() && is_tool_reference(&parts[j]) == is_ref {
                j += 1;
            }
            if !is_ref {
                out.extend(parts[i..j].iter().cloned());
            } else {
                let mut found: Vec<String> = Vec::new();
                for part in &parts[i..j] {
                    let name = match part.get("tool_name") {
                        Some(Value::String(s)) => s.as_str(),
                        _ => continue,
                    };
                    let Some(defn) = self.by_name.get(name) else { continue };
                    let text = py_json_dump(defn);
                    self.remaining -= text.len() as i64 + 2;
                    if self.remaining < 0 {
                        return Err("tool_reference blocks expand to too much text".to_string());
                    }
                    found.push(text);
                }
                if !found.is_empty() {
                    out.push(json!({"type": "text", "text": format!("[{}]", found.join(", "))}));
                }
            }
            i = j;
        }
        parts_of(&Value::Array(out))
    }
}

/// The tools `anthropic_to_messages` returns: the list the template/grammar/parser sees (eager then deferred),
/// plus the deferred-tool resolver when any tool is deferred. Python's `ToolsWithDeferred` is a `list` of both
/// with a `result` method; a plain list has none, so `deferred` is `None` then and `tool_result` is `parts_of`.
pub struct AnthropicTools {
    /// The tool list for the template/grammar/parser. None when there are no tools.
    pub list: Option<Value>,
    /// The deferred tools by name + the shared expansion budget, when any tool is deferred.
    pub deferred: Option<DeferredTools>,
}

