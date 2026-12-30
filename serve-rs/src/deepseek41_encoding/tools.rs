#[allow(unused_imports)]
use super::*;

// ============================================================
// Special tokens
// ============================================================

pub const BOS_TOKEN: &str = "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>";
pub const EOS_TOKEN: &str = "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>";
pub const THINKING_START: &str = "<think>";
pub const THINKING_END: &str = "</think>";
/// The DSML marker (no angle brackets); it stands inside the tool-call tag names below.
pub const DSML_TOKEN: &str = "\u{ff5c}DSML\u{ff5c}";

pub const USER_SP: &str = "<\u{ff5c}User\u{ff5c}>";
pub const ASSISTANT_SP: &str = "<\u{ff5c}Assistant\u{ff5c}>";
pub const LATEST_REMINDER_SP: &str = "<\u{ff5c}latest_reminder\u{ff5c}>";
pub const SYSTEM_SP: &str = "<\u{ff5c}System\u{ff5c}>";

pub const IMAGE_PLACEHOLDER: &str = "<\u{ff5c}deepseek_image\u{ff5c}>";

/// Task special tokens for internal classification tasks (Python's `DS_TASK_SP_TOKENS`).
pub fn ds_task_sp_token(task: &str) -> &'static str {
    match task {
        "action" => "<\u{ff5c}action\u{ff5c}>",
        "query" => "<\u{ff5c}query\u{ff5c}>",
        "authority" => "<\u{ff5c}authority\u{ff5c}>",
        "domain" => "<\u{ff5c}domain\u{ff5c}>",
        "title" => "<\u{ff5c}title\u{ff5c}>",
        "read_url" => "<\u{ff5c}read_url\u{ff5c}>",
        _ => "",
    }
}

/// The valid task names (Python's `VALID_TASKS`).
pub const VALID_TASKS: [&str; 6] = ["action", "query", "authority", "domain", "title", "read_url"];

// ============================================================
// V4.1 DSML tag names
// ============================================================

pub const TOOL_CALLS_BLOCK_NAME: &str = " calls";
pub const TOOL_CALL_TAG_NAME: &str = " invoke";
pub const TOOL_PARAMETER_TAG_NAME: &str = " parameter";

// ============================================================
// Reasoning effort (numeric budget)
// ============================================================

/// Python's `REASONING_EFFORT_MAPPINGS`: the word budgets.
pub const REASONING_EFFORT_MAPPINGS: [(&str, i64); 3] = [("low", 50), ("high", 75), ("max", 100)];
pub const DEFAULT_REASONING_EFFORT: &str = "high";

// ============================================================
// Utility helpers
// ============================================================

/// Python truthiness of a JSON value: null, false, 0, "" , [] and {} are false.
pub fn py_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|f| f != 0.0).unwrap_or(false),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// Python's `to_json`: `json.dumps(value, ensure_ascii=False)`. The `ensure_ascii=True` fallback exists only
/// for lone surrogates, which a Rust `String` cannot hold, so the compact dump is the whole story.
pub fn to_json(value: &Value) -> String {
    crate::chat_template::py_json_dumps(value, false)
}

/// Python's `json.encoder.encode_basestring`: the quoted, escaped JSON string. `_encode_str(s)[1:-1]` in the
/// parser is the escaped content without the quotes.
pub fn encode_basestring(s: &str) -> String {
    crate::chat_template::py_json_dumps(&Value::String(s.to_string()), false)
}

/// Python's `str()` of a JSON value for message interpolation: a string stays itself, null is "", anything
/// else takes its JSON form. (`content or ""` in the renderer only ever sees strings or null in practice.)
pub(super) fn value_text(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

/// `content or ""` — the message content as text, or the empty string when it is falsy.
pub(super) fn content_or_empty(value: &Value) -> String {
    if py_truthy(value) {
        value_text(value)
    } else {
        String::new()
    }
}

/// A message's optional string field as `&str` ("" when absent or not a string).
pub(super) fn field_str<'a>(msg: &'a Value, key: &str) -> &'a str {
    msg.get(key).and_then(Value::as_str).unwrap_or("")
}

// ============================================================
// Tool-name splitting and conversion
// ============================================================

/// Python's `_split_tool_name`: split a qualified `namespace::name` and validate any explicit namespace.
pub fn split_tool_name(name: &str, namespace: Option<&str>) -> Result<(Option<String>, String), String> {
    let (prefix, bare) = match name.split_once("::") {
        Some((prefix, bare)) => (Some(prefix), bare),
        None => (None, name),
    };
    let mut namespace = namespace;
    let mut name = name;
    if let Some(prefix) = prefix {
        // `namespace not in (None, prefix)` — a namespace that conflicts with the qualified prefix.
        if namespace.is_some_and(|ns| ns != prefix) {
            return Err(format!("Conflicting tool namespaces: {namespace:?} != {prefix:?}"));
        }
        namespace = Some(prefix);
        name = bare;
    }
    if name.contains("::") {
        return Err(format!("Tool name must not contain '::': {name}"));
    }
    if let Some(ns) = namespace {
        if ns.contains("::") {
            return Err(format!("Tool namespace must not contain '::': {ns}"));
        }
    }
    Ok((namespace.map(str::to_string), name.to_string()))
}

/// Extract the namespace of a tool value as a `&str`, tolerating the `{name, description}` dict form.
pub(super) fn namespace_str(tool: &Value) -> Option<String> {
    let ns = tool.get("namespace")?;
    if ns.is_null() {
        return None;
    }
    if let Value::Object(map) = ns {
        return map.get("name").and_then(Value::as_str).map(str::to_string);
    }
    ns.as_str().map(str::to_string)
}

/// Python's `_tool_name_for_encoding`: the namespace-qualified name the encoder writes.
pub fn tool_name_for_encoding(tool: &Value) -> Result<String, String> {
    let namespace = namespace_str(tool);
    let name = tool.get("name").and_then(Value::as_str).unwrap_or("");
    let (namespace, name) = split_tool_name(name, namespace.as_deref())?;
    Ok(match namespace {
        Some(ns) => format!("{ns}::{name}"),
        None => name,
    })
}

/// Python's `tools_from_openai_format`: the function definitions with namespace-qualified names.
pub fn tools_from_openai_format(tools: &[Value]) -> Result<Vec<Value>, String> {
    let mut functions = Vec::new();
    for tool in tools {
        let mut function = tool
            .get("function")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        if let Some(ns) = tool.get("namespace").filter(|v| !v.is_null()) {
            function.insert("namespace".to_string(), ns.clone());
        }
        let qualified = {
            let probe = Value::Object(function.clone());
            tool_name_for_encoding(&probe)?
        };
        function.insert("name".to_string(), json!(qualified));
        let namespace = function.shift_remove("namespace");
        if let Some(ns) = namespace {
            if let Some(desc) = ns.get("description").and_then(Value::as_str).filter(|d| !d.is_empty()) {
                let existing = function.get("description").and_then(Value::as_str).unwrap_or("");
                function.insert("description".to_string(), json!(format!("{desc}\n{existing}")));
            }
        }
        functions.push(Value::Object(function));
    }
    Ok(functions)
}

/// Python's `tool_calls_from_openai_format`: OpenAI-format tool calls to the internal format.
pub fn tool_calls_from_openai_format(tool_calls: &[Value]) -> Result<Vec<Value>, String> {
    let mut calls = Vec::new();
    for tool_call in tool_calls {
        let function = tool_call.get("function").cloned().unwrap_or(Value::Null);
        let name = function.get("name").and_then(Value::as_str).unwrap_or("");
        let namespace = tool_call
            .get("namespace")
            .filter(|v| py_truthy(v))
            .or_else(|| function.get("namespace").filter(|v| py_truthy(v)));
        let namespace = namespace.and_then(|v| v.as_str()).map(str::to_string);
        let (namespace, name) = split_tool_name(name, namespace.as_deref())?;
        let mut call = Map::new();
        call.insert("name".to_string(), json!(name));
        call.insert("arguments".to_string(), function.get("arguments").cloned().unwrap_or(Value::Null));
        if let Some(ns) = namespace {
            call.insert("namespace".to_string(), json!(ns));
        }
        calls.push(Value::Object(call));
    }
    Ok(calls)
}

/// Python's `tool_calls_to_openai_format`: internal tool calls to OpenAI format.
pub fn tool_calls_to_openai_format(tool_calls: &[Value]) -> Vec<Value> {
    tool_calls
        .iter()
        .map(|tool_call| {
            let mut function = Map::new();
            function.insert("name".to_string(), tool_call.get("name").cloned().unwrap_or(Value::Null));
            function.insert(
                "arguments".to_string(),
                tool_call.get("arguments").cloned().unwrap_or(Value::Null),
            );
            let mut call = Map::new();
            call.insert("type".to_string(), json!("function"));
            call.insert("function".to_string(), Value::Object(function));
            if let Some(ns) = tool_call.get("namespace").filter(|v| !v.is_null()) {
                call.insert("namespace".to_string(), ns.clone());
            }
            Value::Object(call)
        })
        .collect()
}

/// Python's `decode_dsml_to_arguments`: DSML parameters back to a tool-call dict. `tool_args` is the ordered
/// `(name, value, is_string)` triples the DSML parser collects.
pub fn decode_dsml_to_arguments(tool_name: &str, tool_args: &[(String, String, String)]) -> Result<Value, String> {
    let mut parts = Vec::new();
    for (key, value, is_string) in tool_args {
        let value = if is_string == "true" {
            to_json(&Value::String(value.clone()))
        } else {
            value.clone()
        };
        parts.push(format!("{}: {value}", to_json(&Value::String(key.clone()))));
    }
    let tool_args_json = format!("{{{}}}", parts.join(", "));
    let (namespace, name) = split_tool_name(tool_name, None)?;
    let mut tool_call = Map::new();
    tool_call.insert("name".to_string(), json!(name));
    tool_call.insert("arguments".to_string(), json!(tool_args_json));
    if let Some(ns) = namespace {
        tool_call.insert("namespace".to_string(), json!(ns));
    }
    Ok(Value::Object(tool_call))
}

// ============================================================
// Preprocessing
// ============================================================

/// Python's `merge_tool_messages`: merge tool messages into the preceding user message as `content_blocks`.
/// DeepSeek-V4.1 has no standalone "tool" role; tool results become `<tool_result>` blocks in user messages.
pub fn merge_tool_messages(messages: &[Value]) -> Vec<Value> {
    let mut merged: Vec<Value> = Vec::new();
    for original in messages {
        let mut msg = original.clone();
        let role = field_str(&msg, "role");
        if role == "tool" {
            let mut content = msg.get("content").cloned().unwrap_or(Value::Null);
            let has_blocks = msg.get("content_blocks").map(py_truthy).unwrap_or(false);
            if has_blocks && !content.is_string() {
                content = msg.get("content_blocks").cloned().unwrap_or(Value::Null);
            }
            let tool_block = json!({
                "type": "tool_result",
                "tool_use_id": msg.get("tool_call_id").and_then(Value::as_str).unwrap_or(""),
                "content": content,
            });
            let prev_is_user_with_blocks = merged.last().map(|m| {
                field_str(m, "role") == "user" && m.get("content_blocks").map(py_truthy).unwrap_or(false)
            }).unwrap_or(false);
            // The Python appends when the previous user message *has* the key (even if empty); match on the key.
            let prev_has_blocks_key = merged
                .last()
                .map(|m| field_str(m, "role") == "user" && m.get("content_blocks").is_some())
                .unwrap_or(false);
            if prev_has_blocks_key {
                if let Some(prev) = merged.last_mut() {
                    if let Some(blocks) = prev.get_mut("content_blocks").and_then(Value::as_array_mut) {
                        blocks.push(tool_block);
                    }
                }
            } else {
                let _ = prev_is_user_with_blocks;
                merged.push(json!({"role": "user", "content_blocks": [tool_block]}));
            }
        } else if role == "user" {
            let content_blocks = msg.get("content_blocks").cloned();
            let content_blocks = match content_blocks {
                Some(blocks) if !blocks.is_null() => blocks,
                _ => {
                    let content = msg.get("content").cloned().unwrap_or(Value::Null);
                    if content.is_array() {
                        content
                    } else {
                        json!([{"type": "text", "text": content_or_empty(&content)}])
                    }
                }
            };
            let prev_mergable = merged.last().map(|m| {
                field_str(m, "role") == "user"
                    && m.get("content_blocks").is_some()
                    && m.get("task").map(|t| t.is_null()).unwrap_or(true)
            }).unwrap_or(false);
            if prev_mergable {
                if let Some(prev) = merged.last_mut() {
                    if let Some(prev_blocks) = prev.get_mut("content_blocks").and_then(Value::as_array_mut) {
                        if let Some(incoming) = content_blocks.as_array() {
                            prev_blocks.extend(incoming.iter().cloned());
                        } else {
                            prev_blocks.push(content_blocks);
                        }
                    }
                }
            } else {
                if let Some(map) = msg.as_object_mut() {
                    map.insert("content_blocks".to_string(), content_blocks);
                }
                merged.push(msg);
            }
        } else {
            merged.push(msg);
        }
    }
    merged
}

/// Python's `sort_tool_results_by_call_order`: order the `tool_result` blocks within user messages by the
/// `tool_calls` order of the preceding assistant message.
pub fn sort_tool_results_by_call_order(messages: Vec<Value>) -> Vec<Value> {
    let mut last_order: std::collections::HashMap<String, i64> = std::collections::HashMap::new();
    let mut out = messages;
    for msg in out.iter_mut() {
        let role = field_str(msg, "role");
        if role == "assistant" && msg.get("tool_calls").map(py_truthy).unwrap_or(false) {
            last_order = std::collections::HashMap::new();
            if let Some(calls) = msg.get("tool_calls").and_then(Value::as_array) {
                for (idx, tc) in calls.iter().enumerate() {
                    let tc_id = tc
                        .get("id")
                        .filter(|v| py_truthy(v))
                        .and_then(Value::as_str)
                        .map(str::to_string)
                        .or_else(|| {
                            tc.get("function")
                                .and_then(|f| f.get("id"))
                                .filter(|v| py_truthy(v))
                                .and_then(Value::as_str)
                                .map(str::to_string)
                        });
                    if let Some(id) = tc_id {
                        last_order.insert(id, idx as i64);
                    }
                }
            }
        } else if role == "user" && msg.get("content_blocks").map(py_truthy).unwrap_or(false) {
            let blocks = msg.get("content_blocks").and_then(Value::as_array).cloned().unwrap_or_default();
            let tool_blocks: Vec<&Value> = blocks
                .iter()
                .filter(|b| field_str(b, "type") == "tool_result")
                .collect();
            if tool_blocks.len() > 1 && !last_order.is_empty() {
                let mut sorted: Vec<Value> = tool_blocks.into_iter().cloned().collect();
                // Python's `sorted` is stable; `sort_by_key` is too. The key defaults to 0 for an unknown id.
                sorted.sort_by_key(|b| {
                    last_order
                        .get(b.get("tool_use_id").and_then(Value::as_str).unwrap_or(""))
                        .copied()
                        .unwrap_or(0)
                });
                let mut sorted_idx = 0usize;
                let mut new_blocks = Vec::new();
                for block in blocks {
                    if field_str(&block, "type") == "tool_result" {
                        if let Some(b) = sorted.get(sorted_idx) {
                            new_blocks.push(b.clone());
                        }
                        sorted_idx += 1;
                    } else {
                        new_blocks.push(block);
                    }
                }
                if let Some(map) = msg.as_object_mut() {
                    map.insert("content_blocks".to_string(), Value::Array(new_blocks));
                }
            }
        }
    }
    out
}
