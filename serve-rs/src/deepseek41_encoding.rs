//! DeepSeek-V4.1 text and vision encoding — the vendored port of
//! `serve/models/deepseek41_encoding.py` (itself vendored from deepseek-ai/DeepSeek-V4.1-Flash-1017's
//! `encoding/encoding.py`, MIT; the license text is in THIRD_PARTY_LICENSES). The JSON case loader and its
//! driver are pruned, as in the Python.
//!
//! A fully self-contained encoder/decoder for DeepSeek-V4.1 chat messages: tool calling (DSML tags),
//! thinking mode, quick-instruction tasks, numeric reasoning effort and image content blocks. No dependency
//! on a chat-template engine — this module *is* the template for the [`crate::deepseek41`] dialect.
//!
//! Python→Rust correspondence:
//! - Python's `Dict[str, Any]` messages are `serde_json::Value`s (objects, key order preserved by the
//!   `preserve_order` feature); a message list is `&[Value]` / `Vec<Value>`.
//! - Python's `to_json` (`json.dumps(value, ensure_ascii=False)`) is [`to_json`] — the shared
//!   [`crate::chat_template::py_json_dumps`]. `encode_basestring` (the quoted, escaped string) is
//!   [`encode_basestring`].
//! - Every Python `ValueError` (an unknown role, a malformed tool name, an invalid effort or task, a bad
//!   image block) is an `Err(String)` carrying the same message; the deepseek41 renderer turns it into the
//!   client's 400, the way Python's ValueError does. Python's `assert` in the completion parser is a Rust
//!   `assert!` (an internal invariant, not a client error).
//! - `copy.deepcopy` / `copy.copy` become `clone()` — Rust's borrow rules already keep the caller's messages
//!   untouched unless a function takes them by value, and the functions that hand images back deep-copy them.
#![allow(dead_code)] // TODO(p5-dialects): the encoder's parse/decode side is not driven by the service yet.

use serde_json::{json, Map, Value};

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
fn value_text(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

/// `content or ""` — the message content as text, or the empty string when it is falsy.
fn content_or_empty(value: &Value) -> String {
    if py_truthy(value) {
        value_text(value)
    } else {
        String::new()
    }
}

/// A message's optional string field as `&str` ("" when absent or not a string).
fn field_str<'a>(msg: &'a Value, key: &str) -> &'a str {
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
fn namespace_str(tool: &Value) -> Option<String> {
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

// ============================================================
// Vision message preprocessing
// ============================================================

/// Python's `parse_tagged_text`: `<image>path</image>` text to standard content blocks.
pub fn parse_tagged_text(text: &str) -> Result<Value, String> {
    static PATTERN: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        // `re.DOTALL`: the dot crosses newlines.
        regex::Regex::new(r"<image>(.*?)</image>").unwrap()
    });
    let matches: Vec<regex::Captures> = PATTERN.captures_iter(text).collect();
    let remaining = PATTERN.replace_all(text, "").into_owned();
    if remaining.contains("<image>") || remaining.contains("</image>") {
        return Err("Malformed <image>path</image> tag".to_string());
    }
    if matches.is_empty() {
        return Ok(Value::String(text.to_string()));
    }
    let mut blocks: Vec<Value> = Vec::new();
    let mut cursor = 0usize;
    for m in &matches {
        let start = m.get(0).map(|s| s.start()).unwrap_or(0);
        let end = m.get(0).map(|s| s.end()).unwrap_or(0);
        if start > cursor {
            blocks.push(json!({"type": "text", "text": &text[cursor..start]}));
        }
        let path = m.get(1).map(|s| s.as_str()).unwrap_or("");
        if path.is_empty() {
            return Err("Image path must not be empty".to_string());
        }
        blocks.push(json!({"type": "image_url", "image_url": {"url": path}}));
        cursor = end;
    }
    if cursor < text.len() {
        blocks.push(json!({"type": "text", "text": &text[cursor..]}));
    }
    Ok(Value::Array(blocks))
}

/// Python's `_is_image_block`.
fn is_image_block(block: &Value) -> bool {
    matches!(field_str(block, "type"), "image" | "image_url")
}

/// Python's `_extract_image`: normalize a supported image block into an internal image record.
fn extract_image(block: &Value) -> Result<Value, String> {
    let mut record = Map::new();
    record.insert("type".to_string(), json!("image"));
    if field_str(block, "type") == "image_url" {
        let image_url = block.get("image_url");
        let url = match image_url {
            Some(Value::String(s)) => s.clone(),
            Some(other) => other
                .get("url")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            None => String::new(),
        };
        record.insert("url".to_string(), json!(url));
    } else {
        for key in ["source", "url", "data"] {
            if let Some(v) = block.get(key) {
                record.insert(key.to_string(), v.clone());
            }
        }
    }
    let has_source = ["source", "url", "data"]
        .iter()
        .any(|key| record.get(*key).map(py_truthy).unwrap_or(false));
    if !has_source {
        return Err("Image block does not contain a valid source".to_string());
    }
    Ok(Value::Object(record))
}

/// Python's `_process_image_blocks`: replace image blocks and collect their records in one ordered pass.
fn process_image_blocks(blocks: &[Value], image_placeholder: &str) -> Result<(Vec<Value>, Vec<Value>), String> {
    let mut new_blocks: Vec<Value> = Vec::new();
    let mut images: Vec<Value> = Vec::new();
    for block in blocks {
        if !block.is_object() {
            new_blocks.push(block.clone());
            continue;
        }
        let btype = field_str(block, "type");
        if is_image_block(block) {
            new_blocks.push(json!({"type": "text", "text": image_placeholder}));
            images.push(extract_image(block)?);
        } else if btype == "tool_result" && block.get("content").map(|c| c.is_array()).unwrap_or(false) {
            let mut b = block.clone();
            let nested = block.get("content").and_then(Value::as_array).cloned().unwrap_or_default();
            let (new_content, nested_images) = process_image_blocks(&nested, image_placeholder)?;
            if let Some(map) = b.as_object_mut() {
                map.insert("content".to_string(), Value::Array(new_content));
            }
            new_blocks.push(b);
            images.extend(nested_images);
        } else if btype == "text" {
            let text = block.get("text").and_then(Value::as_str).unwrap_or("");
            if text.contains(image_placeholder) {
                let head: String = text.chars().take(100).collect();
                return Err(format!(
                    "Text block contains image placeholder '{image_placeholder}': '{head}'. \
                     Images should be separate content blocks."
                ));
            }
            new_blocks.push(block.clone());
        } else {
            new_blocks.push(block.clone());
        }
    }
    Ok((new_blocks, images))
}

/// Python's `_validate_no_image_sp_tokens`: reject user-supplied image placeholder tokens in textual fields.
fn validate_no_image_sp_tokens(msg: &Value) -> Result<(), String> {
    if let Some(content) = msg.get("content").filter(|c| c.is_string()) {
        if content.as_str().unwrap_or("").contains(IMAGE_PLACEHOLDER) {
            return Err(format!(
                "Message content contains image special token '{IMAGE_PLACEHOLDER}'. \
                 Images should be provided as image content blocks."
            ));
        }
    }
    if let Some(rc) = msg.get("reasoning_content").filter(|c| c.is_string()) {
        if rc.as_str().unwrap_or("").contains(IMAGE_PLACEHOLDER) {
            return Err(format!(
                "reasoning_content contains image special token '{IMAGE_PLACEHOLDER}'"
            ));
        }
    }
    Ok(())
}

/// Python's `_process_owned_images`: normalize private message copies in place, leaving the caller's blocks alone.
fn process_owned_images(messages: Vec<Value>) -> Result<(Vec<Value>, Vec<Value>), String> {
    let mut images: Vec<Value> = Vec::new();
    let mut messages = messages;
    for msg in messages.iter_mut() {
        validate_no_image_sp_tokens(msg)?;
        // A list `content` with no `content_blocks` becomes the blocks.
        let list_content_no_blocks = msg
            .get("content")
            .map(|c| c.is_array())
            .unwrap_or(false)
            && !msg.get("content_blocks").is_some();
        if list_content_no_blocks {
            if let Some(map) = msg.as_object_mut() {
                if let Some(content) = map.shift_remove("content") {
                    map.insert("content_blocks".to_string(), content);
                }
            }
        }
        if msg.get("content_blocks").map(py_truthy).unwrap_or(false) {
            let blocks = msg.get("content_blocks").and_then(Value::as_array).cloned().unwrap_or_default();
            let (new_blocks, message_images) = process_image_blocks(&blocks, IMAGE_PLACEHOLDER)?;
            images.extend(message_images);
            // Capture whether `content` is a string before mutably borrowing `msg`.
            let content_is_string = msg.get("content").map(|c| c.is_string()).unwrap_or(false);
            if let Some(map) = msg.as_object_mut() {
                map.insert("content_blocks".to_string(), Value::Array(new_blocks.clone()));
                if !content_is_string {
                    let texts: Vec<String> = new_blocks
                        .iter()
                        .filter(|b| field_str(b, "type") == "text")
                        .map(|b| b.get("text").and_then(Value::as_str).unwrap_or("").to_string())
                        .collect();
                    map.insert("content".to_string(), json!(texts.join("\n\n")));
                }
            }
        }
    }
    Ok((messages, images))
}

/// Python's `process_image_messages`: normalize image blocks and return their records in prompt order.
pub fn process_image_messages(messages: &[Value]) -> Result<(Vec<Value>, Vec<Value>), String> {
    let owned: Vec<Value> = messages.iter().cloned().collect();
    process_owned_images(owned)
}

/// Python's `_read_until_stop`: read text from `index` until one of the stop strings is found. Returns
/// `(new_index, content_before_stop, matched_stop)`; the matched stop is "" when none was found (Python's None).
pub fn read_until_stop(index: usize, text: &str, stop: &[&str]) -> (usize, String, String) {
    let mut min_pos = text.len();
    let mut matched_stop = String::new();
    for s in stop {
        if let Some(pos) = text[index..].find(*s) {
            let pos = index + pos;
            if pos < min_pos {
                min_pos = pos;
                matched_stop = (*s).to_string();
            }
        }
    }
    if !matched_stop.is_empty() {
        let content = &text[index..min_pos];
        let new_index = min_pos + matched_stop.len();
        (new_index, content.to_string(), matched_stop)
    } else {
        let content = &text[index..];
        (text.len(), content.to_string(), String::new())
    }
}

// ============================================================
// Reasoning effort rendering
// ============================================================

/// Python's `render_reasoning_effort`: the V4.1 numeric reasoning effort prefix (thinking mode, index 0 only).
pub fn render_reasoning_effort(index: i64, thinking_mode: &str, effort: Option<&Value>) -> Result<String, String> {
    let effort = match effort {
        None => Value::String(DEFAULT_REASONING_EFFORT.to_string()),
        Some(v) => v.clone(),
    };
    let is_int = effort.as_i64().is_some() && !effort.is_boolean();
    let int_in_range = is_int && {
        let n = effort.as_i64().unwrap();
        (1..=100).contains(&n)
    };
    let is_word = matches!(&effort, Value::String(s) if REASONING_EFFORT_MAPPINGS.iter().any(|(w, _)| w == s));
    if !(int_in_range || is_word) {
        let shown = value_text(&effort);
        let words: Vec<&str> = REASONING_EFFORT_MAPPINGS.iter().map(|(w, _)| *w).collect();
        return Err(format!(
            "Invalid reasoning effort for deepseek_v41: {shown}, should be int within [1,100] or {words:?}"
        ));
    }
    let budget = match &effort {
        Value::String(s) => REASONING_EFFORT_MAPPINGS
            .iter()
            .find(|(w, _)| w == s)
            .map(|(_, b)| *b)
            .unwrap_or(75),
        other => other.as_i64().unwrap_or(75),
    };
    if index == 0 && thinking_mode == "thinking" {
        Ok(format!(
            "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
        ))
    } else {
        Ok(String::new())
    }
}

// ============================================================
// Tools rendering
// ============================================================

/// Python's `TOOLS_TEMPLATE` (the `{placeholder}` fields are substituted by [`render_tools`]).
pub const TOOLS_TEMPLATE: &str = "## Tools\n\nYou have access to a set of tools to help answer the user's \
question. You can invoke tools by writing a \"<{dsml_token}{tc_block_name}>\" block like the following:\n\n\
<{dsml_token}{tc_block_name}>\n\
<{dsml_token}{tool_call_tag_name} name=\"$TOOL_NAME\">\n\
<{dsml_token}{tool_parameter_tag_name} name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE\
</{dsml_token}{tool_parameter_tag_name}>\n\
...\n\
</{dsml_token}{tool_call_tag_name}>\n\
<{dsml_token}{tool_call_tag_name} name=\"$TOOL_NAME2\">\n\
...\n\
</{dsml_token}{tool_call_tag_name}>\n\
</{dsml_token}{tc_block_name}>\n\n\
String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, \
arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n\
If thinking_mode is enabled (triggered by {thinking_start_token}), you MUST output your complete reasoning inside \
{thinking_start_token}...{thinking_end_token} BEFORE any tool calls or final response.\n\n\
Otherwise, output directly after {thinking_end_token} with tool calls or final response.\n\n\
### Available Tool Schemas\n\n\
{tool_schemas}\n\n\
You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";

/// Python's `render_tools`: the tool schemas in the V4.1 system prompt format.
pub fn render_tools(tools: &[Value]) -> Result<String, String> {
    let tools_json: Vec<String> = tools.iter().map(to_json).collect();
    Ok(TOOLS_TEMPLATE
        .replace("{tool_schemas}", &tools_json.join("\n"))
        .replace("{dsml_token}", DSML_TOKEN)
        .replace("{tc_block_name}", TOOL_CALLS_BLOCK_NAME)
        .replace("{tool_call_tag_name}", TOOL_CALL_TAG_NAME)
        .replace("{tool_parameter_tag_name}", TOOL_PARAMETER_TAG_NAME)
        .replace("{thinking_start_token}", THINKING_START)
        .replace("{thinking_end_token}", THINKING_END))
}

/// Python's `encode_arguments_to_dsml`: a tool call's arguments in the V4.1 DSML parameter format.
pub fn encode_arguments_to_dsml(tool_call: &Value) -> Result<String, String> {
    let mut arguments = tool_call.get("arguments").cloned().unwrap_or(Value::Null);
    if !arguments.is_object() {
        // Tolerate JSON strings, including double-encoded ones.
        for _ in 0..2 {
            match arguments.as_str() {
                Some(s) => match serde_json::from_str::<Value>(s) {
                    Ok(parsed) => arguments = parsed,
                    Err(_) => break,
                },
                None => break,
            }
        }
        if !arguments.is_object() {
            arguments = json!({"arguments": tool_call.get("arguments").cloned().unwrap_or(Value::Null)});
        }
    }
    let mut parts = Vec::new();
    if let Some(map) = arguments.as_object() {
        for (key, value) in map {
            let (is_str, rendered) = if value.is_string() {
                ("true", value.as_str().unwrap_or("").to_string())
            } else {
                ("false", to_json(value))
            };
            parts.push(format!(
                "<{DSML_TOKEN}{TOOL_PARAMETER_TAG_NAME} name=\"{key}\" string=\"{is_str}\">{rendered}\
                 </{DSML_TOKEN}{TOOL_PARAMETER_TAG_NAME}>"
            ));
        }
    }
    Ok(parts.join("\n"))
}

// ============================================================
// Message rendering
// ============================================================

thread_local! {
    /// Counts [`find_last_user_index`] calls, so the turn-boundary test can pin that the scan is not redone per
    /// message (Python patches the function to count; a thread-local counter is the Rust seam — a documented
    /// deviation).
    static FIND_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Reset the [`find_last_user_index`] call counter (test seam).
pub fn reset_find_call_count() {
    FIND_CALLS.with(|c| c.set(0));
}

/// The [`find_last_user_index`] call count since the last reset (test seam).
pub fn find_call_count() -> u64 {
    FIND_CALLS.with(|c| c.get())
}

/// Python's `find_last_user_index`: the index of the last user message. A mid-conversation system message
/// counts as a user message; a user message holding only tool results does not start a new turn.
pub fn find_last_user_index(messages: &[Value]) -> i64 {
    FIND_CALLS.with(|c| c.set(c.get() + 1));
    let mut last = -1i64;
    for idx in (0..messages.len()).rev() {
        let role = field_str(&messages[idx], "role");
        if role == "user" || (role == "system" && idx as i64 > 0) {
            if let Some(blocks) = msg_blocks(&messages[idx]) {
                if !blocks.is_empty() {
                    let has_texty = blocks.iter().any(|b| {
                        matches!(field_str(b, "type"), "text" | "image" | "image_url")
                    });
                    if !has_texty {
                        continue;
                    }
                }
            }
            last = idx as i64;
            break;
        }
    }
    last
}

fn msg_blocks(msg: &Value) -> Option<&Vec<Value>> {
    msg.get("content_blocks").and_then(Value::as_array)
}

/// Python's `render_message`: one message at `index` in its V4.1 encoded form.
#[allow(clippy::too_many_arguments)]
pub fn render_message(
    index: i64,
    messages: &[Value],
    thinking_mode: &str,
    drop_thinking: bool,
    reasoning_effort: Option<&Value>,
    last_user_idx: Option<i64>,
) -> Result<String, String> {
    if index < 0 || index as usize >= messages.len() {
        return Err(format!("Message index out of range: {index}"));
    }
    if thinking_mode != "chat" && thinking_mode != "thinking" {
        return Err(format!("Invalid thinking_mode `{thinking_mode}`"));
    }
    let msg = &messages[index as usize];
    let last_user_idx = last_user_idx.unwrap_or_else(|| find_last_user_index(messages));
    let role = field_str(msg, "role");
    let content = msg.get("content").cloned().unwrap_or(Value::Null);
    let tools = msg.get("tools").cloned();
    let response_format = msg.get("response_format").cloned();
    let tool_calls = msg.get("tool_calls").cloned();
    let reasoning_content = msg.get("reasoning_content").cloned().unwrap_or(Value::Null);
    let wo_eos = msg.get("wo_eos").and_then(Value::as_bool).unwrap_or(false);

    let tools_conv: Option<Vec<Value>> = match &tools {
        Some(t) if py_truthy(t) => Some(tools_from_openai_format(t.as_array().map(Vec::as_slice).unwrap_or_default())?),
        _ => None,
    };
    let tool_calls_conv: Option<Vec<Value>> = match &tool_calls {
        Some(t) if py_truthy(t) => {
            Some(tool_calls_from_openai_format(t.as_array().map(Vec::as_slice).unwrap_or_default())?)
        }
        _ => None,
    };

    let reasoning_effort_prompt = render_reasoning_effort(index, thinking_mode, reasoning_effort)?;
    let mut prompt = if index == 0 && (!reasoning_effort_prompt.is_empty() || role == "system") {
        SYSTEM_SP.to_string()
    } else {
        String::new()
    };
    prompt.push_str(&reasoning_effort_prompt);

    match role {
        "system" => {
            if index > 0 {
                prompt.push_str(SYSTEM_SP);
            }
            prompt.push_str(&content_or_empty(&content));
            if let Some(tools) = &tools_conv {
                if !tools.is_empty() {
                    prompt.push_str("\n\n");
                    prompt.push_str(&render_tools(tools)?);
                }
            }
            if let Some(rf) = &response_format {
                if py_truthy(rf) {
                    prompt.push_str("\n\n");
                    prompt.push_str(&format!(
                        "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:{}",
                        to_json(rf)
                    ));
                }
            }
        }
        "user" => {
            prompt.push_str(USER_SP);
            match msg_blocks(msg).filter(|b| !b.is_empty()) {
                Some(blocks) => {
                    let mut parts: Vec<String> = Vec::new();
                    for block in blocks {
                        match field_str(block, "type") {
                            "text" => parts.push(block.get("text").and_then(Value::as_str).unwrap_or("").to_string()),
                            "tool_result" => {
                                let tool_content = block.get("content").cloned().unwrap_or(Value::Null);
                                let rendered = if let Some(list) = tool_content.as_array() {
                                    let mut text_parts = Vec::new();
                                    for b in list {
                                        if field_str(b, "type") == "text" {
                                            text_parts
                                                .push(b.get("text").and_then(Value::as_str).unwrap_or("").to_string());
                                        } else {
                                            text_parts.push(format!("[Unsupported {}]", field_str(b, "type")));
                                        }
                                    }
                                    text_parts.join("\n\n")
                                } else {
                                    content_or_empty(&tool_content)
                                };
                                parts.push(format!("<tool_result>{rendered}</tool_result>"));
                            }
                            other => parts.push(format!("[Unsupported {other}]")),
                        }
                    }
                    prompt.push_str(&parts.join("\n\n"));
                }
                None => prompt.push_str(&content_or_empty(&content)),
            }
        }
        "latest_reminder" => {
            prompt.push_str(LATEST_REMINDER_SP);
            prompt.push_str(&value_text(&content));
        }
        "tool" => {
            return Err(
                "deepseek_v41 merges tool messages into user; please preprocess with merge_tool_messages()"
                    .to_string(),
            );
        }
        "assistant" => {
            let mut thinking_part = String::new();
            let mut tc_content = String::new();
            if let Some(tcs) = &tool_calls_conv {
                if !tcs.is_empty() {
                    let mut tc_list = Vec::new();
                    for tc in tcs {
                        let name = tool_name_for_encoding(tc)?;
                        let args = encode_arguments_to_dsml(tc)?;
                        tc_list.push(format!(
                            "<{DSML_TOKEN}{TOOL_CALL_TAG_NAME} name=\"{name}\">\n{args}\n\
                             </{DSML_TOKEN}{TOOL_CALL_TAG_NAME}>"
                        ));
                    }
                    tc_content.push_str("\n\n");
                    tc_content.push_str(&format!(
                        "<{DSML_TOKEN}{TOOL_CALLS_BLOCK_NAME}>\n{}\n</{DSML_TOKEN}{TOOL_CALLS_BLOCK_NAME}>",
                        tc_list.join("\n")
                    ));
                }
            }
            let summary_content = content_or_empty(&content);
            let rc = content_or_empty(&reasoning_content);
            let prev_has_task = index - 1 >= 0
                && messages[(index - 1) as usize]
                    .get("task")
                    .map(|t| !t.is_null())
                    .unwrap_or(false);
            if thinking_mode == "thinking" && !prev_has_task {
                if !drop_thinking || index > last_user_idx {
                    thinking_part = format!("{rc}{THINKING_END}");
                }
            }
            if wo_eos {
                prompt.push_str(&format!("{thinking_part}{summary_content}{tc_content}"));
            } else {
                prompt.push_str(&format!("{thinking_part}{summary_content}{tc_content}{EOS_TOKEN}"));
            }
        }
        other => return Err(format!("Unknown role: {other}")),
    }

    // Append transition tokens based on what follows.
    if ((index + 1) as usize) < messages.len() {
        let next_role = field_str(&messages[(index + 1) as usize], "role");
        if next_role != "assistant" && next_role != "latest_reminder" {
            return Ok(prompt);
        }
    }
    let task = msg.get("task").cloned().unwrap_or(Value::Null);
    if !task.is_null() {
        let task_str = task.as_str().unwrap_or("");
        if !VALID_TASKS.contains(&task_str) {
            return Err(format!("Invalid task: '{task_str}'. Valid tasks are: {VALID_TASKS:?}"));
        }
        let task_sp = ds_task_sp_token(task_str);
        if task_str != "action" {
            prompt.push_str(task_sp);
        } else {
            prompt.push_str(ASSISTANT_SP);
            prompt.push_str(if thinking_mode != "thinking" { THINKING_END } else { THINKING_START });
            prompt.push_str(task_sp);
        }
    } else if role == "user" || (role == "system" && index > 0) {
        prompt.push_str(ASSISTANT_SP);
        if !drop_thinking && thinking_mode == "thinking" {
            prompt.push_str(THINKING_START);
        } else if drop_thinking && thinking_mode == "thinking" && index >= last_user_idx {
            prompt.push_str(THINKING_START);
        } else {
            prompt.push_str(THINKING_END);
        }
    }
    Ok(prompt)
}

// ============================================================
// Main encoding
// ============================================================

/// Python's `_drop_thinking_messages`: drop `reasoning_content` and non-essential messages before the last
/// user message.
fn drop_thinking_messages(messages: &[Value]) -> Vec<Value> {
    let last_user_idx = find_last_user_index(messages);
    let mut result = Vec::new();
    for (idx, msg) in messages.iter().enumerate() {
        let role = field_str(msg, "role");
        let keep = matches!(role, "user" | "system" | "tool" | "latest_reminder" | "direct_search_results")
            || idx as i64 >= last_user_idx;
        if keep {
            result.push(msg.clone());
        } else if role == "assistant" {
            let mut m = msg.clone();
            if let Some(map) = m.as_object_mut() {
                map.shift_remove("reasoning_content");
            }
            result.push(m);
        }
    }
    result
}

/// Python's `_encode_messages_text`: encode preprocessed (text-only) messages.
fn encode_messages_text(
    messages: &[Value],
    thinking_mode: &str,
    context: &[Value],
    drop_thinking: bool,
    add_default_bos_token: bool,
    reasoning_effort: Option<&Value>,
) -> Result<String, String> {
    let mut full: Vec<Value> = context.to_vec();
    full.extend_from_slice(messages);
    let mut prompt = if add_default_bos_token && context.is_empty() {
        BOS_TOKEN.to_string()
    } else {
        String::new()
    };
    let mut effective_drop_thinking = drop_thinking;
    if full.iter().any(|m| m.get("tools").map(py_truthy).unwrap_or(false)) {
        effective_drop_thinking = false;
    }
    let num_to_render: usize;
    let context_len: i64;
    let last_user_idx: i64;
    if thinking_mode == "thinking" && effective_drop_thinking {
        full = drop_thinking_messages(&full);
        let rendered = full.len() as i64 - drop_thinking_messages(context).len() as i64;
        num_to_render = rendered.max(0) as usize;
        context_len = full.len() as i64 - rendered;
        last_user_idx = find_last_user_index(&full);
    } else {
        num_to_render = messages.len();
        context_len = context.len() as i64;
        last_user_idx = -1;
    }
    for idx in 0..num_to_render {
        prompt.push_str(&render_message(
            idx as i64 + context_len,
            &full,
            thinking_mode,
            effective_drop_thinking,
            reasoning_effort,
            Some(last_user_idx),
        )?);
    }
    Ok(prompt)
}

/// The result of [`encode_messages`] with `return_multi_modal_data`.
pub struct MultiModalEncode {
    pub prompt: String,
    pub images: Vec<Value>,
}

/// Python's `encode_messages`: encode text or multimodal messages. `context` is an empty slice for none.
fn encode_inner(
    messages: &[Value],
    thinking_mode: &str,
    context: &[Value],
    drop_thinking: bool,
    add_default_bos_token: bool,
    reasoning_effort: Option<&Value>,
    return_multi_modal_data: bool,
) -> Result<MultiModalEncode, String> {
    // Validate before merging can discard message-level textual fields.
    for msg in context.iter().chain(messages.iter()) {
        validate_no_image_sp_tokens(msg)?;
    }
    // Collect images only after tool results are in their final prompt order.
    let merged_context = merge_tool_messages(context);
    let mut merged_messages = merge_tool_messages(messages);
    let combined = sort_tool_results_by_call_order(
        merged_context.iter().cloned().chain(merged_messages.iter().cloned()).collect(),
    );
    merged_messages = combined[merged_context.len()..].to_vec();
    let (processed_context, _) = process_owned_images(merged_context)?;
    let (processed_messages, images) = process_owned_images(merged_messages)?;
    let prompt = encode_messages_text(
        &processed_messages,
        thinking_mode,
        &processed_context,
        drop_thinking,
        add_default_bos_token,
        reasoning_effort,
    )?;
    Ok(MultiModalEncode {
        prompt,
        images: if return_multi_modal_data { images } else { Vec::new() },
    })
}

/// Python's `encode_messages` (text-only): the prompt string.
pub fn encode_messages(
    messages: &[Value],
    thinking_mode: &str,
    context: &[Value],
    drop_thinking: bool,
    reasoning_effort: Option<&Value>,
) -> Result<String, String> {
    encode_inner(messages, thinking_mode, context, drop_thinking, true, reasoning_effort, false)
        .map(|encoded| encoded.prompt)
}

/// Python's `encode_messages(..., return_multi_modal_data=True)`: the prompt and the image records.
pub fn encode_messages_multimodal(
    messages: &[Value],
    thinking_mode: &str,
    context: &[Value],
    drop_thinking: bool,
    reasoning_effort: Option<&Value>,
) -> Result<MultiModalEncode, String> {
    encode_inner(messages, thinking_mode, context, drop_thinking, true, reasoning_effort, true)
}

// ============================================================
// Parsing (decoding model output)
// ============================================================

/// Python's `parse_tool_calls`: parse DSML tool calls from text starting at `index`. Returns
/// `(new_index, last_stop_token, tool_calls)`.
///
/// The repeated `stop_token` assignments mirror the Python streaming parser (every read reassigns it, and the
/// loop conditions test it); a few intermediate values are overwritten before being read, hence the allow.
#[allow(unused_assignments)]
pub fn parse_tool_calls(index: usize, text: &str) -> Result<(usize, String, Vec<Value>), String> {
    let mut tool_calls: Vec<Value> = Vec::new();
    let mut stop_token = String::new();
    let tool_calls_end_token = format!("</{DSML_TOKEN}{TOOL_CALLS_BLOCK_NAME}>");
    let tool_call_start_token = format!("<{DSML_TOKEN}{TOOL_CALL_TAG_NAME}");
    // Python's `tool_call_end_token` carries no trailing `>`: the `>` that closes an invoke is left for the
    // next read, which is exactly what makes the separator check (a `>` followed by a newline) pass on the
    // following iteration.
    let tool_call_end_token = format!("</{DSML_TOKEN}{TOOL_CALL_TAG_NAME}");
    let tool_parameter_start_token = format!("<{DSML_TOKEN}{TOOL_PARAMETER_TAG_NAME}");
    let tool_parameter_end_token = format!("/{DSML_TOKEN}{TOOL_PARAMETER_TAG_NAME}");

    let mut index = index;
    while index < text.len() {
        let (next, between, stopped) = read_until_stop(
            index,
            text,
            &[tool_call_start_token.as_str(), tool_calls_end_token.as_str()],
        );
        index = next;
        stop_token = stopped;
        if between != ">\n" {
            return Err(format!("Tool call format error: expected '>\\n' but got '{between}'"));
        }
        if stop_token == tool_calls_end_token {
            break;
        }
        if stop_token.is_empty() {
            return Err("Missing special token in tool calls".to_string());
        }
        let (next, tool_name_content, stopped) = read_until_stop(
            index,
            text,
            &[tool_parameter_start_token.as_str(), tool_call_end_token.as_str()],
        );
        index = next;
        stop_token = stopped;
        let tool_name = {
            static NAME_RE: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
                // `^\s*name="(.*?)">\n$` with DOTALL. Python's `$` also matches immediately before a single
                // trailing newline (an invoke with empty arguments renders `">\n\n"`); the regex crate's `$` is
                // an absolute end, so allow one optional extra newline and anchor to `\z`.
                regex::Regex::new(r#"(?s)^\s*name="(.*?)">\n\n?\z"#).unwrap()
            });
            let found: Vec<&str> = NAME_RE
                .captures(tool_name_content.as_str())
                .map(|c| vec![c.get(1).map(|m| m.as_str()).unwrap_or("")])
                .unwrap_or_default();
            if found.len() != 1 {
                return Err(format!("Tool name format error: '{tool_name_content}'"));
            }
            found[0].to_string()
        };
        let mut tool_args: Vec<(String, String, String)> = Vec::new();
        while stop_token == tool_parameter_start_token {
            let (next, param_content, stopped) =
                read_until_stop(index, text, &[tool_parameter_end_token.as_str()]);
            index = next;
            stop_token = stopped;
            let (param_name, string, param_value) = {
                static PARAM_RE: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
                    // `^ name="(.*?)" string="(true|false)">(.*?)<$` with DOTALL.
                    regex::Regex::new(r#"(?s)^ name="(.*?)" string="(true|false)">(.*?)<$"#).unwrap()
                });
                let caps = PARAM_RE.captures(param_content.as_str());
                let caps = match caps {
                    Some(c) => c,
                    None => return Err(format!("Parameter format error: '{param_content}'")),
                };
                (
                    caps.get(1).map(|m| m.as_str()).unwrap_or("").to_string(),
                    caps.get(2).map(|m| m.as_str()).unwrap_or("").to_string(),
                    caps.get(3).map(|m| m.as_str()).unwrap_or("").to_string(),
                )
            };
            if tool_args.iter().any(|(n, _, _)| *n == param_name) {
                return Err(format!("Duplicate parameter name: '{param_name}'"));
            }
            tool_args.push((param_name, param_value, string));
            let (next, content, stopped) = read_until_stop(
                index,
                text,
                &[tool_parameter_start_token.as_str(), tool_call_end_token.as_str()],
            );
            index = next;
            stop_token = stopped;
            if content != ">\n" {
                return Err(format!("Parameter format error: expected '>\\n' but got '{content}'"));
            }
        }
        tool_calls.push(decode_dsml_to_arguments(&tool_name, &tool_args)?);
    }
    Ok((index, stop_token, tool_calls))
}

/// Python's `parse_message_from_completion_text`: a model completion into a structured assistant message.
///
/// The `summary_content`/`stop_token` initializations and the intermediate `stop_token` assignments mirror the
/// Python streaming parser; a few are overwritten before being read, hence the allow.
#[allow(unused_assignments)]
pub fn parse_message_from_completion_text(text: &str, thinking_mode: &str) -> Value {
    let mut summary_content = String::new();
    let mut reasoning_content = String::new();
    let mut tool_calls: Vec<Value> = Vec::new();
    let mut index = 0usize;
    let mut stop_token = String::new();
    let tool_calls_start_token = format!("\n\n<{DSML_TOKEN}{TOOL_CALLS_BLOCK_NAME}");

    let is_thinking = thinking_mode == "thinking";
    let mut is_tool_calling = false;

    if is_thinking {
        let (next, delta, stopped) =
            read_until_stop(index, text, &[THINKING_END, tool_calls_start_token.as_str()]);
        index = next;
        reasoning_content = delta;
        stop_token = stopped;
        assert_eq!(stop_token, THINKING_END, "Invalid thinking format: missing </think>");
    }

    let (next, delta, stopped) =
        read_until_stop(index, text, &[EOS_TOKEN, tool_calls_start_token.as_str()]);
    index = next;
    summary_content = delta;
    stop_token = stopped;
    if stop_token == tool_calls_start_token {
        is_tool_calling = true;
    } else {
        assert_eq!(stop_token, EOS_TOKEN, "Invalid format: missing EOS token");
    }

    if is_tool_calling {
        let (next, stopped, calls) = parse_tool_calls(index, text).unwrap_or_else(|e| panic!("{e}"));
        index = next;
        stop_token = stopped;
        tool_calls = calls;

        let (next, tool_ends, stopped) = read_until_stop(index, text, &[EOS_TOKEN]);
        index = next;
        stop_token = stopped;
        assert!(tool_ends.is_empty(), "Unexpected content after tool calls");
    }

    assert_eq!(text.len(), index, "Unexpected content at end");
    assert!(
        stop_token == EOS_TOKEN || stop_token.is_empty(),
        "Unexpected content at end"
    );

    for sp_token in [BOS_TOKEN, EOS_TOKEN, THINKING_START, THINKING_END, DSML_TOKEN] {
        assert!(
            !summary_content.contains(sp_token) && !reasoning_content.contains(sp_token),
            "Unexpected special token '{sp_token}' in content"
        );
    }

    json!({
        "role": "assistant",
        "content": summary_content,
        "reasoning_content": reasoning_content,
        "tool_calls": tool_calls_to_openai_format(&tool_calls),
    })
}


// ============================================================
// Tests (mirror serve/tests/test_deepseek41_encoding.py)
// ============================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirror `ToolHistory.test_turn_boundary_is_not_rescanned_for_each_result`.
    ///
    /// Documented deviation: Python spies on `find_last_user_index` via `unittest.mock.patch(..., wraps=…)`;
    /// the Rust port exposes the same count through the thread-local seam [`reset_find_call_count`] /
    /// [`find_call_count`] that `find_last_user_index` increments itself.
    #[test]
    fn test_turn_boundary_is_not_rescanned_for_each_result() {
        let mut history: Vec<Value> = vec![json!({"role": "user", "content": "start"})];
        for i in 0..32 {
            history.push(json!({"role": "assistant", "content": i.to_string(), "reasoning_content": "plan"}));
            history.push(json!({"role": "tool", "content": "result"}));
        }
        for (mode, drop) in [("thinking", true), ("thinking", false), ("chat", true)] {
            reset_find_call_count();
            let prompt = encode_messages(&history, mode, &[], drop, None).expect("encode_messages");
            let calls = find_call_count();
            if mode == "thinking" && drop {
                assert!(calls <= 3, "{mode}/{drop}: find_last_user_index ran {calls} times, want <= 3");
            } else {
                assert_eq!(calls, 0, "{mode}/{drop}: find_last_user_index must not run");
            }
            let want_plans = if mode == "thinking" { 32 } else { 0 };
            assert_eq!(prompt.matches("plan").count(), want_plans, "{mode}/{drop}");
            assert_eq!(prompt.matches("result</tool_result>").count(), 32, "{mode}/{drop}");
        }
    }

    /// Mirror `ToolHistory.test_render_uses_filtered_context_and_mid_system_boundary`.
    #[test]
    fn test_render_uses_filtered_context_and_mid_system_boundary() {
        let context = vec![json!({"role": "user", "content": "first"})];
        let messages = vec![
            json!({"role": "assistant", "content": "old", "reasoning_content": "omit"}),
            json!({"role": "system", "content": "next"}),
            json!({"role": "assistant", "content": "new", "reasoning_content": "retain"}),
            json!({"role": "tool", "content": "result"}),
        ];
        let mut combined = context.clone();
        combined.extend_from_slice(&messages);
        let full = merge_tool_messages(&combined);
        let mut expected = String::new();
        for i in 1..full.len() as i64 {
            // Python `render_message(i, full, "thinking")`: drop_thinking=True, effort=None, last_user_idx=None.
            expected.push_str(&render_message(i, &full, "thinking", true, None, None).expect("render_message"));
        }
        assert!(expected.contains("retain"));
        assert!(!expected.contains("omit"));
        assert_eq!(
            encode_messages(&messages, "thinking", &context, true, None).expect("encode_messages"),
            expected
        );
    }

    /// Mirror `ToolHistory.test_repeated_encoding_keeps_caller_blocks_and_media_independent`.
    #[test]
    fn test_repeated_encoding_keeps_caller_blocks_and_media_independent() {
        let image = json!({"type": "image", "source": {"type": "base64", "data": "abc"}});
        let messages = vec![
            json!({"role": "user", "content": [{"type": "text", "text": "start"}]}),
            json!({"role": "tool", "content": [image]}),
        ];
        let original = messages.clone();
        let mut mm = encode_messages_multimodal(&messages, "chat", &[], false, None).expect("encode_messages");
        let prompt = mm.prompt.clone();
        mm.images[0]["source"]["data"] = json!("changed");
        assert_eq!(messages, original, "returned media must not alias the caller's blocks");
        assert_eq!(encode_messages(&messages, "chat", &[], true, None).expect("encode_messages"), prompt);
        let tool_msg = messages[1].clone();
        let (_msgs, mut images) = process_image_messages(&[tool_msg]).expect("process_image_messages");
        images[0]["source"]["data"] = json!("changed");
        assert_eq!(messages, original, "process_image_messages must not touch the caller's blocks");
    }

    /// Encoder-level round-trip: what [`encode_messages`] writes, [`parse_message_from_completion_text`]
    /// reads back. The full Python mirror (`test_matches_the_encoders_own_parser`) additionally feeds the
    /// completion through `DeepseekParser`; that half lives in the `deepseek41` dialect tests. This pins the
    /// encoder's own parse side — DSML tool calls with empty and multi-parameter arguments included.
    #[test]
    fn test_completion_round_trips_through_the_parsers_own_reader() {
        let assistant = json!({"role": "assistant", "content": "Looking.", "reasoning_content": "hmm",
            "tool_calls": [
                {"function": {"name": "f", "arguments": {"a": "x\ny", "b": [1, {"c": null}], "d": 2.5}}},
                {"function": {"name": "g", "arguments": {}}}
            ]});
        let messages = vec![json!({"role": "user", "content": "q"}), assistant];
        let text = encode_messages(&messages, "thinking", &[], false, None).expect("encode_messages");
        let marker = format!("{ASSISTANT_SP}{THINKING_START}");
        let start = text.find(&marker).expect("assistant think marker") + marker.len();
        let parsed = parse_message_from_completion_text(&text[start..], "thinking");
        assert_eq!(parsed["reasoning_content"], json!("hmm"));
        assert_eq!(parsed["content"], json!("Looking."));
        let calls = parsed["tool_calls"].as_array().expect("tool_calls array");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0]["function"]["name"], json!("f"));
        assert_eq!(calls[1]["function"]["name"], json!("g"));
        let f_args: Value =
            serde_json::from_str(calls[0]["function"]["arguments"].as_str().expect("f arguments")).unwrap();
        assert_eq!(f_args["a"], json!("x\ny"));
        assert_eq!(f_args["b"], json!([1, {"c": null}]));
        assert_eq!(f_args["d"], json!(2.5));
        let g_args: Value =
            serde_json::from_str(calls[1]["function"]["arguments"].as_str().expect("g arguments")).unwrap();
        assert_eq!(g_args, json!({}));
    }

    /// [`parse_tool_calls`] reads a DSML calls block directly (the index points just past the block opener,
    /// exactly as `parse_message_from_completion_text` calls it). Pins the empty-`tool_call_end_token` fix:
    /// the `>` that closes an invoke is left for the next read, so the `">\n"` separator checks pass.
    #[test]
    fn test_parse_tool_calls_reads_dsml_invokes() {
        let text = format!(
            ">\n<{d}{inv} name=\"get_weather\">\n<{d}{par} name=\"city\" string=\"true\">NYC</{d}{par}>\n</{d}{inv}>\n</{d}{calls}>",
            d = DSML_TOKEN,
            inv = TOOL_CALL_TAG_NAME,
            par = TOOL_PARAMETER_TAG_NAME,
            calls = TOOL_CALLS_BLOCK_NAME,
        );
        let (next, stop, calls) = parse_tool_calls(0, &text).expect("parse_tool_calls");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["name"], json!("get_weather"));
        let args: Value = serde_json::from_str(calls[0]["arguments"].as_str().expect("arguments")).unwrap();
        assert_eq!(args, json!({"city": "NYC"}));
        assert_eq!(stop, format!("</{DSML_TOKEN}{TOOL_CALLS_BLOCK_NAME}>"));
        assert_eq!(next, text.len());
    }
}
