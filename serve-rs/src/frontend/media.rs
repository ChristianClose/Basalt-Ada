#[allow(unused_imports)]
use super::*;

// =========================================================================== request converters
//
// The `serve/frontend.py` request side: `openai_to_messages` / `anthropic_to_messages` normalise an API
// request into the chat template's message form, plus the shared content/tool helpers they build on.
//
// Python→Rust correspondence:
// - Python's `TextParts` (a `str` subclass joining several text parts, keeping `.parts` for an encoder that
//   tokenizes each part on its own) is a plain `Value::String` here: the joined text is what every template
//   reads, and the Qwen4 encoder re-derives the parts from the original request through its own typed path, so
//   the `.parts` distinction is not carried at this layer. `place_late_system`'s `isinstance(content, str)`
//   test becomes `content.is_str()`, which covers both forms exactly as Python's does.
// - The kwargs chain of `openai_to_messages` is `qwen4::thinking_kwargs` (already ported and tested there);
//   the typed `ThinkingKwargs` is rendered back to a JSON object by `thinking_kwargs_to_value`. The Anthropic
//   chain is a different precedence (thinking/output_config/budget_tokens) and is assembled directly here.
// - Python's module-level `_TOOL_ORDERS` (an LRU `OrderedDict` of seen tool-name orders, guarded by a lock) is
//   a `Mutex<Vec<Vec<String>>>` global; the oldest-first eviction and the "closest remembered order sharing at
//   least half the names" search are kept.
// - Python's `ToolsWithDeferred` (a `list` of eager + deferred tools carrying a `result` method) is split into
//   `AnthropicTools { list, deferred }`: the list the template/grammar/parser sees, plus the deferred-tool
//   resolver (`DeferredTools`) when any tool is deferred. `result` is a method on `DeferredTools`.
// - Python's `int(tokens)` coercion in `budget_effort` is `int_value`; a value it cannot coerce is skipped
//   (Python's `budget_effort` returns `{}`), so the kwargs simply gain nothing.

/// Client spellings of an image content part.
pub const IMAGE_PARTS: &[&str] = &["image_url", "input_image", "image"];
/// Client spellings of a video content part.
pub const VIDEO_PARTS: &[&str] = &["video_url", "input_video", "video"];
/// A video part's own sampling keys, as vLLM takes them.
pub const VIDEO_OPTIONS: &[&str] = &["fps", "max_frames"];
/// The start of Claude Code's per-request billing header.
pub const BILLING_HEADER: &str = "x-anthropic-billing-header:";
/// All definitions expanded from tool references in one request.
pub const MAX_TOOL_REFERENCE_BYTES: i64 = 64 << 20;
/// The remembered tool orders kept, least recently used first.
pub(super) const TOOL_ORDERS_MAX: usize = 64;

/// The order of tool names seen, least recently used first (Python's `_TOOL_ORDERS`).
pub(super) static TOOL_ORDERS: LazyLock<Mutex<VecDeque<Vec<String>>>> = LazyLock::new(|| Mutex::new(VecDeque::new()));

/// Forget the remembered tool orders (Python's `frontend._TOOL_ORDERS.clear()`).
pub(crate) fn clear_tool_orders() {
    if let Ok(mut orders) = TOOL_ORDERS.lock() {
        orders.clear();
    }
}

/// Python's `type(value).__name__`, for the tool-schema error texts that name a value's type.
pub(super) fn py_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                "int"
            } else {
                "float"
            }
        }
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// Python's `int(value)`: a bool is 0/1, a whole number is itself, a float truncates toward zero, a numeric
/// string is parsed, and anything else is `None` (Python's `TypeError`/`ValueError`).
pub(super) fn int_value(value: &Value) -> Option<i64> {
    match value {
        Value::Bool(b) => Some(*b as i64),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Some(i)
            } else if let Some(u) = n.as_u64() {
                Some(u as i64)
            } else {
                n.as_f64().map(|f| f.trunc() as i64)
            }
        }
        Value::String(s) => s.trim().parse::<i64>().ok(),
        _ => None,
    }
}

/// A tool's name, the key `stable_tool_order` orders by.
pub(super) fn tool_name(t: &Value) -> String {
    t.get("name").and_then(Value::as_str).unwrap_or("").to_string()
}

// ------------------------------------------------------------------------- content helpers

/// Python's `_text_of`: the text of a message or tool result's content, joined into one string.
pub(super) fn text_of(content: &Value) -> Result<Value, String> {
    if content.is_null() {
        return Ok(Value::String(String::new()));
    }
    if let Some(s) = content.as_str() {
        return Ok(Value::String(s.to_string()));
    }
    let parts: Vec<&Value> = if content.as_object().is_some() {
        vec![content]
    } else if let Some(arr) = content.as_array() {
        arr.iter().collect()
    } else {
        return Err("content must be a string, list, or object".to_string());
    };
    let mut out: Vec<String> = Vec::new();
    for part in parts {
        if !part.is_object() {
            continue;
        }
        let type_is_text = match part.get("type") {
            None | Some(Value::Null) => true,
            Some(v) => matches!(v.as_str(), Some("text") | Some("input_text")),
        };
        if type_is_text {
            let text = match part.get("text") {
                None | Some(Value::Null) => String::new(),
                Some(Value::String(s)) => s.clone(),
                Some(_) => return Err("content text must be a string".to_string()),
            };
            out.push(text);
        }
    }
    Ok(Value::String(out.join("")))
}

/// Python's `_has_image`: whether a content list holds an image or video part.
pub(super) fn has_image(content: &Value) -> bool {
    content.as_array().is_some_and(|parts| {
        parts.iter().any(|p| {
            p.is_object()
                && p.get("type")
                    .and_then(Value::as_str)
                    .is_some_and(|k| IMAGE_PARTS.contains(&k) || VIDEO_PARTS.contains(&k))
        })
    })
}

/// Python's `_image_source`: an image part's source as a data: URL, http(s) URL or local path.
pub(super) fn image_source(part: &Value) -> String {
    let kind = part.get("type").and_then(Value::as_str).unwrap_or("");
    if kind == "image" {
        let empty = Value::Object(Map::new());
        let src = part.get("source").filter(|s| s.is_object()).unwrap_or(&empty);
        if src.get("type").and_then(Value::as_str) == Some("base64") {
            let media = src.get("media_type").and_then(Value::as_str).unwrap_or("image/png");
            let data = src.get("data").and_then(Value::as_str).unwrap_or("");
            return format!("data:{media};base64,{data}");
        }
        let url = src.get("url").and_then(Value::as_str).filter(|u| !u.is_empty());
        let path = src.get("path").and_then(Value::as_str).filter(|p| !p.is_empty());
        return url.or(path).unwrap_or("").to_string();
    }
    let mut url = part.get("image_url");
    if let Some(u) = url {
        if u.is_object() {
            url = u.get("url");
        }
    }
    url.and_then(Value::as_str).filter(|s| !s.is_empty()).unwrap_or("").to_string()
}

/// Python's `_video_source`: a video part's source as a data: URL, http(s) URL or local path.
pub(super) fn video_source(part: &Value) -> String {
    let kind = part.get("type").and_then(Value::as_str).unwrap_or("");
    let source = part.get("source");
    if kind == "video" && source.is_some_and(|s| !s.is_null()) {
        let src = source.unwrap();
        if let Some(s) = src.as_str() {
            return s.to_string();
        }
        let empty = Value::Object(Map::new());
        let src = if src.is_object() { src } else { &empty };
        if src.get("type").and_then(Value::as_str) == Some("base64") {
            let media = src.get("media_type").and_then(Value::as_str).unwrap_or("video/mp4");
            let data = src.get("data").and_then(Value::as_str).unwrap_or("");
            return format!("data:{media};base64,{data}");
        }
        let url = src.get("url").and_then(Value::as_str).filter(|u| !u.is_empty());
        let path = src.get("path").and_then(Value::as_str).filter(|p| !p.is_empty());
        return url.or(path).unwrap_or("").to_string();
    }
    let mut url = part.get("video_url").filter(|v| !v.is_null());
    if url.is_none() {
        if let Some(iv) = part.get("input_video").filter(|v| v.is_object()) {
            if let Some(data) = iv.get("data").filter(|d| is_truthy(d)) {
                let format = iv.get("format").and_then(Value::as_str).filter(|f| !f.is_empty()).unwrap_or("mp4");
                let data_str = data.as_str().unwrap_or("");
                return format!("data:video/{format};base64,{data_str}");
            }
            url = iv.get("url").filter(|v| !v.is_null());
        }
    }
    if let Some(u) = url {
        if u.is_object() {
            url = u.get("url").filter(|v| !v.is_null());
        }
    }
    url.and_then(Value::as_str).filter(|s| !s.is_empty()).unwrap_or("").to_string()
}

/// Python's `_video_item`: the template's video item — its source and the sampling the part asks for.
pub(super) fn video_item(part: &Value) -> Value {
    let mut item = json!({"type": "video", "source": video_source(part)});
    let mut holders: Vec<&Value> = vec![part];
    for key in ["video_url", "input_video"] {
        if let Some(v) = part.get(key).filter(|v| v.is_object()) {
            holders.push(v);
        }
    }
    if let Some(obj) = item.as_object_mut() {
        for key in VIDEO_OPTIONS {
            for holder in &holders {
                if let Some(v) = holder.get(key).filter(|v| !v.is_null()) {
                    obj.insert((*key).to_string(), v.clone());
                    break;
                }
            }
        }
    }
    item
}

/// Python's `_parts_of`: the one form of message and tool result content in every API — a string without images
/// or videos, else its list of text, image and video items. Documents become their text and page images first.
pub(super) fn parts_of(content: &Value) -> Result<Value, String> {
    let mut content = content.clone();
    if content.is_object() {
        content = Value::Array(vec![content]);
    } else if !content.is_null() && !content.is_string() && !content.is_array() {
        return Err("content must be a string, list, or object".to_string());
    }
    if has_document(&content) {
        let parts = content.as_array().cloned().unwrap_or_default();
        content = Value::Array(expand_documents(&parts)?);
    }
    if !has_image(&content) {
        return text_of(&content);
    }
    let mut items: Vec<Value> = Vec::new();
    let parts = content.as_array().cloned().unwrap_or_default();
    for part in parts {
        if !part.is_object() {
            continue;
        }
        let kind = part.get("type");
        let kind_str = kind.and_then(Value::as_str).unwrap_or("");
        if IMAGE_PARTS.contains(&kind_str) {
            items.push(json!({"type": "image", "source": image_source(&part)}));
        } else if VIDEO_PARTS.contains(&kind_str) {
            items.push(video_item(&part));
        } else {
            let type_is_text = match kind {
                None | Some(Value::Null) => true,
                Some(v) => matches!(v.as_str(), Some("text") | Some("input_text")),
            };
            if type_is_text && part.get("text").is_some() {
                let text = match part.get("text") {
                    None | Some(Value::Null) => String::new(),
                    Some(Value::String(s)) => s.clone(),
                    Some(_) => return Err("content text must be a string".to_string()),
                };
                items.push(json!({"type": "text", "text": text}));
            }
        }
    }
    Ok(Value::Array(items))
}

/// Python's `images_of`: the image sources of the conversation in prompt order.
pub fn images_of(messages: &[Value]) -> Vec<String> {
    let mut out = Vec::new();
    for m in messages {
        if let Some(content) = m.get("content").filter(|c| c.is_array()) {
            for item in content.as_array().unwrap() {
                if item.get("type").and_then(Value::as_str) == Some("image") {
                    if let Some(source) = item.get("source").and_then(Value::as_str) {
                        out.push(source.to_string());
                    }
                }
            }
        }
    }
    out
}

/// Python's `media_of`: the image and video items of the conversation in prompt order, each with the role of its message.
pub fn media_of(messages: &[Value]) -> Vec<Value> {
    let mut out = Vec::new();
    for m in messages {
        if let Some(content) = m.get("content").filter(|c| c.is_array()) {
            let role = m.get("role").cloned().unwrap_or(Value::Null);
            for item in content.as_array().unwrap() {
                if matches!(item.get("type").and_then(Value::as_str), Some("image") | Some("video")) {
                    let mut d = item.as_object().cloned().unwrap_or_default();
                    d.insert("role".to_string(), role.clone());
                    out.push(Value::Object(d));
                }
            }
        }
    }
    out
}

