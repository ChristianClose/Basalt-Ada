#[allow(unused_imports)]
use super::*;

pub const ENCRYPTED_PREFIX: &str = "basalt.r1:";
/// Foreign compaction items leave one unavailable-context notice.
pub const COMPACTION_ITEMS: [&str; 2] = ["compaction", "context_compaction"];
/// `reasoning.summary` values that put the thinking on the summary channel.
pub const SUMMARY_LEVELS: [&str; 3] = ["auto", "concise", "detailed"];
/// Hosted tool types the model cannot run; left out except `tool_search`.
pub const HOSTED_TOOLS: [&str; 10] = [
    "web_search",
    "web_search_preview",
    "file_search",
    "computer_use_preview",
    "computer_use",
    "code_interpreter",
    "image_generation",
    "local_shell",
    "mcp",
    "tool_search",
];
/// Part types that carry an image (`serve/frontend.py` `IMAGE_PARTS`).
pub(super) const IMAGE_PARTS: [&str; 3] = ["image_url", "input_image", "image"];
/// Part types that carry a video (`serve/frontend.py` `VIDEO_PARTS`).
pub(super) const VIDEO_PARTS: [&str; 3] = ["video_url", "input_video", "video"];
/// A video part's own sampling options (`serve/frontend.py` `VIDEO_OPTIONS`).
pub(super) const VIDEO_OPTIONS: [&str; 2] = ["fps", "max_frames"];

/// A request error in the Responses format: `{"error": {"message", "type", "param", "code"}}`.
#[derive(Debug, Clone)]
pub struct ResponseError {
    pub message: String,
    pub param: Option<String>,
    pub code: Option<String>,
    pub status: u16,
    pub kind: String,
}

impl ResponseError {
    /// A 400 `invalid_request_error` naming `param` (and optionally a `code`).
    pub fn new(message: impl Into<String>, param: Option<&str>, code: Option<&str>) -> Self {
        Self {
            message: message.into(),
            param: param.map(str::to_string),
            code: code.map(str::to_string),
            status: 400,
            kind: "invalid_request_error".to_string(),
        }
    }

    /// The error as its JSON body.
    pub fn body(&self) -> Value {
        error_body(&self.message, &self.kind, self.param.as_deref(), self.code.as_deref())
    }
}

/// The `{"error": {...}}` body of a Responses error.
pub fn error_body(message: &str, kind: &str, param: Option<&str>, code: Option<&str>) -> Value {
    json!({"error": {"message": message, "type": kind, "param": param, "code": code}})
}

/// A fresh opaque id with `prefix`, as `new_id` in `api/responses.py` (a full UUID hex).
pub fn new_id(prefix: &str) -> String {
    format!("{prefix}_{}", uuid::Uuid::new_v4().simple())
}

// ------------------------------------------------------------------------------------------------ request -> chat

/// A message's (or a tool output's) content in the template's form: a string, or text and image
/// parts. Mirrors `_content` in `api/responses.py`, ending in `_parts_of`.
pub(super) fn content_of(raw: Option<&Value>, param: &str) -> Result<Value, ResponseError> {
    let content = match raw {
        None | Some(Value::Null) => return Ok(json!("")),
        Some(value) => value,
    };
    if let Some(text) = content.as_str() {
        return Ok(json!(text));
    }
    let parts_in = content.as_array().ok_or_else(|| {
        ResponseError::new("expected a string or an array of content parts", Some(param), None)
    })?;
    let mut parts: Vec<Value> = Vec::new();
    for (j, part) in parts_in.iter().enumerate() {
        if let Some(text) = part.as_str() {
            parts.push(json!({"type": "text", "text": text}));
            continue;
        }
        let obj = part.as_object().ok_or_else(|| {
            ResponseError::new("expected a content part object", Some(&format!("{param}[{j}]")), None)
        })?;
        let kind = obj.get("type").and_then(Value::as_str);
        if matches!(
            kind,
            Some("input_text") | Some("output_text") | Some("text") | Some("summary_text") | Some("reasoning_text")
        ) {
            let text = match obj.get("text") {
                None | Some(Value::Null) => String::new(),
                Some(Value::String(text)) => text.clone(),
                Some(_) => {
                    return Err(ResponseError::new(
                        "text must be a string",
                        Some(&format!("{param}[{j}].text")),
                        None,
                    ))
                }
            };
            parts.push(json!({"type": "text", "text": text}));
        } else if kind == Some("refusal") {
            let refusal = match obj.get("refusal") {
                None | Some(Value::Null) => String::new(),
                Some(Value::String(text)) => text.clone(),
                Some(_) => {
                    return Err(ResponseError::new(
                        "refusal must be a string",
                        Some(&format!("{param}[{j}].refusal")),
                        None,
                    ))
                }
            };
            parts.push(json!({"type": "text", "text": refusal}));
        } else if kind == Some("input_file") {
            let file_data = obj.get("file_data").unwrap_or(&Value::Null);
            let file_url = obj.get("file_url").unwrap_or(&Value::Null);
            if !is_truthy(file_data) && !is_truthy(file_url) {
                let field = if is_truthy(obj.get("file_id").unwrap_or(&Value::Null)) {
                    "file_id"
                } else {
                    "file_data"
                };
                return Err(ResponseError::new(
                    "only files given as file_data (a data: URL with the file's bytes) or file_url are read; \
                     this server keeps no files",
                    Some(&format!("{param}[{j}].{field}")),
                    Some("unsupported_parameter"),
                ));
            }
            parts.push(part.clone());
        } else if kind.is_some_and(|kind| IMAGE_PARTS.contains(&kind)) {
            let img = obj.get("image_url");
            let ok = match img {
                Some(Value::String(url)) => !url.is_empty(),
                Some(Value::Object(url)) => url
                    .get("url")
                    .and_then(Value::as_str)
                    .is_some_and(|url| !url.is_empty()),
                _ => false,
            };
            if !ok {
                println!("[server] error: an image part has no image_url");
                return Err(ResponseError::new(
                    "only images given as image_url (a data: or http(s) URL) are supported; this server keeps no \
                     files",
                    Some(&format!("{param}[{j}]")),
                    Some("unsupported_parameter"),
                ));
            }
            parts.push(json!({"type": "input_image", "image_url": img.cloned().unwrap_or(Value::Null)}));
        } else if kind.is_some_and(|kind| VIDEO_PARTS.contains(&kind)) {
            let video_url = obj
                .get("video_url")
                .and_then(Value::as_str)
                .filter(|url| !url.is_empty());
            let Some(video_url) = video_url else {
                return Err(ResponseError::new(
                    "only videos given as video_url (a data: or http(s) URL) are supported; this server keeps no \
                     files",
                    Some(&format!("{param}[{j}]")),
                    Some("unsupported_parameter"),
                ));
            };
            let mut item = json!({});
            for key in ["fps", "max_frames"] {
                if let Some(value) = obj.get(key) {
                    item[key] = value.clone();
                }
            }
            item["type"] = json!("input_video");
            item["video_url"] = json!(video_url);
            parts.push(item);
        } else {
            return Err(ResponseError::new(
                format!(
                    "content parts of type {} are not supported (text, images, videos and files are)",
                    py_repr(obj.get("type").unwrap_or(&Value::Null))
                ),
                Some(&format!("{param}[{j}].type")),
                Some("unsupported_parameter"),
            ));
        }
    }
    parts_of(&parts)
}

/// The one form of message and tool result content: a string without images or videos, else its list
/// of text, image and video items. Mirrors `_parts_of` in `serve/frontend.py`: documents become their
/// text and page images first.
pub(super) fn parts_of(parts: &[Value]) -> Result<Value, ResponseError> {
    let mut content = Value::Array(parts.to_vec());
    if has_document(&content) {
        content = Value::Array(expand_documents(parts).map_err(|e| ResponseError::new(e, None, None))?);
    }
    if !has_image(&content) {
        return text_of(&content);
    }
    let mut items: Vec<Value> = Vec::new();
    for part in content.as_array().expect("content is an array") {
        let Some(obj) = part.as_object() else { continue };
        let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
        if IMAGE_PARTS.contains(&kind) {
            items.push(json!({"type": "image", "source": image_source(part)}));
        } else if VIDEO_PARTS.contains(&kind) {
            items.push(video_item(part));
        } else {
            let type_ok = match obj.get("type") {
                None | Some(Value::Null) => true,
                Some(value) => value.as_str() == Some("text") || value.as_str() == Some("input_text"),
            };
            if type_ok && obj.contains_key("text") {
                let text = match obj.get("text").unwrap_or(&Value::Null) {
                    Value::Null => String::new(),
                    Value::String(text) => text.clone(),
                    _ => return Err(ResponseError::new("content text must be a string", None, None)),
                };
                items.push(json!({"type": "text", "text": text}));
            }
        }
    }
    Ok(Value::Array(items))
}

/// The text of content, joined. Mirrors `_text_of` in `serve/frontend.py`. Python returns a
/// `TextParts` marker (a `str` subclass keeping `.parts`) for more than one part; the marker
/// collapses to the joined string here — the per-part spans belong to the encoder path, which
/// receives lists directly (p5).
pub(super) fn text_of(content: &Value) -> Result<Value, ResponseError> {
    let parts: Vec<Value> = match content {
        Value::Null => return Ok(json!("")),
        Value::String(text) => return Ok(json!(text)),
        Value::Object(obj) => vec![Value::Object(obj.clone())],
        Value::Array(parts) => parts.clone(),
        _ => return Err(ResponseError::new("content must be a string, list, or object", None, None)),
    };
    let mut out: Vec<String> = Vec::new();
    for part in &parts {
        if let Some(obj) = part.as_object() {
            let type_ok = match obj.get("type") {
                None | Some(Value::Null) => true,
                Some(value) => value.as_str() == Some("text") || value.as_str() == Some("input_text"),
            };
            if type_ok {
                let text = match obj.get("text") {
                    None | Some(Value::Null) => String::new(),
                    Some(Value::String(text)) => text.clone(),
                    Some(_) => {
                        return Err(ResponseError::new("content text must be a string", None, None))
                    }
                };
                out.push(text);
            }
        }
    }
    Ok(json!(out.concat()))
}

/// Whether `content` holds an image or video part. Mirrors `_has_image` in `serve/frontend.py`.
pub(super) fn has_image(content: &Value) -> bool {
    content.as_array().is_some_and(|parts| {
        parts.iter().any(|part| {
            part.as_object().is_some_and(|obj| {
                obj.get("type")
                    .and_then(Value::as_str)
                    .is_some_and(|kind| IMAGE_PARTS.contains(&kind) || VIDEO_PARTS.contains(&kind))
            })
        })
    })
}

/// An image part's source as a data: URL, http(s) URL or local path. Mirrors `_image_source` in
/// `serve/frontend.py`.
pub(super) fn image_source(part: &Value) -> String {
    let Some(obj) = part.as_object() else {
        return String::new();
    };
    if obj.get("type").and_then(Value::as_str) == Some("image") {
        let src = obj.get("source").filter(|source| source.is_object());
        if let Some(src) = src {
            if src.get("type").and_then(Value::as_str) == Some("base64") {
                let media = src.get("media_type").and_then(Value::as_str).unwrap_or("image/png");
                let data = src.get("data").and_then(Value::as_str).unwrap_or("");
                return format!("data:{media};base64,{data}");
            }
            let url = src
                .get("url")
                .and_then(Value::as_str)
                .filter(|url| !url.is_empty());
            let path = src
                .get("path")
                .and_then(Value::as_str)
                .filter(|path| !path.is_empty());
            return url.or(path).unwrap_or("").to_string();
        }
        return String::new();
    }
    let url = obj.get("image_url");
    let url = match url {
        Some(Value::Object(url)) => url.get("url").and_then(Value::as_str).unwrap_or(""),
        Some(Value::String(url)) => url.as_str(),
        _ => "",
    };
    if url.is_empty() {
        String::new()
    } else {
        url.to_string()
    }
}

/// A video part's source as a data: URL, http(s) URL or local path. Mirrors `_video_source` in
/// `serve/frontend.py`.
pub(super) fn video_source(part: &Value) -> String {
    let Some(obj) = part.as_object() else {
        return String::new();
    };
    if obj.get("type").and_then(Value::as_str) == Some("video")
        && !obj.get("source").map_or(true, Value::is_null)
    {
        let src = obj.get("source").unwrap_or(&Value::Null);
        if let Some(text) = src.as_str() {
            return text.to_string();
        }
        if let Some(src) = src.as_object() {
            if src.get("type").and_then(Value::as_str) == Some("base64") {
                let media = src.get("media_type").and_then(Value::as_str).unwrap_or("video/mp4");
                let data = src.get("data").and_then(Value::as_str).unwrap_or("");
                return format!("data:{media};base64,{data}");
            }
            let url = src.get("url").and_then(Value::as_str).filter(|url| !url.is_empty());
            let path = src
                .get("path")
                .and_then(Value::as_str)
                .filter(|path| !path.is_empty());
            return url.or(path).unwrap_or("").to_string();
        }
        return String::new();
    }
    let mut url = obj.get("video_url");
    if url.map_or(true, Value::is_null) {
        if let Some(Value::Object(iv)) = obj.get("input_video") {
            if let Some(data) = iv.get("data").and_then(Value::as_str).filter(|data| !data.is_empty()) {
                let format = iv
                    .get("format")
                    .and_then(Value::as_str)
                    .filter(|format| !format.is_empty())
                    .unwrap_or("mp4");
                return format!("data:video/{format};base64,{data}");
            }
            url = iv.get("url");
        }
    }
    let url = match url {
        Some(Value::Object(url)) => url.get("url").and_then(Value::as_str).unwrap_or(""),
        Some(value) => value.as_str().unwrap_or(""),
        None => "",
    };
    if url.is_empty() {
        String::new()
    } else {
        url.to_string()
    }
}

/// The template's video item: its source and the sampling the part asks for. Mirrors `_video_item`
/// in `serve/frontend.py`.
pub(super) fn video_item(part: &Value) -> Value {
    let mut item = json!({"type": "video", "source": video_source(part)});
    let Some(obj) = part.as_object() else {
        return item;
    };
    let mut holders: Vec<&Value> = vec![part];
    for key in ["video_url", "input_video"] {
        if let Some(value) = obj.get(key) {
            if value.is_object() {
                holders.push(value);
            }
        }
    }
    for key in VIDEO_OPTIONS {
        for holder in &holders {
            if let Some(value) = holder
                .as_object()
                .and_then(|holder| holder.get(key))
                .filter(|value| !value.is_null())
            {
                item[key] = value.clone();
                break;
            }
        }
    }
    item
}
