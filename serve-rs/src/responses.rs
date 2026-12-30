//! The Responses API (POST /v1/responses), stateless, on the chat path.
//!
//! A request becomes the chat path's template messages and tools; the service's events come back as
//! Responses items and typed SSE events. This module is the pure request/response logic; the route
//! and the streaming plumbing that drive it live in the handler (p4).
//!
//! Mirrors `serve/api/responses.py` plus the template-format content helpers it uses from
//! `serve/frontend.py` (`_parts_of`, `_text_of`, `_has_image`, `_image_source`, `_video_source`,
//! `_video_item`) and `serve/api/documents.py` (`has_document`, `expand_documents`): a document part is
//! expanded into its text and page-image items before the content is shaped.

use std::collections::{HashMap, HashSet};
use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use serde_json::{json, Map, Value};

use base64::Engine as _;

use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event as SseEvent, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::anthropic::{DoneFacts, ServiceItem};
use crate::documents::{expand_documents, has_document};
use crate::engine_control::WakeEvent;
use crate::engine_solo::SoloFailure;
use crate::errors::{RequestError, ServerFailure};
use crate::grammar;
use crate::handler_raw::{
    client_request_id_from, pin_session_from, resolve_model, sampling_from_raw, session_id_from,
    TurnGuard, blocking, run_unless_dropped, unknown_model_response, wait_for_turn_async,
};
use crate::live::LiveRequest;
use crate::logprobs::{self, MAX_TOP, REQUEST_KEY as LOGPROBS_KEY};
use crate::openai::error_response;
use crate::qwen4::{
    self, effort_kwargs, is_truthy, py_json_dump, py_repr, EffortChoice, LATE_SYSTEM,
};
use crate::router::{JoinOpts, Router, RouterUnit};
use crate::service_core;
use crate::service_run::{
    debug_req, ChatPrepareArgs, ChatPrompt, ChatRunArgs, PrepareFailure, ServiceFlow,
};
use crate::structured;
use crate::text::stop_strings;
use crate::tool_calls::{forced_call, Event, EventKind};
use crate::AppState;

/// Our own reasoning replay strings; other providers' are ignored.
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
const IMAGE_PARTS: [&str; 3] = ["image_url", "input_image", "image"];
/// Part types that carry a video (`serve/frontend.py` `VIDEO_PARTS`).
const VIDEO_PARTS: [&str; 3] = ["video_url", "input_video", "video"];
/// A video part's own sampling options (`serve/frontend.py` `VIDEO_OPTIONS`).
const VIDEO_OPTIONS: [&str; 2] = ["fps", "max_frames"];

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
fn content_of(raw: Option<&Value>, param: &str) -> Result<Value, ResponseError> {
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
fn parts_of(parts: &[Value]) -> Result<Value, ResponseError> {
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
fn text_of(content: &Value) -> Result<Value, ResponseError> {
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
fn has_image(content: &Value) -> bool {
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
fn image_source(part: &Value) -> String {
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
fn video_source(part: &Value) -> String {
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
fn video_item(part: &Value) -> Value {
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

/// Keep explicit text in a replayed agent message without interpreting encrypted bytes. Mirrors
/// `_agent_history` in `api/responses.py`.
fn agent_history(item: &Value, param: &str) -> Result<String, ResponseError> {
    let content = item.get("content");
    let Some(parts) = content.and_then(Value::as_array) else {
        return Err(ResponseError::new(
            "agent message content must be an array",
            Some(&format!("{param}.content")),
            None,
        ));
    };
    let mut texts: Vec<String> = Vec::new();
    let mut readable = false;
    for (j, part) in parts.iter().enumerate() {
        let path = format!("{param}.content[{j}]");
        let Some(obj) = part.as_object() else {
            return Err(ResponseError::new("expected a content part object", Some(&path), None));
        };
        let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
        if kind == "encrypted_content" {
            texts.push("[Encrypted part unavailable]".to_string());
        } else if kind == "input_text" {
            let text = obj
                .get("text")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    ResponseError::new("text must be a string", Some(&format!("{path}.text")), None)
                })?;
            if !text.trim().is_empty() {
                readable = true;
                texts.push(text.to_string());
            }
        } else {
            return Err(ResponseError::new(
                format!(
                    "agent message content parts of type {} are not supported",
                    py_repr(obj.get("type").unwrap_or(&Value::Null))
                ),
                Some(&format!("{path}.type")),
                Some("unsupported_parameter"),
            ));
        }
    }
    if readable {
        Ok(format!("[Inter-agent message]\n{}", texts.join("\n")))
    } else {
        Ok(String::new())
    }
}

/// The thinking of a reasoning item: reasoning_text content, else our own encrypted_content, else a
/// summary part. Mirrors `_reasoning_text` in `api/responses.py`.
fn reasoning_text(item: &Value, param: &str) -> Result<String, ResponseError> {
    let content = item.get("content");
    if let Some(content) = content {
        if !content.is_null() && !content.is_array() {
            return Err(ResponseError::new(
                "reasoning content must be an array",
                Some(&format!("{param}.content")),
                None,
            ));
        }
    }
    let mut texts: Vec<String> = Vec::new();
    if let Some(parts) = content.and_then(Value::as_array) {
        for (j, part) in parts.iter().enumerate() {
            if let Some(obj) = part.as_object() {
                let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
                if kind == "reasoning_text" || kind == "text" {
                    let text = match obj.get("text") {
                        None | Some(Value::Null) => String::new(),
                        Some(Value::String(text)) => text.clone(),
                        Some(_) => {
                            return Err(ResponseError::new(
                                "reasoning text must be a string",
                                Some(&format!("{param}.content[{j}].text")),
                                None,
                            ))
                        }
                    };
                    texts.push(text);
                }
            }
        }
    }
    if !texts.is_empty() {
        return Ok(texts.concat());
    }
    if let Some(Value::String(enc)) = item.get("encrypted_content") {
        if let Some(payload) = enc.strip_prefix(ENCRYPTED_PREFIX) {
            let damaged = ResponseError::new(
                "this reasoning item's encrypted_content is damaged",
                Some(&format!("{param}.encrypted_content")),
                Some("invalid_encrypted_content"),
            );
            let decoded = base64::engine::general_purpose::STANDARD
                .decode(payload.as_bytes())
                .map_err(|_| damaged.clone())?;
            let text = std::str::from_utf8(&decoded).map_err(|_| damaged.clone())?;
            let parsed: Value = serde_json::from_str(text).map_err(|_| damaged.clone())?;
            let text = parsed
                .get("text")
                .and_then(Value::as_str)
                .ok_or_else(|| damaged.clone())?;
            return Ok(text.to_string());
        }
    }
    if let Some(parts) = item.get("summary").and_then(Value::as_array) {
        let sums: Vec<String> = parts
            .iter()
            .filter_map(|part| {
                let obj = part.as_object()?;
                if obj.get("type").and_then(Value::as_str) == Some("summary_text") {
                    obj.get("text").and_then(Value::as_str).map(str::to_string)
                } else {
                    None
                }
            })
            .collect();
        if !sums.is_empty() {
            return Ok(sums.concat());
        }
    }
    Ok(String::new())
}

/// A function_call's arguments as the mapping the template renders; non-object arguments are kept as
/// text. Mirrors `_arguments` in `api/responses.py`.
fn arguments_of(raw: Option<&Value>, param: &str) -> Result<Value, ResponseError> {
    let raw = match raw {
        None | Some(Value::Null) => return Ok(json!({})),
        Some(value) => value,
    };
    if let Some(obj) = raw.as_object() {
        return Ok(Value::Object(obj.clone()));
    }
    if let Some(text) = raw.as_str() {
        if text.trim().is_empty() {
            return Ok(json!({}));
        }
        return match serde_json::from_str::<Value>(text) {
            Err(_) => {
                let mut map = Map::new();
                map.insert("arguments".to_string(), json!(text));
                Ok(Value::Object(map))
            }
            Ok(Value::Object(obj)) => Ok(Value::Object(obj)),
            Ok(value) => {
                let mut map = Map::new();
                map.insert("arguments".to_string(), value);
                Ok(Value::Object(map))
            }
        };
    }
    Err(ResponseError::new(
        "function_call arguments must be a JSON string",
        Some(param),
        None,
    ))
}

/// A tool_search call's arguments as the JSON object the client's router deserializes. Mirrors
/// `_search_arguments` in `api/responses.py`.
fn search_arguments(raw: Option<&Value>) -> Value {
    let raw = raw.unwrap_or(&Value::Null);
    if let Some(obj) = raw.as_object() {
        return Value::Object(obj.clone());
    }
    if let Some(text) = raw.as_str() {
        return match serde_json::from_str::<Value>(text) {
            Ok(Value::Object(obj)) => Value::Object(obj),
            _ => json!({"query": text}),
        };
    }
    if raw.is_null() {
        return json!({});
    }
    let text = match raw {
        Value::Bool(flag) => (if *flag { "True" } else { "False" }).to_string(),
        Value::Number(number) => number.to_string(),
        _ => py_json_dump(raw),
    };
    json!({"query": text})
}

/// A tool result's output as the template's form. Mirrors `_tool_output` in `api/responses.py`.
fn tool_output(item: &Value, param: &str) -> Result<Value, ResponseError> {
    let out = item.get("output");
    if let Some(Value::Object(obj)) = out {
        let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
        if IMAGE_PARTS.contains(&kind) || kind == "input_file" {
            return content_of(Some(&json!([obj.clone()])), &format!("{param}.output"));
        }
        return Ok(json!(py_json_dump(&Value::Object(obj.clone()))));
    }
    match out {
        Some(Value::String(text)) => Ok(json!(text)),
        _ => content_of(out, &format!("{param}.output")),
    }
}

/// What a flat tool name resolves to: `(namespace, name, kind)` — the declaration the name came from.
pub type ToolDecl = (Option<String>, String, String);

fn tool_search_decl() -> ToolDecl {
    (None, "tool_search".to_string(), "tool_search".to_string())
}

/// `instructions` + `input` -> the chat template's messages. `late_system`: as in
/// `frontend.openai_to_messages`. Mirrors `input_messages` in `api/responses.py`.
pub fn input_messages(req: &Value, late_system: bool) -> Result<Vec<Value>, ResponseError> {
    let mut messages: Vec<Value> = Vec::new();
    let instructions = req.get("instructions");
    let include_instructions = match instructions {
        None | Some(Value::Null) => false,
        Some(value) => value.as_str() != Some(""),
    };
    if include_instructions {
        let instructions = instructions.unwrap_or(&Value::Null);
        let content = if let Some(text) = instructions.as_str() {
            json!(text)
        } else {
            content_of(Some(instructions), "instructions")?
        };
        messages.push(json!({"role": "system", "content": content}));
    }
    let items = match req.get("input") {
        None | Some(Value::Null) => {
            return Err(ResponseError::new(
                "input is required: a string or an array of input items",
                Some("input"),
                Some("missing_required_parameter"),
            ))
        }
        Some(value) => value,
    };
    let items: Vec<Value> = match items {
        Value::String(text) => vec![json!({"type": "message", "role": "user", "content": text})],
        Value::Array(list) => list.clone(),
        _ => {
            return Err(ResponseError::new(
                "input must be a string or an array of input items",
                Some("input"),
                None,
            ))
        }
    };

    let mut thinking: Vec<String> = Vec::new();
    let mut open_turn: Option<usize> = None;
    let mut skipped_compaction = false;
    let mut skipped_agent_history = false;

    for (i, item) in items.iter().enumerate() {
        let param = format!("input[{i}]");
        let Some(obj) = item.as_object() else {
            return Err(ResponseError::new("expected an input item object", Some(&param), None));
        };
        let raw_type = obj.get("type").filter(|value| is_truthy(value));
        let kind: Option<&str> = match raw_type {
            Some(value) => value.as_str(),
            None => {
                if obj.contains_key("role") {
                    Some("message")
                } else {
                    None
                }
            }
        };
        match kind {
            Some("message") => {
                let role = obj.get("role").and_then(Value::as_str);
                let role = match role {
                    Some(role @ ("user" | "assistant" | "system" | "developer")) => role,
                    _ => {
                        return Err(ResponseError::new(
                            format!("unknown message role {}", py_repr(obj.get("role").unwrap_or(&Value::Null))),
                            Some(&format!("{param}.role")),
                            None,
                        ))
                    }
                };
                let content = content_of(obj.get("content"), &format!("{param}.content"))?;
                if role == "assistant" {
                    open_turn = Some(push_turn(&mut messages, &mut thinking, content));
                } else {
                    open_turn = None;
                    thinking.clear();
                    let role = if role == "developer" { "system" } else { role };
                    messages.push(json!({"role": role, "content": content}));
                }
            }
            Some("reasoning") => {
                let text = reasoning_text(item, &param)?;
                if !text.is_empty() {
                    if let Some(index) = open_turn {
                        let message = &messages[index];
                        let has_calls = message
                            .get("tool_calls")
                            .map_or(false, |calls| is_truthy(calls));
                        let has_content = message.get("content").map_or(false, is_truthy);
                        if has_calls || has_content {
                            open_turn = None;
                        }
                    }
                    thinking.push(text);
                }
            }
            Some("function_call") | Some("custom_tool_call") => {
                let name = obj
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|name| !name.is_empty());
                let Some(name) = name else {
                    return Err(ResponseError::new(
                        "a function_call needs a name",
                        Some(&format!("{param}.name")),
                        None,
                    ));
                };
                let namespace = obj.get("namespace");
                if let Some(namespace) = namespace {
                    if !namespace.is_null() && !namespace.is_string() {
                        return Err(ResponseError::new(
                            "namespace must be a string",
                            Some(&format!("{param}.namespace")),
                            None,
                        ));
                    }
                }
                let mut name = name.to_string();
                if let Some(namespace) = namespace.and_then(Value::as_str).filter(|ns| !ns.is_empty()) {
                    name = format!("{namespace}.{name}");
                }
                let call_id = obj.get("call_id");
                if let Some(call_id) = call_id {
                    if !call_id.is_null() && !call_id.is_string() {
                        return Err(ResponseError::new(
                            "call_id must be a string",
                            Some(&format!("{param}.call_id")),
                            None,
                        ));
                    }
                }
                let args = if kind == Some("function_call") {
                    arguments_of(obj.get("arguments"), &format!("{param}.arguments"))?
                } else {
                    let input = obj.get("input").and_then(Value::as_str).unwrap_or("");
                    json!({"input": input})
                };
                let target = match open_turn {
                    Some(index) if thinking.is_empty() => index,
                    _ => push_turn(&mut messages, &mut thinking, json!("")),
                };
                let call = json!({
                    "function": {"name": name, "arguments": args},
                    "_call_id": call_id.cloned().unwrap_or(Value::Null),
                });
                push_tool_call(&mut messages, target, call);
            }
            Some("function_call_output") | Some("custom_tool_call_output") => {
                let call_id = obj.get("call_id");
                if let Some(call_id) = call_id {
                    if !call_id.is_null() && !call_id.is_string() {
                        return Err(ResponseError::new(
                            "call_id must be a string",
                            Some(&format!("{param}.call_id")),
                            None,
                        ));
                    }
                }
                let content = tool_output(item, &param)?;
                messages.push(json!({
                    "role": "tool",
                    "content": content,
                    "_call_id": call_id.cloned().unwrap_or(Value::Null),
                }));
                open_turn = None;
                thinking.clear();
            }
            Some("tool_search_call") => {
                let call_id = obj.get("call_id");
                if let Some(call_id) = call_id {
                    if !call_id.is_null() && !call_id.is_string() {
                        return Err(ResponseError::new(
                            "call_id must be a string",
                            Some(&format!("{param}.call_id")),
                            None,
                        ));
                    }
                }
                let args = match obj.get("arguments") {
                    Some(arguments) if arguments.is_object() => arguments.clone(),
                    arguments => search_arguments(arguments),
                };
                let target = match open_turn {
                    Some(index) if thinking.is_empty() => index,
                    _ => push_turn(&mut messages, &mut thinking, json!("")),
                };
                let call = json!({
                    "function": {"name": "tool_search", "arguments": args},
                    "_call_id": call_id.cloned().unwrap_or(Value::Null),
                });
                push_tool_call(&mut messages, target, call);
            }
            Some("tool_search_output") => {
                let call_id = obj.get("call_id");
                if let Some(call_id) = call_id {
                    if !call_id.is_null() && !call_id.is_string() {
                        return Err(ResponseError::new(
                            "call_id must be a string",
                            Some(&format!("{param}.call_id")),
                            None,
                        ));
                    }
                }
                let content = match obj.get("tools") {
                    Some(Value::Array(list)) if !list.is_empty() => py_json_dump(&Value::Array(list.clone())),
                    Some(Value::String(text)) => text.clone(),
                    _ => "No matching deferred tools were found.".to_string(),
                };
                messages.push(json!({
                    "role": "tool",
                    "content": content,
                    "_call_id": call_id.cloned().unwrap_or(Value::Null),
                }));
                open_turn = None;
                thinking.clear();
            }
            Some("item_reference") => {
                return Err(ResponseError::new(
                    "item references need stored responses, and this server keeps none: send the items themselves",
                    Some(&param),
                    Some("unsupported_parameter"),
                ));
            }
            Some("additional_tools") => continue,
            Some("agent_message") => {
                let content = agent_history(item, &param)?;
                open_turn = None;
                thinking.clear();
                if !content.is_empty() {
                    messages.push(json!({"role": "assistant", "content": content}));
                } else {
                    skipped_agent_history = true;
                }
            }
            Some(kind) if COMPACTION_ITEMS.contains(&kind) => {
                skipped_compaction = true;
                open_turn = None;
                thinking.clear();
            }
            _ => {
                return Err(ResponseError::new(
                    format!(
                        "input items of type {} are not supported",
                        py_repr(obj.get("type").unwrap_or(&Value::Null))
                    ),
                    Some(&format!("{param}.type")),
                    Some("unsupported_parameter"),
                ));
            }
        }
    }

    if (skipped_compaction || skipped_agent_history)
        && !messages.iter().any(|message| {
            let role_is_system = message.get("role").and_then(Value::as_str) == Some("system");
            let has_content = message.get("content").map_or(false, is_truthy);
            let has_calls = message.get("tool_calls").map_or(false, is_truthy);
            !role_is_system && (has_content || has_calls)
        })
    {
        let omitted = if skipped_compaction {
            "compaction history"
        } else {
            "inter-agent history"
        };
        return Err(ResponseError::new(
            format!(
                "no conversation remains after skipping unreadable {omitted}; resend readable history or send a new \
                 message"
            ),
            Some("input"),
            Some("unsupported_parameter"),
        ));
    }

    order_tool_results(&mut messages);

    let mut lead = 0;
    while lead < messages.len()
        && messages[lead].get("role").and_then(Value::as_str) == Some("system")
        && messages[lead].get("content").is_some_and(Value::is_string)
    {
        lead += 1;
    }
    if skipped_compaction {
        messages.insert(
            lead,
            json!({"role": "system", "content": "[Compacted context unavailable]"}),
        );
        lead += 1;
    }
    if lead > 1 {
        let joined = messages[..lead]
            .iter()
            .map(|message| message.get("content").and_then(Value::as_str).unwrap_or(""))
            .collect::<Vec<_>>()
            .join("\n\n");
        messages.splice(0..lead, [json!({"role": "system", "content": joined})]);
    }
    Ok(place_late_system_values(messages, late_system))
}

/// Opens an assistant message (carrying the held thinking) and returns its index. Mirrors the nested
/// `turn` in `input_messages`.
fn push_turn(messages: &mut Vec<Value>, thinking: &mut Vec<String>, content: Value) -> usize {
    let index = messages.len();
    let mut turn = json!({"role": "assistant", "content": content});
    if !thinking.is_empty() {
        turn["reasoning_content"] = json!(thinking.concat());
        thinking.clear();
    }
    messages.push(turn);
    index
}

/// Appends a tool call to the message at `index`, opening its `tool_calls` list. Mirrors
/// `target.setdefault("tool_calls", []).append(...)` in `input_messages`.
fn push_tool_call(messages: &mut [Value], index: usize, call: Value) {
    let message = &mut messages[index];
    let opened = message
        .get_mut("tool_calls")
        .map_or(false, |calls| calls.is_array());
    if opened {
        message["tool_calls"].as_array_mut().unwrap().push(call);
    } else {
        message["tool_calls"] = json!([call]);
    }
}

/// System messages after the first keep their role where the template takes a system turn anywhere
/// (`keep`); else they become user messages in place. Mirrors `place_late_system` in
/// `serve/frontend.py`.
fn place_late_system_values(messages: Vec<Value>, keep: bool) -> Vec<Value> {
    messages
        .into_iter()
        .enumerate()
        .map(|(index, mut message)| {
            let late_system = message.get("role").and_then(Value::as_str) == Some("system") && index > 0;
            let keeps = keep && message.get("content").is_some_and(Value::is_string);
            if late_system && !keeps {
                message["role"] = json!("user");
            }
            message
        })
        .collect()
}

/// Reorder each run of tool messages to match the preceding assistant turn's calls, then drop the
/// private ids. Mirrors `_order_tool_results` in `api/responses.py`.
fn order_tool_results(messages: &mut [Value]) {
    let mut index = 0;
    while index < messages.len() {
        if messages[index].get("role").and_then(Value::as_str) != Some("tool") {
            index += 1;
            continue;
        }
        let start = index;
        let mut end = index;
        while end < messages.len() && messages[end].get("role").and_then(Value::as_str) == Some("tool") {
            end += 1;
        }
        let order: Vec<Option<String>> = if index > 0 {
            messages[index - 1]
                .get("tool_calls")
                .and_then(Value::as_array)
                .map(|calls| {
                    calls
                        .iter()
                        .map(|call| {
                            call.get("_call_id")
                                .and_then(Value::as_str)
                                .map(str::to_string)
                        })
                        .collect()
                })
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let mut rank: HashMap<String, usize> = HashMap::new();
        for (position, call_id) in order.iter().enumerate() {
            if let Some(call_id) = call_id {
                if !call_id.is_empty() {
                    rank.insert(call_id.clone(), position);
                }
            }
        }
        let fallback = order.len();
        let rank_ref = &rank;
        messages[start..end].sort_by_key(|message| {
            message
                .get("_call_id")
                .and_then(Value::as_str)
                .and_then(|call_id| rank_ref.get(call_id).copied())
                .unwrap_or(fallback)
        });
        index = end;
    }
    for message in messages.iter_mut() {
        if let Some(obj) = message.as_object_mut() {
            obj.shift_remove("_call_id");
        }
        if let Some(calls) = message.get_mut("tool_calls").and_then(Value::as_array_mut) {
            for call in calls.iter_mut() {
                if let Some(obj) = call.as_object_mut() {
                    obj.shift_remove("_call_id");
                }
            }
        }
    }
}

/// The tools a Responses request declares, as the chat path takes them.
#[derive(Debug, Clone)]
pub struct ToolOutcome {
    /// The template tools (None: none declared or `tool_choice` "none").
    pub tools: Option<Vec<Value>>,
    /// `{template name: (namespace, name, kind)}` — what a flat name resolves to.
    pub names: HashMap<String, ToolDecl>,
    /// The hosted tool types left out.
    pub skipped: Vec<String>,
}

/// Flatten a tool declaration into the template's tool form and record what its flat name resolves
/// to. Mirrors the nested `add` in `request_tools`.
#[allow(clippy::too_many_arguments)]
fn add_tool(
    tools: &mut Vec<Value>,
    names: &mut HashMap<String, ToolDecl>,
    tool: &Value,
    param: &str,
    namespace: Option<&str>,
    ns_description: &str,
) -> Result<(), ResponseError> {
    let Some(obj) = tool.as_object() else {
        return Err(ResponseError::new("expected a tool object", Some(param), None));
    };
    let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
    let name = obj.get("name").and_then(Value::as_str).filter(|name| !name.is_empty());
    let Some(name) = name else {
        return Err(ResponseError::new("a tool needs a name", Some(&format!("{param}.name")), None));
    };
    let flat = match namespace {
        Some(namespace) if !namespace.is_empty() => format!("{namespace}.{name}"),
        _ => name.to_string(),
    };
    if names.get(&flat) == Some(&tool_search_decl()) {
        return Err(ResponseError::new(
            "tool_search conflicts with a declared tool",
            Some(&format!("{param}.name")),
            None,
        ));
    }
    let description_raw = obj.get("description");
    if let Some(description) = description_raw {
        if !description.is_null() && !description.is_string() {
            return Err(ResponseError::new(
                "tool description must be a string",
                Some(&format!("{param}.description")),
                None,
            ));
        }
    }
    let mut description = description_raw
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    if !ns_description.is_empty() {
        description = format!(
            "{ns_description}{}",
            if description.is_empty() {
                String::new()
            } else {
                format!("\n\n{description}")
            }
        );
    }
    let params_out;
    if kind == "function" {
        let params = obj.get("parameters");
        if let Some(params) = params {
            if !params.is_null() && !params.is_object() {
                return Err(ResponseError::new(
                    format!("tool \"{name}\": \"parameters\" must be an object (its JSON schema)"),
                    Some(&format!("{param}.parameters")),
                    None,
                ));
            }
        }
        if let Some(params) = params.and_then(Value::as_object) {
            if let Some(properties) = params.get("properties").filter(|value| !value.is_null()) {
                if !properties.is_object() {
                    return Err(ResponseError::new(
                        format!("tool \"{name}\": \"parameters.properties\" must be an object"),
                        Some(&format!("{param}.parameters.properties")),
                        None,
                    ));
                }
            }
        }
        params_out = match params {
            Some(params) if params.is_object() && !params.as_object().unwrap().is_empty() => params.clone(),
            _ => json!({"type": "object", "properties": {}}),
        };
    } else {
        let fmt = obj.get("format").and_then(Value::as_object);
        if let Some(fmt) = fmt {
            let is_grammar = fmt.get("type").and_then(Value::as_str) == Some("grammar");
            let definition = fmt.get("definition").filter(|value| is_truthy(value));
            if is_grammar {
                if let Some(definition) = definition {
                    let definition = definition.as_str().ok_or_else(|| {
                        ResponseError::new(
                            "custom tool grammar definition and syntax must be strings",
                            Some(&format!("{param}.format")),
                            None,
                        )
                    })?;
                    let syntax_display = match fmt.get("syntax") {
                        None => String::new(),
                        Some(value) if value.is_null() => String::new(),
                        Some(value) => value
                            .as_str()
                            .ok_or_else(|| {
                                ResponseError::new(
                                    "custom tool grammar definition and syntax must be strings",
                                    Some(&format!("{param}.format")),
                                    None,
                                )
                            })?
                            .to_string(),
                    };
                    description.push_str(&format!(
                        "\n\nThe input must follow this {syntax_display} grammar:\n{definition}"
                    ));
                }
            }
        }
        params_out = json!({
            "type": "object",
            "properties": {"input": {"type": "string", "description": "the raw input"}},
            "required": ["input"],
        });
    }
    tools.push(json!({"name": flat, "description": description, "parameters": params_out}));
    names.insert(
        flat,
        (
            namespace.map(str::to_string),
            name.to_string(),
            kind.to_string(),
        ),
    );
    Ok(())
}

/// Re-advertise a tool an earlier `tool_search_output` found. Mirrors the nested `redeclare` in
/// `request_tools`.
fn redeclare(
    entry: &Value,
    namespace: Option<&str>,
    ns_description: &str,
    tools: &mut Vec<Value>,
    names: &mut HashMap<String, ToolDecl>,
) -> Result<(), ResponseError> {
    let Some(obj) = entry.as_object() else {
        return Ok(());
    };
    if obj.get("type").and_then(Value::as_str) == Some("namespace") {
        let name = obj.get("name").and_then(Value::as_str).filter(|name| !name.is_empty());
        let members = obj.get("tools").and_then(Value::as_array);
        let description = obj.get("description").and_then(Value::as_str).unwrap_or("");
        if namespace.is_none() {
            if let (Some(name), Some(members)) = (name, members) {
                for member in members {
                    redeclare(member, Some(name), description, tools, names)?;
                }
            }
        }
        return Ok(());
    }
    let type_ok = match obj.get("type") {
        None | Some(Value::Null) => true,
        Some(value) => value.as_str() == Some("function"),
    };
    if !type_ok {
        return Ok(());
    }
    let name = obj.get("name").and_then(Value::as_str).filter(|name| !name.is_empty());
    let Some(name) = name else {
        return Ok(());
    };
    let flat = match namespace {
        Some(namespace) if !namespace.is_empty() => format!("{namespace}.{name}"),
        _ => name.to_string(),
    };
    if names.contains_key(&flat) {
        return Ok(());
    }
    let params = obj.get("parameters").filter(|params| params.is_object()).cloned();
    let description = obj.get("description").and_then(Value::as_str).unwrap_or("");
    let synth = json!({
        "type": "function",
        "name": name,
        "description": description,
        "parameters": params.unwrap_or(Value::Null),
    });
    add_tool(tools, names, &synth, "input.tool_search_output.tools", namespace, ns_description)
}

/// The tools a Responses request declares. Mirrors `request_tools` in `api/responses.py`.
pub fn request_tools(req: &Value) -> Result<ToolOutcome, ResponseError> {
    let mut tools: Vec<Value> = Vec::new();
    let mut names: HashMap<String, ToolDecl> = HashMap::new();
    let mut skipped: Vec<String> = Vec::new();
    let given: Vec<Value> = match req.get("tools") {
        None | Some(Value::Null) => Vec::new(),
        Some(value) if !is_truthy(value) => Vec::new(),
        Some(value) => value
            .as_array()
            .ok_or_else(|| ResponseError::new("tools must be an array", Some("tools"), None))?
            .clone(),
    };
    let mut declared: Vec<(Value, String)> = given
        .iter()
        .enumerate()
        .map(|(index, tool)| (tool.clone(), format!("tools[{index}]")))
        .collect();
    if req.get("tools").is_none() {
        let mut seen: Vec<Value> = Vec::new();
        if let Some(Value::Array(input_items)) = req.get("input") {
            for (i, item) in input_items.iter().enumerate() {
                let Some(obj) = item.as_object() else { continue };
                if obj.get("type").and_then(Value::as_str) != Some("additional_tools") {
                    continue;
                }
                let extra = obj
                    .get("tools")
                    .and_then(Value::as_array)
                    .ok_or_else(|| {
                        ResponseError::new(
                            "additional_tools tools must be an array",
                            Some(&format!("input[{i}].tools")),
                            None,
                        )
                    })?;
                for (j, tool) in extra.iter().enumerate() {
                    if seen.contains(tool) {
                        continue;
                    }
                    seen.push(tool.clone());
                    declared.push((tool.clone(), format!("input[{i}].tools[{j}]")));
                }
            }
        }
    }

    for (tool, param) in &declared {
        let Some(obj) = tool.as_object() else {
            return Err(ResponseError::new("expected a tool object", Some(param), None));
        };
        let type_value = obj.get("type");
        let kind = type_value.and_then(Value::as_str);
        if kind == Some("function") || kind == Some("custom") {
            add_tool(&mut tools, &mut names, tool, param, None, "")?;
        } else if kind == Some("namespace") {
            let ns_name = obj.get("name").and_then(Value::as_str).filter(|name| !name.is_empty());
            let Some(ns_name) = ns_name else {
                return Err(ResponseError::new(
                    "a namespace needs a name",
                    Some(&format!("{param}.name")),
                    None,
                ));
            };
            let ns_desc = obj.get("description");
            if let Some(ns_desc) = ns_desc {
                if !ns_desc.is_null() && !ns_desc.is_string() {
                    return Err(ResponseError::new(
                        "namespace description must be a string",
                        Some(&format!("{param}.description")),
                        None,
                    ));
                }
            }
            let ns_tools = obj.get("tools");
            if let Some(ns_tools) = ns_tools {
                if !ns_tools.is_null() && !ns_tools.is_array() {
                    return Err(ResponseError::new(
                        "namespace tools must be an array",
                        Some(&format!("{param}.tools")),
                        None,
                    ));
                }
            }
            let ns_description = ns_desc.and_then(Value::as_str).unwrap_or("");
            if let Some(members) = obj.get("tools").and_then(Value::as_array) {
                for (j, member) in members.iter().enumerate() {
                    let member_obj = member.as_object();
                    let type_ok = member_obj.map_or(false, |member| {
                        match member.get("type") {
                            None => true,
                            Some(value) => {
                                value.as_str() == Some("function") || value.as_str() == Some("custom")
                            }
                        }
                    });
                    if !type_ok {
                        return Err(ResponseError::new(
                            "a namespace holds function tools",
                            Some(&format!("{param}.tools[{j}]")),
                            None,
                        ));
                    }
                    let mut merged = json!({"type": "function"});
                    if let Some(obj) = merged.as_object_mut() {
                        if let Some(member) = member_obj {
                            for (key, value) in member {
                                obj.insert(key.clone(), value.clone());
                            }
                        }
                    }
                    add_tool(
                        &mut tools,
                        &mut names,
                        &merged,
                        &format!("{param}.tools[{j}]"),
                        Some(ns_name),
                        ns_description,
                    )?;
                }
            }
        } else if kind == Some("tool_search") {
            let execution_ok = match obj.get("execution") {
                None | Some(Value::Null) => true,
                Some(value) => value.as_str() == Some("client"),
            };
            if !execution_ok {
                skipped.push("tool_search".to_string());
                continue;
            }
            let name_ok = match obj.get("name") {
                None | Some(Value::Null) => true,
                Some(value) => value.as_str() == Some("tool_search"),
            };
            if !name_ok {
                return Err(ResponseError::new(
                    "the hosted tool_search has a fixed name",
                    Some(&format!("{param}.name")),
                    None,
                ));
            }
            if names.contains_key("tool_search") {
                return Err(ResponseError::new(
                    "tool_search conflicts with a declared tool",
                    Some(&format!("{param}.name")),
                    None,
                ));
            }
            let params = match obj.get("parameters") {
                Some(params) if params.is_object() => params.clone(),
                _ => json!({
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query for deferred tools."},
                        "limit": {"type": "number", "description": "Maximum number of tools to return."},
                    },
                    "required": ["query"],
                }),
            };
            let description = obj
                .get("description")
                .and_then(Value::as_str)
                .filter(|description| !description.is_empty())
                .unwrap_or("Search the available deferred tools (apps, namespaces) by keyword");
            let synth = json!({
                "type": "function",
                "name": "tool_search",
                "description": description,
                "parameters": params,
            });
            add_tool(&mut tools, &mut names, &synth, param, None, "")?;
            names.insert("tool_search".to_string(), tool_search_decl());
        } else if type_value.map_or(false, |value| value.is_string()) {
            skipped.push(type_value.and_then(Value::as_str).unwrap_or("").to_string());
        } else {
            return Err(ResponseError::new("a tool needs a type", Some(&format!("{param}.type")), None));
        }
    }

    let tool_search_declared = names.get("tool_search") == Some(&tool_search_decl());
    if tool_search_declared {
        if let Some(Value::Array(input_items)) = req.get("input") {
            for item in input_items {
                if let Some(obj) = item.as_object() {
                    if obj.get("type").and_then(Value::as_str) == Some("tool_search_output") {
                        if let Some(found) = obj.get("tools").and_then(Value::as_array) {
                            for entry in found {
                                redeclare(entry, None, "", &mut tools, &mut names)?;
                            }
                        }
                    }
                }
            }
        }
    }

    if req.get("tool_choice").and_then(Value::as_str) == Some("none") {
        return Ok(ToolOutcome {
            tools: None,
            names,
            skipped,
        });
    }
    let ordered = if tools.is_empty() {
        None
    } else {
        Some(crate::openai::stable_tool_order_global(&tools))
    };
    Ok(ToolOutcome {
        tools: ordered,
        names,
        skipped,
    })
}

/// Resolve a Responses allowlist against the tools this server can offer. Mirrors
/// `allowed_tool_choice` in `api/responses.py`. Returns `(filtered tools, the resolved mode)`.
pub fn allowed_tool_choice(
    choice: &Value,
    tools: Option<&Vec<Value>>,
    names: &HashMap<String, ToolDecl>,
) -> Result<(Vec<Value>, Value), ResponseError> {
    let Some(choice_obj) = choice.as_object() else {
        return Ok((tools.cloned().unwrap_or_default(), choice.clone()));
    };
    if choice_obj.get("type").and_then(Value::as_str) != Some("allowed_tools") {
        return Ok((tools.cloned().unwrap_or_default(), choice.clone()));
    }
    let mode = choice_obj.get("mode");
    let mode_str = mode.and_then(Value::as_str).unwrap_or("");
    if mode_str != "auto" && mode_str != "required" {
        return Err(ResponseError::new(
            "allowed_tools mode must be auto or required",
            Some("tool_choice.mode"),
            None,
        ));
    }
    let entries = choice_obj.get("tools").and_then(Value::as_array);
    let Some(entries) = entries.filter(|entries| !entries.is_empty()) else {
        return Err(ResponseError::new(
            "allowed_tools needs a non-empty list of tools",
            Some("tool_choice.tools"),
            None,
        ));
    };
    let mut selected: Vec<String> = Vec::new();
    for (i, entry) in entries.iter().enumerate() {
        let param = format!("tool_choice.tools[{i}]");
        let Some(entry_obj) = entry.as_object() else {
            return Err(ResponseError::new("expected a tool object", Some(&param), None));
        };
        let kind = entry_obj.get("type");
        let name = entry_obj.get("name");
        let namespace = entry_obj.get("namespace");
        let kind_ok = kind
            .and_then(Value::as_str)
            .is_some_and(|kind| kind == "function" || kind == "custom");
        let name_str = name.and_then(Value::as_str).filter(|name| !name.is_empty());
        if !kind_ok || name_str.is_none() {
            return Err(ResponseError::new(
                "expected a named function or custom tool",
                Some(&param),
                None,
            ));
        }
        if let Some(namespace) = namespace {
            if !namespace.is_null() && (!namespace.is_string() || namespace.as_str() == Some("")) {
                return Err(ResponseError::new(
                    "namespace must be a non-empty string",
                    Some(&format!("{param}.namespace")),
                    None,
                ));
            }
        }
        let ns = namespace.and_then(Value::as_str).filter(|ns| !ns.is_empty());
        let name_str = name_str.unwrap().to_string();
        let flat = match ns {
            Some(ns) => format!("{ns}.{name_str}"),
            None => name_str.clone(),
        };
        let expected: ToolDecl = (
            ns.map(str::to_string),
            name_str.clone(),
            kind.and_then(Value::as_str).unwrap_or("").to_string(),
        );
        if names.get(&flat) != Some(&expected) {
            return Err(ResponseError::new(
                "the allowed tool must match a tool declared in this request",
                Some(&param),
                None,
            ));
        }
        selected.push(flat);
    }
    let filtered: Vec<Value> = tools
        .map(|tools| {
            tools
                .iter()
                .filter(|tool| {
                    tool.get("name")
                        .and_then(Value::as_str)
                        .map_or(false, |name| selected.contains(&name.to_string()))
                })
                .cloned()
                .collect()
        })
        .unwrap_or_default();
    if filtered.len() != selected.len() {
        return Err(ResponseError::new(
            "allowed tool names must be unambiguous",
            Some("tool_choice.tools"),
            None,
        ));
    }
    Ok((filtered, mode.cloned().unwrap_or(Value::Null)))
}

/// `text.format` -> the chat path's response_format (None: plain text). Mirrors `text_format` in
/// `api/responses.py`.
pub fn text_format(req: &Value) -> Result<Option<Value>, ResponseError> {
    let text = match req.get("text") {
        None | Some(Value::Null) => return Ok(None),
        Some(value) => value,
    };
    let text_obj = text
        .as_object()
        .ok_or_else(|| ResponseError::new("text must be an object", Some("text"), None))?;
    let fmt = match text_obj.get("format") {
        None | Some(Value::Null) => return Ok(None),
        Some(value) => value,
    };
    let fmt_obj = fmt
        .as_object()
        .ok_or_else(|| ResponseError::new("text.format must be an object", Some("text.format"), None))?;
    let kind = fmt_obj.get("type");
    if kind.map_or(true, Value::is_null) || kind.and_then(Value::as_str) == Some("text") {
        return Ok(None);
    }
    if kind.and_then(Value::as_str) == Some("json_object") {
        return Ok(Some(json!({"type": "json_object"})));
    }
    if kind.and_then(Value::as_str) == Some("json_schema") {
        let mut spec = Map::new();
        for key in ["name", "schema", "strict", "description"] {
            if let Some(value) = fmt_obj.get(key) {
                spec.insert(key.to_string(), value.clone());
            }
        }
        return Ok(Some(json!({"type": "json_schema", "json_schema": Value::Object(spec)})));
    }
    Err(ResponseError::new(
        "text.format.type must be text, json_object or json_schema",
        Some("text.format.type"),
        None,
    ))
}

/// What this stateless server cannot do, refused before anything runs. Mirrors `check_request` in
/// `api/responses.py`.
pub fn check_request(req: &Value) -> Result<(), ResponseError> {
    if is_truthy(req.get("previous_response_id").unwrap_or(&Value::Null)) {
        return Err(ResponseError::new(
            "this server keeps no responses (stateless): send the whole conversation in input instead of \
             previous_response_id",
            Some("previous_response_id"),
            Some("unsupported_parameter"),
        ));
    }
    if is_truthy(req.get("conversation").unwrap_or(&Value::Null)) {
        return Err(ResponseError::new(
            "this server keeps no conversations (stateless): send the whole conversation in input",
            Some("conversation"),
            Some("unsupported_parameter"),
        ));
    }
    if is_truthy(req.get("background").unwrap_or(&Value::Null)) {
        return Err(ResponseError::new(
            "background responses are not supported: use stream or wait for the answer",
            Some("background"),
            Some("unsupported_parameter"),
        ));
    }
    if is_truthy(req.get("prompt").unwrap_or(&Value::Null)) {
        return Err(ResponseError::new(
            "stored prompt templates are not supported: send instructions and input",
            Some("prompt"),
            Some("unsupported_parameter"),
        ));
    }
    if let Some(n) = req.get("max_output_tokens").filter(|value| !value.is_null()) {
        let whole = n.as_i64();
        if n.is_boolean() || !n.is_number() || n.is_f64() || whole.is_none() || whole < Some(1) {
            return Err(ResponseError::new(
                "max_output_tokens must be a positive whole number",
                Some("max_output_tokens"),
                None,
            ));
        }
    }
    if let Some(reasoning) = req.get("reasoning") {
        if !reasoning.is_null() && !reasoning.is_object() {
            return Err(ResponseError::new("reasoning must be an object", Some("reasoning"), None));
        }
    }
    if let Some(summary) = req.get("reasoning").and_then(|reasoning| reasoning.get("summary")) {
        if !summary.is_null() {
            let ok = summary
                .as_str()
                .map_or(false, |summary| SUMMARY_LEVELS.contains(&summary) || summary == "none");
            if !ok {
                return Err(ResponseError::new(
                    "reasoning.summary must be one of auto, concise, detailed or none",
                    Some("reasoning.summary"),
                    None,
                ));
            }
        }
    }
    Ok(())
}

/// The alternatives a response's output text carries (`top_logprobs`, 0..=`MAX_TOP`) when `include`
/// names message.output_text.logprobs, else None; a bad top_logprobs is refused. Mirrors
/// `requested_logprobs` in `api/responses.py`.
pub fn requested_logprobs(req: &Value) -> Result<Option<i64>, ResponseError> {
    if let Some(top) = req.get("top_logprobs").filter(|value| !value.is_null()) {
        let whole = top.as_i64();
        if top.is_boolean() || !top.is_number() || top.is_f64() || whole.is_none() || !(0..=MAX_TOP).contains(&whole.unwrap()) {
            return Err(ResponseError::new(
                format!("top_logprobs must be a whole number from 0 to {MAX_TOP}"),
                Some("top_logprobs"),
                None,
            ));
        }
    }
    let named = req
        .get("include")
        .and_then(Value::as_array)
        .map(|include| {
            include
                .iter()
                .any(|value| value.as_str() == Some("message.output_text.logprobs"))
        })
        .unwrap_or(false);
    if named {
        let top = req.get("top_logprobs").and_then(Value::as_i64);
        Ok(Some(top.unwrap_or(0)))
    } else {
        Ok(None)
    }
}

/// The reasoning effort as the template kwargs. Mirrors `template_kwargs` in `api/responses.py`.
pub fn template_kwargs(req: &Value) -> Result<Value, ResponseError> {
    let effort = req.get("reasoning").and_then(|reasoning| reasoning.get("effort"));
    let choice = effort_kwargs(effort.unwrap_or(&Value::Null))
        .map_err(|message| ResponseError::new(message, Some("reasoning.effort"), None))?;
    Ok(match choice {
        EffortChoice::None => json!({}),
        EffortChoice::Off => json!({"enable_thinking": false}),
        EffortChoice::Tier(tier) => json!({"reasoning_effort": tier}),
        EffortChoice::Number(number) => json!({"reasoning_effort": number}),
    })
}

// ------------------------------------------------------------------------------------------------ output -> response

/// The current wall-clock time in whole seconds, as the response's `created_at` / `completed_at`.
fn now_epoch() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs() as i64)
}

/// Builds one response's output items and typed events from the service's output events.
///
/// Mirrors the `Assembler` class in `api/responses.py`. The open output item lives as the last entry
/// of `response.output`; `open` says whether one is currently open (Python's `self.item is not None`).
pub struct Assembler {
    names: HashMap<String, ToolDecl>,
    encrypted: bool,
    prompt_tokens: i64,
    seq: i64,
    open: bool,
    chunks: Vec<String>,
    call_idx: Option<usize>,
    lps: Vec<Value>,
    want_lp: bool,
    lps_reasoning: Vec<Value>,
    lps_tools: HashMap<usize, Vec<Value>>,
    calls: Vec<usize>,
    summary_channel: bool,
    response: Value,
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

    fn output_len(&self) -> usize {
        self.response["output"].as_array().map_or(0, |output| output.len())
    }

    fn index(&self) -> i64 {
        self.output_len() as i64 - 1
    }

    fn output_last(&self) -> Option<&Value> {
        self.response["output"].as_array().and_then(|output| output.last())
    }

    fn output_last_mut(&mut self) -> Option<&mut Value> {
        self.response["output"].as_array_mut().and_then(|output| output.last_mut())
    }

    fn item_type(&self) -> String {
        self.output_last()
            .and_then(|item| item.get("type"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string()
    }

    fn last_id(&self) -> String {
        self.output_last()
            .and_then(|item| item.get("id"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string()
    }

    // --- events

    /// One typed event: `{"type": kind, "sequence_number": seq, ...data}`. Mirrors `Assembler.event`.
    fn event(&mut self, kind: &str, data: Value) -> Value {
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
    fn flush_text(&mut self) {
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
    fn reasoning_delta(&mut self, item_id: &str, delta: &str, logprobs: Option<Value>) -> Value {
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
    fn open_item(&mut self, item: Value) -> Vec<Value> {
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
    fn close(&mut self, status: &str) -> Vec<Value> {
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
    fn call_item(&self, ev: &Event) -> Value {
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

// ---------------------------------------------------------------------------
// The /v1/responses route — the port of `ChatRoutes._responses` / `_responses_prepare`
// in `serve/handler_chat.py`.
//
// The prepare phase resolves and validates the request — every 400 it can raise becomes a
// Responses `error` body, with the same param and code the Python route names — and the
// generation driver feeds the engine's tokens through the reply parser into the [`Assembler`],
// exactly as `_responses_prepare` hands `svc.run` to `asm.feed`.
//
// Service-layer machinery the Python route rides on is staged, as it is for
// `openai::chat_completions`: the turn gate and the load (`_take_turn`/`svc.load`), the live
// request (`_open_live`, whose id pins the assembler's), telemetry capture and primed replay
// (`monitor.capture`/`primed`), the ping timeline (the SSE keep-alive and the 15 s
// `in_progress` beat), and the server's `--more-samplers` and `--reasoning-budget` settings.
// The handler drives the engine directly; those land with the service wiring (p4-handler).
// ---------------------------------------------------------------------------

/// The cap tracked unknown hosted-tool names per service, as `HOSTED_TOOLS_NOTED_MAX` in
/// `serve/handler_chat.py`.
pub const HOSTED_TOOLS_NOTED_MAX: usize = 64;

/// The hosted-tool names already warned about, bounded per service — mirrors
/// `hosted_tools_noted` in `_responses_prepare`.
#[derive(Default)]
pub struct HostedNoted {
    noted: HashSet<String>,
}

impl HostedNoted {
    /// The skipped names to warn about now: those not noted yet, sorted and deduped, each noted
    /// and cleaned for the log. Hosted types log as they are; anything else logs cleaned, and
    /// once [`HOSTED_TOOLS_NOTED_MAX`] names are tracked the rest log nothing (mirrors the
    /// `elif len(noted) < HOSTED_TOOLS_NOTED_MAX` branch).
    pub fn note(&mut self, skipped: &[String]) -> Vec<String> {
        let mut fresh: Vec<String> = skipped
            .iter()
            .filter(|name| !self.noted.contains(*name))
            .cloned()
            .collect();
        fresh.sort();
        fresh.dedup();
        let mut to_log = Vec::new();
        for name in fresh {
            if HOSTED_TOOLS.contains(&name.as_str()) {
                self.noted.insert(name.clone());
                to_log.push(name);
            } else if self.noted.len() < HOSTED_TOOLS_NOTED_MAX {
                self.noted.insert(name.clone());
                to_log.push(crate::handler_body::clean_log_token(&name, crate::handler_body::LOG_TOKEN_LIMIT));
            }
        }
        to_log
    }
}

/// Whether the request's `input` carries a compaction item the server cannot decode — the
/// warning `_responses_prepare` prints once per service. Mirrors the `foreign_compaction_noted`
/// block. A part that is not an object reads as carrying nothing, where Python's `item.get`
/// would raise.
pub fn carries_compaction(items: Option<&Value>) -> bool {
    match items.and_then(Value::as_array) {
        None => false,
        Some(items) => items.iter().any(|item| {
            item.get("type")
                .and_then(Value::as_str)
                .map_or(false, |kind| COMPACTION_ITEMS.contains(&kind))
        }),
    }
}

/// The per-service "skipped compaction history" warning, once — mirrors
/// `foreign_compaction_noted` on the service. The Rust server runs one service per process,
/// so a process-wide flag is the mirror.
static COMPACTION_NOTED: AtomicBool = AtomicBool::new(false);

/// The hosted-tools warning tracker, once per service — mirrors `hosted_tools_noted`.
static HOSTED_NOTED: std::sync::LazyLock<Mutex<HostedNoted>> =
    std::sync::LazyLock::new(|| Mutex::new(HostedNoted { noted: HashSet::new() }));

/// The prepare phase's resolved request: the validation half of `_responses_prepare`
/// (handler_chat.py:190-262). The rendering and the thinking settle ride the service's `prepare`,
/// which the handler calls on the granted replica; this resolves the request's messages, tools,
/// kwargs, cap, grammar, sampling, logprobs and stops on the model's unit.
struct Prepared {
    /// The chat template's messages (Python's `messages`).
    messages: Vec<Value>,
    /// The forced tools (Python's `tools`); `None` sends none.
    forced_tools: Option<Vec<Value>>,
    /// The forced call's opening (Python's `force`); `None` forces nothing.
    force: Option<String>,
    /// The template kwargs, before the service's `thinking_kwargs` pass (Python's `kw`).
    kw: Map<String, Value>,
    /// The asked answer cap; `<= 0` is unset, the rest of the context (Python's `max_new`).
    requested: i64,
    /// The settled grammar spec, which rides the sampling map (Python's `req[GRAMMAR_KEY]`).
    grammar: Option<Value>,
    /// The sampling overrides, `stop` and the logprobs count included (Python's `sampling`).
    sampling: Map<String, Value>,
    /// The logprobs ask's count, `None` when the request asked for none.
    want_logprobs: Option<i64>,
    /// Whether the client streams.
    stream: bool,
    /// `{template name: (namespace, name, kind)}` — what a flat name resolves to, for the assembler.
    names: HashMap<String, ToolDecl>,
    /// Whether the request asked for `reasoning.encrypted_content`, for the assembler.
    encrypted: bool,
}

/// A server-error response in the Responses API's shape — `responses_error_body` in Python.
fn server_error(status: u16, message: &str, code: &str) -> Response {
    let error = ResponseError {
        message: message.to_string(),
        param: None,
        code: Some(code.to_string()),
        status,
        kind: "server_error".to_string(),
    };
    let status = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    (status, Json(error.body())).into_response()
}

/// A `ResponseError` as the HTTP response its `status` names — `self._json(e.status, e.body())`.
fn response_error_http(error: &ResponseError) -> Response {
    let status = StatusCode::from_u16(error.status).unwrap_or(StatusCode::BAD_REQUEST);
    (status, Json(error.body())).into_response()
}

/// A prepare-phase failure, as `_responses_prepare`'s `except ValueError` maps it (handler_chat.py
/// lines 255-257): the `input` param, and `context_length_exceeded` when the message says context.
fn prepare_error(message: String) -> Response {
    let code = if message.contains("context") {
        Some("context_length_exceeded")
    } else {
        None
    };
    response_error_http(&ResponseError::new(message, Some("input"), code))
}

/// The service's DONE figures as the done dict `Assembler::finish` reads: the finish reason, the
/// token totals, the cached prompt tokens (`reused`), the thinking tokens, and the server's
/// thinking close (`reasoning_wrap_up`) when there is one.
fn done_value(info: &DoneFacts) -> Value {
    json!({
        "finish": info.finish,
        "completion_tokens": info.completion_tokens,
        "prompt_tokens": info.prompt_tokens,
        "reused": info.reused.unwrap_or(0),
        "reasoning_tokens": info.reasoning_tokens,
        "reasoning_wrap_up": info.reasoning_wrap_up.clone().unwrap_or(Value::Null),
    })
}

/// One SSE event: `event: <type>` plus the JSON object — Python's `send(e)` in `_responses`.
fn sse_event(event: &Value) -> SseEvent {
    let name = event.get("type").and_then(Value::as_str).unwrap_or("message");
    SseEvent::default().event(name).data(event.to_string())
}

/// `POST /v1/responses` — mirrors `ChatRoutes._responses` in `serve/handler_chat.py`.
pub async fn responses(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let req: Value = match serde_json::from_slice(&body) {
        Ok(request) => request,
        Err(error) => {
            return error_response(StatusCode::BAD_REQUEST, &format!("invalid request body: {error}"))
        }
    };

    // The model resolves through the router exactly as the OpenAI route does: the index for the
    // state's facts, then the unit the router serves it under. An unknown name is a 404 in the
    // responses shape, and with one model loaded an unknown non-blank name is still served by the
    // only one (#456) — `resolve_model` carries that.
    let index = match resolve_model(&state, "/v1/responses", req.get("model")) {
        Ok(index) => index,
        Err(response) => return response,
    };
    let unit = match state.router.service_for(Some(state.models[index].name.as_str())) {
        Ok(Some(unit)) => unit,
        Ok(None) | Err(_) => return unknown_model_response("/v1/responses", req.get("model")),
    };

    // The prepare phase — the port of `_responses_prepare`'s validation half, resolved on the
    // model's unit.
    let prep = match prepare_responses(&state, &unit, &req) {
        Ok(prep) => prep,
        Err(response) => return response,
    };
    let Prepared {
        messages,
        forced_tools,
        force,
        kw,
        requested,
        grammar,
        mut sampling,
        want_logprobs,
        stream,
        names,
        encrypted,
    } = prep;

    // Register the request under its response id (Python's `_open_live`), take the model's turn —
    // which may wait for a swap — and load it (Python's `_take_turn` + `self.svc.load()`). The turn
    // guard leaves it and closes the live entry when the handler returns (Python's `_end_request`).
    let id = new_id("resp");
    let session = session_id_from(&headers, &req, &state.session_headers);
    let live = state.router.live_open(
        &id,
        session.as_deref(),
        client_request_id_from(&headers).as_deref(),
    );
    let mut guard = TurnGuard {
        router: Arc::clone(&state.router),
        turn: None,
        live: Arc::clone(&live),
    };
    let turn = state.router.join(
        &unit,
        &JoinOpts {
            // Python's `generation=live is not None`; the live entry is always open here.
            generation: true,
            session: live.session(),
            prefix: &chat_pool_prefix(&state.router, &unit, &live, &messages),
            forced: force.is_some(),
            request_id: Some(live.id()),
        },
    );
    guard.turn = Some(Arc::clone(&turn));
    if let Err(failure) = wait_for_turn_async(&state.router, &turn).await {
        return responses_server_failure(&failure, state.router.stopping());
    }
    // The granted replica (Python's `self.svc = self.turn.replica`): a pool selection may replace
    // the service the model resolved to.
    let unit = turn.replica();
    if let Err(failure) = blocking(|| unit.load()) {
        return responses_server_failure(&failure, state.router.stopping());
    }
    // The grammar rides the sampling map, where the run reads it (Python's `req[GRAMMAR_KEY]`).
    if let Some(spec) = grammar {
        sampling.insert(grammar::REQUEST_KEY.to_string(), spec);
    }

    // `ids, thinking, max_new = self.svc.prepare(messages, tools, kw, max_new, force=force)`:
    // render and settle the prompt on the granted replica — the service renders the model's own
    // chat template (the old handler's hardcoded `qwen4::render_spans` is gone). Python's
    // ContextOverflow (serve/prompt.py:17) is a ValueError — a client error, a 400.
    let prepare_tools = forced_tools
        .as_ref()
        .map(|tools| Value::Array(tools.clone()));
    let prepared = match blocking(|| {
        unit.prepare(&ChatPrepareArgs {
            messages: &messages,
            tools: prepare_tools.as_ref(),
            kwargs: &kw,
            max_new: requested,
            force: force.as_deref(),
        })
    }) {
        Ok(prepared) => prepared,
        Err(PrepareFailure::Starting(message)) => {
            return server_error(503, &message, "server_error")
        }
        Err(PrepareFailure::Request(request_error)) => {
            return responses_request_failure(&request_error)
        }
    };

    // Python's `_debug_req("responses", req, messages, tools, max_new, thinking, len(ids))`
    // (handler_chat.py:258). The text prompt's count is the engine's to report — it reads as the
    // display estimate Python's uncounted `PromptText` gives until the engine counts it.
    let prompt_tokens = match &prepared.prompt {
        ChatPrompt::Ids(ids) => ids.len() as i64,
        ChatPrompt::Text { text, .. } => (text.chars().count() / 4).max(1) as i64,
    };
    debug_req(
        "responses",
        &req,
        &messages,
        forced_tools.as_deref(),
        prepared.max_new,
        prepared.thinking,
        prompt_tokens,
    );

    // The assembler (Python's `Assembler(req, self.svc.model, len(ids), names, encrypted, rid)`):
    // the logprobs ask rides the request under the service's key, where the assembler reads it, and
    // the live request's id pins the response id (`rid=self.live.id`).
    let mut asm_req = req.clone();
    asm_req[LOGPROBS_KEY] = want_logprobs.map_or(Value::Null, Value::from);
    let mut asm = Assembler::new(
        &asm_req,
        &state.models[index].name,
        prompt_tokens,
        names,
        encrypted,
        Some(&id),
    );

    // `cancel = self._client_cancel()`: the run's wake event. The client-disconnect wiring is
    // deferred with the raw path's.
    let cancel = Arc::new(WakeEvent::new());
    let args = ChatRunArgs {
        prompt: prepared.prompt,
        thinking: prepared.thinking,
        // Python passes the forced tools to the run; the parser reads them off it.
        tools: forced_tools,
        max_new: prepared.max_new,
        sampling: Some(sampling),
        cancel,
        force,
        session,
        live: Some(Arc::clone(&live)),
        // Python's `stream_tools=bool(req.get("stream"))`.
        stream_tools: stream,
        pin_session: pin_session_from(&headers),
    };

    if stream {
        responses_stream(unit, guard, args, asm, state.router.stopping())
    } else {
        // The blocking path (handler_chat.py lines 125-148): the whole generation through the
        // assembler, collected into the single response object a non-streaming client gets.
        let mut collected: Vec<Value> = asm.start();
        // The run owns everything it touches, so a dropped handler future (the client left) can
        // set the cancel event and end it early; the turn guard rides the closure so the turn is
        // held until the run has really ended.
        let cancel = Arc::clone(&args.cancel);
        let (result, collected) = match run_unless_dropped(&cancel, move || {
            let _guard = guard;
            let mut asm = asm;
            let result = unit.run(args, &mut |item| {
                collected.extend(feed_item(&mut asm, &item));
                ServiceFlow::Continue
            });
            (result, collected)
        })
        .await
        {
            Ok(done) => done,
            Err(failure) => return responses_server_failure(&failure, state.router.stopping()),
        };
        if let Err(failure) = result {
            return run_failure_response(&failure, state.router.stopping());
        }
        // Python's `collect` answers `None` when no event ever came, and the route writes no
        // response at all; an empty 200 is the closest this stack has.
        match collect(&collected) {
            Some(result) => (StatusCode::OK, Json(result)).into_response(),
            None => (StatusCode::OK, String::new()).into_response(),
        }
    }
}

/// The streaming path (handler_chat.py lines 99-180): the assembler's events go out as SSE
/// `event:` frames as the service produces them. A ping that opens no event is the keep-alive
/// comment, or the 15 s `response.in_progress` beat once that long has passed since the last event
/// (Python's `yield None` and the send loop's timer); a mid-stream failure becomes a
/// `response.failed`. The turn guard rides the thread: the turn is left and the live entry closed
/// when the run ends, as Python's `_end_request` runs when the SSE loop completes. A client that
/// leaves winds the run down (`ServiceFlow::Stop`, Python's `GeneratorExit`).
fn responses_stream(
    unit: Arc<dyn RouterUnit>,
    guard: TurnGuard,
    args: ChatRunArgs,
    mut asm: Assembler,
    stopping: bool,
) -> Response {
    let (sender, receiver) = mpsc::unbounded_channel::<Result<SseEvent, Infallible>>();
    let tx = sender.clone();
    // The client-disconnect wire (handoff 5.3): the SSE body below carries this run's cancel, so a
    // client that leaves — even while the request is still queued at the service level — sets it,
    // and the turn wait gives the place up instead of holding it until the first token.
    let cancel = Arc::clone(&args.cancel);
    std::thread::spawn(move || {
        let _guard = guard;
        // The response.created family opens the stream (handler_chat.py line 100).
        for event in asm.start() {
            if tx.send(Ok(sse_event(&event))).is_err() {
                return;
            }
        }
        let mut last = std::time::Instant::now();
        let result = unit.run(args, &mut |item| {
            if matches!(item, ServiceItem::Ping) {
                // Python's `yield None`: the send loop writes an `in_progress` beat every 15 s and
                // a keep-alive comment otherwise (handler_chat.py lines 157-164).
                if last.elapsed().as_secs() >= 15 {
                    let _ = tx.send(Ok(sse_event(&asm.in_progress())));
                    last = std::time::Instant::now();
                } else {
                    let _ = tx.send(Ok(SseEvent::default().comment("keep-alive")));
                }
            } else {
                for event in feed_item(&mut asm, &item) {
                    if tx.send(Ok(sse_event(&event))).is_err() {
                        return ServiceFlow::Stop;
                    }
                }
                last = std::time::Instant::now();
            }
            ServiceFlow::Continue
        });
        if let Err(failure) = result {
            // A mid-stream failure: response.failed (handler_chat.py lines 171-174).
            let message = run_failure_message(&failure, stopping);
            let _ = tx.send(Ok(sse_event(&asm.failed(&message, "server_error"))));
        }
    });

    Sse::new(crate::handler_raw::CancelOnStream::new(
        UnboundedReceiverStream::new(receiver),
        &cancel,
    ))
    .into_response()
}

/// Fold one service item into the assembler, returning the Responses events it opens. A ping and a
/// logprob entry open none: the stream writes the ping as its keep-alive beat, and the logprobs
/// ride the assembler until the next delta or the finish. A cancelled run's DONE opens none — the
/// response stays in progress (handler_chat.py line 114).
fn feed_item(asm: &mut Assembler, item: &ServiceItem) -> Vec<Value> {
    match item {
        ServiceItem::Event(ev) => asm.feed(ev),
        ServiceItem::Logprobs(channel, entry, call) => {
            let channel = match channel {
                logprobs::Channel::Reasoning => "reasoning",
                logprobs::Channel::Content => "content",
                logprobs::Channel::Tool => "tool",
            };
            asm.logprob(channel, entry.to_json(), *call);
            Vec::new()
        }
        ServiceItem::Done(facts) if facts.finish != "cancel" => asm.finish(&done_value(facts)),
        ServiceItem::Done(_) | ServiceItem::Ping => Vec::new(),
    }
}

/// The prepare phase — the port of `_responses_prepare` (handler_chat.py lines 190-262) with the
/// service-layer steps inlined as `openai::chat_completions` inlines them. The rendering and the
/// thinking settle ride the service's `prepare`, which the handler calls on the granted replica;
/// this resolves the request's messages, tools, kwargs, cap, grammar, sampling, logprobs and stops
/// on the model's unit.
fn prepare_responses(
    state: &AppState,
    unit: &Arc<dyn RouterUnit>,
    req: &Value,
) -> Result<Prepared, Response> {
    // The request's own checks (handler_chat.py line 191).
    if let Err(error) = check_request(req) {
        return Err(response_error_http(&error));
    }

    // `instructions` + `input` -> the chat template's messages (line 192). The Qwen4 dialect's
    // `late_system` is false, as `qwen4::LATE_SYSTEM` reads.
    let messages = match input_messages(req, LATE_SYSTEM) {
        Ok(messages) => messages,
        Err(error) => return Err(response_error_http(&error)),
    };

    // The compaction warning, once per service (lines 194-197).
    if carries_compaction(req.get("input")) && !COMPACTION_NOTED.swap(true, Ordering::Relaxed) {
        println!("[server] warning: /v1/responses skipped compaction history it cannot decode");
    }

    // The request's tools and the choice they answer to (lines 198-199).
    let ToolOutcome {
        tools: declared,
        names,
        skipped,
    } = match request_tools(req) {
        Ok(outcome) => outcome,
        Err(error) => return Err(response_error_http(&error)),
    };
    let (tools, choice) = match allowed_tool_choice(
        req.get("tool_choice").unwrap_or(&Value::Null),
        declared.as_ref(),
        &names,
    ) {
        Ok(resolved) => resolved,
        Err(error) => return Err(response_error_http(&error)),
    };

    // The forced call (lines 200-203): a bad choice is a 400 naming `tool_choice`, resolved through
    // the model's own forced opening.
    let (forced_tools, force) = match forced_call(
        &choice,
        Some(&tools),
        Some(&|name: &str| unit.forced_opening(if name.is_empty() { None } else { Some(name) })),
    ) {
        Ok(result) => result,
        Err(message) => {
            return Err(response_error_http(&ResponseError::new(message, Some("tool_choice"), None)))
        }
    };

    // The template kwargs and the text format (lines 204-209).
    if let Err(error) = template_kwargs(req) {
        return Err(response_error_http(&error));
    }
    let text = match text_format(req) {
        Ok(text) => text,
        Err(error) => return Err(response_error_http(&error)),
    };
    if let Err(message) = structured::check_format(text.as_ref()) {
        return Err(response_error_http(&ResponseError::new(
            message.replace("response_format", "text.format"),
            Some("text.format"),
            None,
        )));
    }

    // The grammar (lines 210-219): `require_grammar`'s refusal and the grammar resolution's
    // failures both name `text.format` / `grammar`, as the handler's replacements do.
    if grammar::unenforced(state.grammar.enabled, text.as_ref()) {
        return Err(response_error_http(&ResponseError::new(
            "response_format json_schema and json_object (structured output) need grammar enabled on this server; start it without --no-grammar, or send strict: true"
                .replace("response_format", "text.format"),
            Some("text.format"),
            None,
        )));
    }
    let parallel = req
        .get("parallel_tool_calls")
        .map_or(true, |value| value != &Value::Bool(false));
    let own = match grammar::grammar_spec(
        state.grammar.enabled,
        forced_tools.as_deref(),
        Some(&choice),
        req.get("tools"),
        text.as_ref(),
        parallel,
    ) {
        Ok(spec) => spec,
        Err(message) => {
            return Err(response_error_http(&ResponseError::new(message, Some("grammar"), None)))
        }
    };
    let explicit =
        match grammar::request_grammar(req.get("grammar"), req.get("grammar_schema"), state.grammar.gbnf)
        {
            Ok(explicit) => explicit,
            Err(message) => {
                return Err(response_error_http(&ResponseError::new(message, Some("grammar"), None)))
            }
        };
    let has_tools = forced_tools.as_ref().map_or(false, |tools| !tools.is_empty());
    let grammar_spec = match grammar::explicit_grammar(explicit, own.as_ref(), has_tools) {
        Ok(spec) => spec,
        Err(message) => {
            return Err(response_error_http(&ResponseError::new(message, Some("grammar"), None)))
        }
    };

    // The hosted-tools warning (lines 220-232), once per name and bounded.
    let to_log = {
        let mut noted = HOSTED_NOTED.lock().unwrap_or_else(|error| error.into_inner());
        noted.note(&skipped)
    };
    if !to_log.is_empty() {
        println!(
            "[server] warning: /v1/responses ignores hosted tools {}",
            to_log.join(", ")
        );
    }

    // The reasoning budget and the sampling checks (lines 233-241). The server's own
    // `--reasoning-budget` default and `--more-samplers` flag have no AppState counterpart yet, so
    // the budget defaults to none and the samplers check reads as off, as the raw routes'
    // `sampling_from_raw` does.
    if let Err(message) = service_core::reasoning_budget(req, 0, true) {
        return Err(response_error_http(&ResponseError::new(
            message,
            Some("reasoning_budget_tokens"),
            None,
        )));
    }
    let mut sampling = match sampling_from_raw(req, false, false) {
        Ok(sampling) => sampling,
        Err(message) => {
            // Python: `ResponsesError(str(e), str(e).split(":")[0])` — the param is the field's name.
            let param = message.split(':').next().unwrap_or("").to_string();
            return Err(response_error_http(&ResponseError::new(message, Some(&param), None)));
        }
    };

    // The logprobs ask (line 242): the Responses API's own key, read by the assembler. The count
    // rides the sampling, where the run's logprob seam reads it.
    let want_lp = match requested_logprobs(req) {
        Ok(value) => value,
        Err(error) => return Err(response_error_http(&error)),
    };
    if let Some(count) = want_lp {
        sampling.insert(LOGPROBS_KEY.to_string(), json!(count));
    }

    // The stop strings (lines 243-246). The valid stops ride the sampling, where the run's
    // StopMatcher cuts the answer at them (serve/service.py:98).
    if let Err(message) = stop_strings(Some(req)) {
        return Err(response_error_http(&ResponseError::new(message, Some("stop"), None)));
    }
    if let Some(stop) = req.get("stop").filter(|value| !value.is_null()) {
        sampling.insert("stop".to_string(), stop.clone());
    } else if let Some(seq) = req.get("stop_sequences").filter(|value| !value.is_null()) {
        sampling.insert("stop_sequences".to_string(), seq.clone());
    }

    // The thinking controls, as `openai::chat_completions` resolves them: the service's `prepare`
    // does the same through the dialect (lines 250-257). The kwargs the render path resolves ride
    // the prepare, where the service's `prepare` reads them.
    let thinking = qwen4::ThinkingRequest {
        reasoning_budget: req
            .get("reasoning_budget_tokens")
            .or_else(|| req.get("thinking_budget_tokens"))
            .or_else(|| req.get("reasoning_budget")),
        reasoning_effort: req.get("reasoning_effort"),
        reasoning: req.get("reasoning"),
        enable_thinking: req.get("enable_thinking"),
        chat_template_kwargs: req.get("chat_template_kwargs"),
    };
    let kwargs = match qwen4::thinking_kwargs(&thinking) {
        Ok(kwargs) => kwargs,
        Err(message) => return Err(prepare_error(message)),
    };

    // The template kwargs the service's `prepare` renders with: the thinking controls, then the
    // format kwargs the model's dialect adds (Python's `kw.update(format_kwargs(...))`).
    let mut kw: Map<String, Value> = Map::new();
    if kwargs.enable_thinking == Some(false) {
        kw.insert("enable_thinking".to_string(), Value::Bool(false));
    }
    if let Some(level) = &kwargs.reasoning_effort {
        kw.insert("reasoning_effort".to_string(), level.clone());
    }
    if let Some(keep) = kwargs.preserve_reasoning {
        kw.insert("preserve_reasoning".to_string(), Value::Bool(keep));
    }
    kw.extend(unit.format_kwargs(text.as_ref()));

    // The token cap (line 251): `req.get("max_output_tokens") or 0`; 0 leaves it to the server,
    // which answers with the rest of the context. A non-integer reads as none, where Python's `or`
    // would pass the value to `prepare`.
    let requested = req.get("max_output_tokens").and_then(Value::as_i64).unwrap_or(0);

    // The assembler's inputs (lines 259-261): the hosted-tools names and the encrypted-content ask.
    let include: Vec<&str> = req
        .get("include")
        .and_then(Value::as_array)
        .map_or_else(Vec::new, |items| items.iter().filter_map(Value::as_str).collect());
    let encrypted = include.contains(&"reasoning.encrypted_content");

    let stream = req.get("stream").map_or(false, |value| is_truthy(value));

    Ok(Prepared {
        messages,
        forced_tools,
        force,
        kw,
        requested,
        grammar: grammar_spec,
        sampling,
        want_logprobs: want_lp,
        stream,
        names,
        encrypted,
    })
}

/// A request error as the Responses API's answer (handler_chat.py:122-135): a context refusal is a
/// 400 coded `context_length_exceeded`, the KV-pool and plain refusals 400s, and the engine's own
/// failure a 500.
fn responses_request_failure(error: &RequestError) -> Response {
    match error {
        RequestError::Overflow(overflow) => prepare_error(overflow.message.clone()),
        RequestError::Client(text) | RequestError::KvRoom(text) => prepare_error(text.clone()),
        RequestError::Engine(text) => server_error(500, text, "server_error"),
    }
}

/// A run's failure as the answer before the stream starts (handler_chat.py:128-135): the request's
/// refusal a 400, an engine death a 503 carrying the restart hint, the engine's own failure a 500.
fn run_failure_response(failure: &SoloFailure, stopping: bool) -> Response {
    match failure {
        SoloFailure::Request(request) => responses_request_failure(request),
        SoloFailure::Died(message) | SoloFailure::Silent(message) => {
            server_error(503, &died_text(message, stopping), "server_error")
        }
    }
}

/// A run's failure as the mid-stream `response.failed`'s message (handler_chat.py:171-174): the
/// engine's death with the restart hint, or the request's refusal worded as the route words one.
fn run_failure_message(failure: &SoloFailure, stopping: bool) -> String {
    match failure {
        SoloFailure::Died(message) | SoloFailure::Silent(message) => died_text(message, stopping),
        SoloFailure::Request(request) => request.message().to_string(),
    }
}

/// The engine's death text with the restart hint, unless the server is stopping (Python's `_died`,
/// handler.py:270-271): a death while stopping carries no hint.
fn died_text(message: &str, stopping: bool) -> String {
    if stopping {
        message.to_string()
    } else {
        format!("{message}; the next request restarts it")
    }
}

/// A router turn's or load's failure as the Responses API's answer (handler_chat.py:93-96): a busy
/// model a 409, and the queue, starting and engine refusals a 503 — an engine death carrying the
/// restart hint unless the server is stopping.
fn responses_server_failure(failure: &ServerFailure, stopping: bool) -> Response {
    let message = failure.message();
    match failure {
        ServerFailure::ModelBusy(_) => server_error(409, message, "model_busy"),
        other if other.is_engine_death() => {
            server_error(503, &died_text(message, stopping), "server_error")
        }
        // `GpuBusy`, `EngineStarting`, `EngineStuck`, the queue and starting refusals read as a
        // plain 503 server_error, as Python's matching except clauses do.
        _ => server_error(503, message, "server_error"),
    }
}

/// The prompt head a pooled model's chat turn carries (Python's `_take_turn`'s messages branch,
/// handler.py:258-267): `"chat\n"` then each message's JSON — sorted keys, as Python's
/// `json.dumps(message, sort_keys=True)` — up to `POOL_PREFIX_CHARS`, each message on its own line
/// so adding turns preserves the earlier prefix. Only for a pooled model whose request names no
/// session.
fn chat_pool_prefix(
    router: &Router,
    unit: &Arc<dyn RouterUnit>,
    live: &LiveRequest,
    messages: &[Value],
) -> String {
    if live.session().is_some() || !router.is_pooled(unit) {
        return String::new();
    }
    let mut chunks: Vec<String> = vec!["chat\n".to_string()];
    let mut remaining =
        crate::router::POOL_PREFIX_CHARS as isize - chunks[0].chars().count() as isize;
    for message in messages {
        let text = serde_json::to_string(&sort_keys(message)).unwrap_or_default();
        let head: String = text.chars().take(remaining.max(0) as usize).collect();
        let chunk = format!("{head}\n");
        remaining -= chunk.chars().count() as isize;
        chunks.push(chunk);
        if remaining <= 0 {
            break;
        }
    }
    chunks.concat()
}

/// A value with its object keys sorted, as Python's `json.dumps(..., sort_keys=True)` does (the
/// crate's `Map` keeps insertion order).
fn sort_keys(value: &Value) -> Value {
    match value {
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(key, value)| (key.clone(), sort_keys(value)))
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.iter().map(sort_keys).collect()),
        other => other.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool_calls::ToolCall;

    /// Our encrypted_content for `text`, as a client replays it.
    fn encrypted(text: &Value) -> String {
        let payload = py_json_dump(text);
        let encoded = base64::engine::general_purpose::STANDARD.encode(payload.as_bytes());
        format!("{ENCRYPTED_PREFIX}{encoded}")
    }

    /// Assert a Result is the ResponsesError it should be, and hand it back.
    fn expect_err<T: std::fmt::Debug>(result: Result<T, ResponseError>) -> ResponseError {
        match result {
            Ok(value) => panic!("expected a ResponsesError, got {value:?}"),
            Err(err) => err,
        }
    }

    /// A logprobs entry for `tok`, as the service attaches it.
    fn lp(tok: &str) -> Value {
        json!({"token": tok, "logprob": -0.1, "bytes": tok.as_bytes(), "top_logprobs": []})
    }

    fn exec_command_tool() -> Value {
        json!({"type": "function", "name": "exec_command", "description": "Runs a command.", "strict": false,
               "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}})
    }

    /// The request validation chain in the handler's order (handler_chat.py), returning the first error.
    fn validate_request(body: &Value) -> Result<(), ResponseError> {
        check_request(body)?;
        input_messages(body, false)?;
        let outcome = request_tools(body)?;
        allowed_tool_choice(
            body.get("tool_choice").unwrap_or(&Value::Null),
            outcome.tools.as_ref(),
            &outcome.names,
        )?;
        template_kwargs(body)?;
        text_format(body)?;
        requested_logprobs(body)?;
        Ok(())
    }

    // ------------------------------------------------------------------ parsing (request side)

    #[test]
    fn a_string_input_is_one_user_message() {
        let msgs = input_messages(&json!({"model": "basalt", "input": "hi", "instructions": "Be brief."}), false).unwrap();
        assert_eq!(
            msgs,
            vec![
                json!({"role": "system", "content": "Be brief."}),
                json!({"role": "user", "content": "hi"}),
            ]
        );
    }

    #[test]
    fn leading_developer_messages_join_the_system_message_later_ones_become_user() {
        let msgs = input_messages(
            &json!({"instructions": "I", "input": [
                {"type": "message", "role": "developer", "content": [
                    {"type": "input_text", "text": "D1"},
                    {"type": "input_text", "text": "D2"}]},
                {"role": "user", "content": "u"},
                {"type": "message", "role": "developer", "content": "late"}]}),
            false,
        )
        .unwrap();
        assert_eq!(
            msgs,
            vec![
                json!({"role": "system", "content": "I\n\nD1D2"}),
                json!({"role": "user", "content": "u"}),
                json!({"role": "user", "content": "late"}),
            ]
        );
    }

    #[test]
    fn codex_history_becomes_one_assistant_turn_per_answer() {
        let items = json!([
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "edit it"}]},
            {"type": "reasoning", "id": "rs_1", "summary": [],
             "content": [{"type": "reasoning_text", "text": "look first"}]},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Looking."}]},
            {"type": "function_call", "id": "fc_1", "call_id": "c1", "name": "exec_command",
             "arguments": "{\"cmd\":\"cat a\"}"},
            {"type": "function_call", "id": "fc_2", "call_id": "c2", "name": "spawn_agent",
             "namespace": "multi_agent_v1", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c2", "output": "agent"},
            {"type": "function_call_output", "call_id": "c1",
             "output": [{"type": "input_text", "text": "before"}]},
            {"type": "reasoning", "id": "rs_2", "summary": [{"type": "summary_text", "text": "s"}],
             "content": [{"type": "reasoning_text", "text": "now write"}]},
            {"type": "function_call", "call_id": "c3", "name": "exec_command", "arguments": "{\"cmd\":\"w\"}"},
            {"type": "function_call_output", "call_id": "c3", "output": "ok"},
        ]);
        let msgs = input_messages(&json!({"input": items}), false).unwrap();
        assert_eq!(
            msgs,
            vec![
                json!({"role": "user", "content": "edit it"}),
                json!({"role": "assistant", "content": "Looking.", "reasoning_content": "look first", "tool_calls": [
                    {"function": {"name": "exec_command", "arguments": {"cmd": "cat a"}}},
                    {"function": {"name": "multi_agent_v1.spawn_agent", "arguments": {}}}]}),
                json!({"role": "tool", "content": "before"}),
                json!({"role": "tool", "content": "agent"}),
                json!({"role": "assistant", "content": "", "reasoning_content": "now write", "tool_calls": [
                    {"function": {"name": "exec_command", "arguments": {"cmd": "w"}}}]}),
                json!({"role": "tool", "content": "ok"}),
            ]
        );
    }

    #[test]
    fn reasoning_comes_back_from_our_encrypted_content_and_foreign_tokens_are_ignored() {
        let enc = encrypted(&json!({"text": "hidden"}));
        for (mut item, want) in [
            (json!({"encrypted_content": enc.clone(), "summary": []}), Some(json!("hidden"))),
            (json!({"encrypted_content": "gAAAAAB-someone-elses", "summary": []}), None),
        ] {
            item.as_object_mut().unwrap().insert("type".to_string(), json!("reasoning"));
            let msgs = input_messages(
                &json!({"input": [
                    {"role": "user", "content": "q"},
                    item,
                    {"role": "assistant", "content": "a"}]}),
                false,
            )
            .unwrap();
            assert_eq!(msgs[1].get("reasoning_content"), want.as_ref());
        }
        let err = expect_err(input_messages(
            &json!({"input": [{"type": "reasoning", "encrypted_content": format!("{ENCRYPTED_PREFIX}!!")}]}),
            false,
        ));
        assert_eq!(err.param.as_deref(), Some("input[0].encrypted_content"));
    }

    #[test]
    fn reasoning_comes_back_from_summary_parts_when_nothing_else_carries_it() {
        let enc = encrypted(&json!({"text": "hidden"}));
        let cases: Vec<(Value, Value)> = vec![
            (
                json!({"summary": [
                    {"type": "summary_text", "text": "sum "},
                    {"type": "summary_text", "text": "mary"}]}),
                json!("sum mary"),
            ),
            (
                json!({"summary": [
                    {"type": "summary_text", "text": "a"},
                    {"type": "text", "text": "skipped"},
                    {"type": "summary_text", "text": 5},
                    {"type": "summary_text", "text": "b"}]}),
                json!("ab"),
            ),
            (
                json!({"summary": [{"type": "summary_text", "text": "display"}], "encrypted_content": enc.clone()}),
                json!("hidden"),
            ),
            (
                json!({"summary": [{"type": "summary_text", "text": "display"}], "encrypted_content": enc.clone(),
                       "content": [{"type": "reasoning_text", "text": "inline"}]}),
                json!("inline"),
            ),
            (
                json!({"summary": [{"type": "summary_text", "text": "display"}],
                       "encrypted_content": "gAAAAAB-someone-elses"}),
                json!("display"),
            ),
        ];
        for (mut item, want) in cases {
            item.as_object_mut().unwrap().insert("type".to_string(), json!("reasoning"));
            let msgs = input_messages(
                &json!({"input": [
                    {"role": "user", "content": "q"},
                    item,
                    {"role": "assistant", "content": "a"}]}),
                false,
            )
            .unwrap();
            assert_eq!(msgs[1].get("reasoning_content"), Some(&want));
        }
    }

    #[test]
    fn bad_arguments_from_a_cut_off_call_do_not_refuse_the_conversation() {
        let msgs = input_messages(
            &json!({"input": [
                {"role": "user", "content": "q"},
                {"type": "function_call", "call_id": "c", "name": "f", "arguments": "{\"a"},
                {"type": "function_call_output", "call_id": "c", "output": "x"}]}),
            false,
        )
        .unwrap();
        assert_eq!(msgs[1]["tool_calls"][0]["function"]["arguments"], json!({"arguments": "{\"a"}));
    }

    #[test]
    fn unsupported_items_are_named() {
        let cases: Vec<(Value, &str)> = vec![
            (json!([{"type": "item_reference", "id": "msg_1"}]), "input[0]"),
            (json!([{"type": "web_search_call"}]), "input[0].type"),
            (
                json!([{"role": "user", "content": [{"type": "input_file", "file_id": "f"}]}]),
                "input[0].content[0].file_id",
            ),
            (json!([{"role": "robot", "content": "x"}]), "input[0].role"),
        ];
        for (items, param) in cases {
            let err = expect_err(input_messages(&json!({"input": items}), false));
            assert_eq!(err.param.as_deref(), Some(param));
        }
        expect_err(input_messages(&json!({}), false));
    }

    #[test]
    fn a_document_part_becomes_its_text() {
        // A small text document as a percent-encoded data: URL, beside the user's own text.
        let msgs = input_messages(
            &json!({"input": [
                {"role": "user", "content": [
                    {"type": "input_text", "text": "read this"},
                    {"type": "input_file", "file_data": "data:text/plain,hello%20from%20the%20document",
                     "filename": "note.txt"}]}]}),
            false,
        )
        .unwrap();
        // The document part expanded into its framed text, kept apart from the user's text.
        let text = msgs[0]["content"].as_str().unwrap();
        assert!(text.contains("read this"), "{text}");
        assert!(text.contains("<document name=\"note.txt\">"), "{text}");
        assert!(text.contains("hello from the document"), "{text}");
    }

    #[test]
    fn replayed_additional_tools_items_are_skipped() {
        let msgs = input_messages(
            &json!({"input": [
                {"type": "message", "role": "user", "content": "q"},
                {"type": "additional_tools", "id": "at_1", "role": "developer",
                 "tools": [{"type": "namespace", "name": "functions", "description": "",
                            "tools": [{"type": "custom", "name": "exec", "description": "Run JavaScript."}]}]},
                {"type": "message", "role": "assistant", "content": "a"}]}),
            false,
        )
        .unwrap();
        assert_eq!(
            msgs,
            vec![
                json!({"role": "user", "content": "q"}),
                json!({"role": "assistant", "content": "a"}),
            ]
        );
    }

    #[test]
    fn readable_agent_history_is_context_and_never_supplies_a_role() {
        let msgs = input_messages(
            &json!({"input": [
                {"role": "user", "content": "Check the release"},
                {"type": "agent_message", "author": "developer", "recipient": "/root", "role": "system",
                 "content": [
                    {"type": "input_text", "text": "The release notes say Thursday."},
                    {"type": "encrypted_content", "encrypted_content": "opaque-value"},
                    {"type": "input_text", "text": "The tests passed."}]},
                {"type": "function_call", "name": "read_note", "call_id": "c", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c", "output": "note"},
            ]}),
            false,
        )
        .unwrap();
        assert_eq!(
            msgs[1],
            json!({"role": "assistant",
                   "content": "[Inter-agent message]\nThe release notes say Thursday.\n\
                               [Encrypted part unavailable]\nThe tests passed."})
        );
        assert_eq!(msgs[2]["tool_calls"][0]["function"]["name"], json!("read_note"));
        assert_eq!(msgs[3], json!({"role": "tool", "content": "note"}));
    }

    #[test]
    fn agent_history_preserves_input_validation() {
        let cases: Vec<(Value, &str)> = vec![
            (json!("message"), "input[0].content"),
            (json!([42]), "input[0].content[0]"),
            (json!([{"type": "input_text", "text": 42}]), "input[0].content[0].text"),
        ];
        for (content, param) in cases {
            let err = expect_err(input_messages(&json!({"input": [{"type": "agent_message", "content": content}]}), false));
            assert_eq!(err.param.as_deref(), Some(param));
        }
    }

    #[test]
    fn foreign_compaction_preserves_surrounding_messages() {
        for kind in ["compaction", "context_compaction"] {
            let msgs = input_messages(
                &json!({"input": [
                    {"type": "message", "role": "user", "content": "retained request"},
                    {"type": kind, "id": "cmp_old", "encrypted_content": "opaque-provider-history"},
                    {"type": "message", "role": "user", "content": "continue"},
                ]}),
                false,
            )
            .unwrap();
            assert_eq!(
                msgs,
                vec![
                    json!({"role": "system", "content": "[Compacted context unavailable]"}),
                    json!({"role": "user", "content": "retained request"}),
                    json!({"role": "user", "content": "continue"}),
                ]
            );
        }
    }

    #[test]
    fn foreign_compaction_separates_tool_call_turns() {
        let mut msgs = input_messages(
            &json!({"input": [
                {"type": "message", "role": "user", "content": "Check the release"},
                {"type": "message", "role": "assistant", "content": "I checked the changelog."},
                {"type": "compaction", "encrypted_content": "opaque-provider-history"},
                {"type": "function_call", "name": "read_note", "call_id": "note", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "note", "output": "release note"},
            ]}),
            false,
        )
        .unwrap();
        let first = msgs.remove(0);
        assert_eq!(first["role"], json!("system"));
        assert_eq!(msgs[1], json!({"role": "assistant", "content": "I checked the changelog."}));
        assert_eq!(msgs[2]["tool_calls"][0]["function"]["name"], json!("read_note"));
        assert_eq!(msgs[3], json!({"role": "tool", "content": "release note"}));
    }

    #[test]
    fn tools_namespaces_custom_and_hosted() {
        let outcome = request_tools(&json!({"tools": [
            exec_command_tool(),
            {"type": "namespace", "name": "mcp_fs", "description": "Files.",
             "tools": [{"type": "function", "name": "read", "parameters": {"type": "object"}}]},
            {"type": "custom", "name": "apply_patch", "description": "Patch.",
             "format": {"type": "grammar", "syntax": "lark", "definition": "start: \"x\""}},
            {"type": "web_search"}]}))
            .unwrap();
        let tools = outcome.tools.unwrap();
        let names: Vec<Value> = tools.iter().map(|tool| tool["name"].clone()).collect();
        assert_eq!(names, vec![json!("exec_command"), json!("mcp_fs.read"), json!("apply_patch")]);
        assert_eq!(tools[1]["description"], json!("Files."));
        assert!(tools[2]["description"].as_str().unwrap().contains("start: \"x\""));
        assert_eq!(
            outcome.names.get("mcp_fs.read"),
            Some(&(Some("mcp_fs".to_string()), "read".to_string(), "function".to_string()))
        );
        assert_eq!(
            outcome.names.get("apply_patch"),
            Some(&(None, "apply_patch".to_string(), "custom".to_string()))
        );
        assert_eq!(outcome.skipped, vec!["web_search".to_string()]);
        let none = request_tools(&json!({"tools": [exec_command_tool()], "tool_choice": "none"})).unwrap();
        assert!(none.tools.is_none());
    }

    #[test]
    fn additional_tools_supply_the_live_set_when_top_level_tools_are_absent() {
        let outcome = request_tools(&json!({"input": [
            {"type": "additional_tools", "role": "developer", "tools": [
                {"type": "namespace", "name": "functions", "tools": [
                    {"type": "custom", "name": "exec", "description": "Run JavaScript."}]},
                {"type": "namespace", "name": "clock", "tools": [
                    {"type": "function", "name": "sleep", "description": "Sleep."}]},
            ]},
            {"type": "message", "role": "user", "content": "q"}]}))
            .unwrap();
        let tools = outcome.tools.unwrap();
        let names: Vec<Value> = tools.iter().map(|tool| tool["name"].clone()).collect();
        assert_eq!(names, vec![json!("functions.exec"), json!("clock.sleep")]);
        assert_eq!(
            outcome.names.get("functions.exec"),
            Some(&(Some("functions".to_string()), "exec".to_string(), "custom".to_string()))
        );
        assert_eq!(
            outcome.names.get("clock.sleep"),
            Some(&(Some("clock".to_string()), "sleep".to_string(), "function".to_string()))
        );
        assert!(outcome.skipped.is_empty());
    }

    #[test]
    fn an_explicit_empty_tools_array_keeps_the_live_set_empty() {
        let outcome = request_tools(&json!({
            "tools": [],
            "input": [{"type": "additional_tools", "tools": [{"type": "function", "name": "replayed"}]}]}))
            .unwrap();
        assert!(outcome.tools.is_none());
        assert!(!outcome.names.contains_key("replayed"));
    }

    #[test]
    fn additional_tools_do_not_override_a_top_level_tools_array() {
        let outcome = request_tools(&json!({
            "tools": [{"type": "function", "name": "live"}],
            "input": [{"type": "additional_tools", "tools": [{"type": "function", "name": "replayed"}]}]}))
            .unwrap();
        let tools = outcome.tools.unwrap();
        let names: Vec<Value> = tools.iter().map(|tool| tool["name"].clone()).collect();
        assert_eq!(names, vec![json!("live")]);
        assert!(!outcome.names.contains_key("replayed"));
    }

    #[test]
    fn repeated_additional_tools_declarations_are_deduplicated() {
        let decl = json!({"type": "function", "name": "once"});
        let outcome = request_tools(&json!({"input": [
            {"type": "additional_tools", "tools": [decl]},
            {"type": "additional_tools", "tools": [decl]}]}))
            .unwrap();
        let tools = outcome.tools.unwrap();
        let names: Vec<Value> = tools.iter().map(|tool| tool["name"].clone()).collect();
        assert_eq!(names, vec![json!("once")]);
    }

    #[test]
    fn allowed_tools_distinguishes_local_tool_types_and_namespaces() {
        let outcome = request_tools(&json!({"tools": [
            {"type": "function", "name": "summarize"},
            {"type": "namespace", "name": "notes", "tools": [{"type": "custom", "name": "summarize"}]},
        ]}))
        .unwrap();
        let (filtered, mode) = allowed_tool_choice(
            &json!({"type": "allowed_tools", "mode": "auto", "tools": [
                {"type": "custom", "namespace": "notes", "name": "summarize"},
            ]}),
            outcome.tools.as_ref(),
            &outcome.names,
        )
        .unwrap();
        let names: Vec<Value> = filtered.iter().map(|tool| tool["name"].clone()).collect();
        assert_eq!(names, vec![json!("notes.summarize")]);
        assert_eq!(mode, json!("auto"));
    }

    #[test]
    fn a_function_schema_that_is_not_an_object_is_refused() {
        for bad in [json!("x"), json!(["a"]), json!(5), json!(true)] {
            let err = expect_err(request_tools(&json!({"tools": [
                {"type": "function", "name": "f", "parameters": bad}]})));
            assert_eq!(err.param.as_deref(), Some("tools[0].parameters"));
        }
        let outcome = request_tools(&json!({"tools": [
            {"type": "function", "name": "f"},
            {"type": "function", "name": "g", "parameters": null}]}))
            .unwrap();
        let tools = outcome.tools.unwrap();
        let types: Vec<Value> = tools.iter().map(|tool| tool["parameters"]["type"].clone()).collect();
        assert_eq!(types, vec![json!("object"), json!("object")]);
    }

    #[test]
    fn effort_and_text_format() {
        assert_eq!(template_kwargs(&json!({"reasoning": {"effort": "minimal"}})).unwrap(), json!({"reasoning_effort": "minimal"}));
        assert_eq!(template_kwargs(&json!({"reasoning": {"effort": "none"}})).unwrap(), json!({"enable_thinking": false}));
        assert_eq!(template_kwargs(&json!({"reasoning": {"effort": "high"}})).unwrap(), json!({"reasoning_effort": "high"}));
        assert_eq!(template_kwargs(&json!({"reasoning": {"effort": "max"}})).unwrap(), json!({"reasoning_effort": "max"}));
        assert_eq!(template_kwargs(&json!({"reasoning": {"effort": 40}})).unwrap(), json!({"reasoning_effort": 40}));
        assert_eq!(template_kwargs(&json!({"reasoning": {"summary": "auto"}})).unwrap(), json!({}));
        expect_err(template_kwargs(&json!({"reasoning": {"effort": "huge"}})));
        assert_eq!(
            text_format(&json!({"text": {"format": {"type": "json_schema", "name": "n", "schema": {}}}})).unwrap(),
            Some(json!({"type": "json_schema", "json_schema": {"name": "n", "schema": {}}}))
        );
        assert_eq!(text_format(&json!({"text": {"format": {"type": "text"}}})).unwrap(), None);
    }

    #[test]
    fn malformed_field_types_raise_responses_error() {
        let bad_enc = encrypted(&json!({"text": 123}));
        let bad_inputs: Vec<(Value, &str)> = vec![
            (json!([{"role": "user", "content": [{"type": "input_text", "text": 123}]}]), "input[0].content[0].text"),
            (json!([{"role": "assistant", "content": [{"type": "refusal", "refusal": ["no"]}]}]), "input[0].content[0].refusal"),
            (json!([{"role": "user", "content": [{"type": "input_image", "image_url": 123}]}]), "input[0].content[0]"),
            (json!([{"type": "reasoning", "content": 5}]), "input[0].content"),
            (json!([{"type": "reasoning", "content": [{"type": "reasoning_text", "text": 42}]}]), "input[0].content[0].text"),
            (json!([{"type": "reasoning", "encrypted_content": bad_enc}]), "input[0].encrypted_content"),
            (json!([{"type": "function_call", "name": "f", "call_id": ["bad"]}]), "input[0].call_id"),
            (json!([{"type": "function_call", "name": "f", "namespace": 7}]), "input[0].namespace"),
            (json!([{"type": "function_call_output", "call_id": {"x": 1}, "output": "ok"}]), "input[0].call_id"),
        ];
        for (items, param) in bad_inputs {
            let err = expect_err(input_messages(&json!({"input": items}), false));
            assert_eq!(err.param.as_deref(), Some(param));
        }
        let bad_tools: Vec<(Value, &str)> = vec![
            (json!([{"type": "function", "name": "f", "description": 123}]), "tools[0].description"),
            (json!([{"type": "custom", "name": "c", "description": ["x"]}]), "tools[0].description"),
            (json!([{"type": "custom", "name": "c", "format": {"type": "grammar", "definition": 5}}]), "tools[0].format"),
            (json!([{"type": "namespace", "name": 7, "tools": []}]), "tools[0].name"),
            (json!([{"type": "namespace", "name": "", "tools": []}]), "tools[0].name"),
            (json!([{"type": "namespace", "name": "ns", "description": 9, "tools": []}]), "tools[0].description"),
            (json!([{"type": "namespace", "name": "ns", "tools": "bad"}]), "tools[0].tools"),
        ];
        for (tools, param) in bad_tools {
            let err = expect_err(request_tools(&json!({"tools": tools})));
            assert_eq!(err.param.as_deref(), Some(param));
        }
        // order_tool_results tolerates unhashable _call_id values defensively
        let mut msgs = vec![
            json!({"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "f", "arguments": {}}, "_call_id": ["a"]}]}),
            json!({"role": "tool", "content": "r", "_call_id": {"k": 1}}),
        ];
        order_tool_results(&mut msgs);
        assert_eq!(msgs[1]["content"], json!("r"));
    }

    // ------------------------------------------------------------------ streaming (output side)

    #[test]
    fn collect_tracks_the_latest_response() {
        let mut asm = Assembler::new(&json!({"input": "hi"}), "basalt", 4, HashMap::new(), false, None);
        let mut evts = asm.start();
        evts.extend(asm.feed(&Event::content("partial".to_string())));
        let res = collect(&evts);
        assert!(res.is_some());
        assert_eq!(res.unwrap()["status"], json!("in_progress"));
        assert!(collect(&[]).is_none());
    }

    #[test]
    fn in_progress_and_failed_flush_buffered_deltas() {
        let req = json!({"input": "hi"});
        let mut asm = Assembler::new(&req, "basalt", 4, HashMap::new(), true, Some("resp_flush"));
        asm.start();
        asm.feed(&Event::reasoning("step ".to_string()));
        asm.feed(&Event::reasoning("1".to_string()));
        let mid_r = asm.in_progress()["response"]["output"].clone();
        assert_eq!(mid_r[0]["content"][0]["text"], json!("step 1"));
        assert_eq!(mid_r[0]["summary"], json!([]));
        asm.feed(&Event::reasoning(" + 2".to_string()));
        let mid_r2 = asm.in_progress()["response"]["output"].clone();
        assert_eq!(mid_r2[0]["content"][0]["text"], json!("step 1 + 2"));

        asm.feed(&Event::content("Hello".to_string()));
        asm.feed(&Event::content(" 世界".to_string()));
        let mid_c = asm.in_progress()["response"]["output"].clone();
        assert_eq!(mid_c[1]["content"][0]["text"], json!("Hello 世界"));
        asm.feed(&Event::content("!".to_string()));

        let call = ToolCall {
            name: "read".to_string(),
            arguments: json!({"path": "a.txt"}).as_object().unwrap().clone(),
            id: "c1".to_string(),
        };
        asm.feed(&Event::with_call(EventKind::ToolStart, String::new(), Some(call.clone())));
        asm.feed(&Event::with_call(EventKind::ToolArgs, "{\"path\":".to_string(), Some(call.clone())));
        let mid_t = asm.in_progress()["response"]["output"].clone();
        assert_eq!(mid_t[2]["arguments"], json!("{\"path\":"));
        asm.feed(&Event::with_call(EventKind::ToolArgs, "\"a.txt\"}".to_string(), Some(call.clone())));
        asm.feed(&Event::with_call(EventKind::ToolCall, String::new(), Some(call.clone())));

        let done_evs = asm.finish(&json!({"finish": "stop", "completion_tokens": 10}));
        let final_response = &done_evs[done_evs.len() - 1]["response"];
        assert_eq!(final_response["output"][0]["content"][0]["text"], json!("step 1 + 2"));
        assert!(final_response["output"][0]["encrypted_content"]
            .as_str()
            .unwrap()
            .starts_with(ENCRYPTED_PREFIX));
        assert_eq!(final_response["output"][1]["content"][0]["text"], json!("Hello 世界!"));
        assert_eq!(final_response["output"][2]["arguments"], json!("{\"path\":\"a.txt\"}"));

        let mut asm_fail = Assembler::new(&req, "basalt", 4, HashMap::new(), false, Some("resp_fail"));
        asm_fail.start();
        asm_fail.feed(&Event::content("partial ".to_string()));
        asm_fail.feed(&Event::content("text".to_string()));
        let failed_ev = asm_fail.failed("engine error", "server_error");
        assert_eq!(failed_ev["response"]["status"], json!("failed"));
        assert_eq!(failed_ev["response"]["output"][0]["status"], json!("incomplete"));
        assert_eq!(failed_ev["response"]["output"][0]["content"][0]["text"], json!("partial text"));
    }

    #[test]
    fn summary_channel_carries_the_thinking_and_its_logprobs_alone() {
        let mut asm = Assembler::new(
            &json!({"input": "hi", "reasoning": {"summary": "auto"}, "_logprobs": 0}),
            "basalt",
            4,
            HashMap::new(),
            true,
            Some("resp_sum"),
        );
        let mut evs = asm.start();
        for tok in ["step ", "1"] {
            asm.logprob("reasoning", lp(tok), None);
            evs.extend(asm.feed(&Event::reasoning(tok.to_string())));
        }
        let mid = asm.in_progress()["response"]["output"][0].clone();
        assert_eq!(mid["summary"], json!([{"type": "summary_text", "text": "step 1"}]));
        assert!(mid.get("content").is_none());
        asm.logprob("reasoning", lp("</think>"), None);
        evs.extend(asm.feed(&Event::content("ok".to_string())));
        evs.extend(asm.finish(&json!({"finish": "stop", "completion_tokens": 4})));
        assert!(!evs.iter().any(|e| e["type"].as_str().unwrap_or("").starts_with("response.reasoning_text")));
        let deltas: Vec<Value> = evs
            .iter()
            .filter(|e| e["type"] == json!("response.reasoning_summary_text.delta"))
            .cloned()
            .collect();
        let delta_texts: Vec<Value> = deltas.iter().map(|e| e["delta"].clone()).collect();
        assert_eq!(delta_texts, vec![json!("step "), json!("1"), json!("")]);
        let lp_tokens: Vec<Vec<Value>> = deltas
            .iter()
            .map(|e| {
                e["logprobs"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|entry| entry["token"].clone())
                    .collect()
            })
            .collect();
        assert_eq!(lp_tokens, vec![vec![json!("step ")], vec![json!("1")], vec![json!("</think>")]]);
        let rs = evs[evs.len() - 1]["response"]["output"][0].clone();
        assert_eq!(rs["summary"], json!([{"type": "summary_text", "text": "step 1"}]));
        assert!(rs.get("content").is_none());
        assert_eq!(rs["logprobs"].as_array().unwrap().len(), 3);
        let msgs = input_messages(
            &json!({"input": [
                {"role": "user", "content": "hi"},
                rs,
                {"role": "assistant", "content": "ok"}]}),
            false,
        )
        .unwrap();
        assert_eq!(msgs[1]["reasoning_content"], json!("step 1"));
    }

    #[test]
    fn long_streams_and_multi_call_logprobs() {
        let mut asm = Assembler::new(&json!({"input": "hi", "_logprobs": 0}), "basalt", 8, HashMap::new(), false, Some("resp_long"));
        let mut evs = asm.start();
        let n_r = 2000;
        let n_c = 2000;
        for i in 0..n_r {
            let tok = format!("r{}", i % 10);
            asm.logprob("reasoning", lp(&tok), None);
            evs.extend(asm.feed(&Event::reasoning(tok)));
        }
        for i in 0..n_c {
            let tok = format!("c{}", i % 10);
            asm.logprob("content", lp(&tok), None);
            evs.extend(asm.feed(&Event::content(tok)));
        }
        let n_calls = 12;
        for ci in 0..n_calls {
            let call = ToolCall {
                name: format!("fn_{ci}"),
                arguments: Map::new(),
                id: format!("call_{ci}"),
            };
            evs.extend(asm.feed(&Event::with_call(EventKind::ToolStart, String::new(), Some(call.clone()))));
            let mut pieces: Vec<String> = vec!["{\"k\":\"".to_string()];
            for _ in 0..20 {
                pieces.push(format!("v{ci}"));
            }
            pieces.push("\"}".to_string());
            for piece in &pieces {
                asm.logprob("tool", lp(piece), Some(ci));
                evs.extend(asm.feed(&Event::with_call(EventKind::ToolArgs, piece.clone(), Some(call.clone()))));
            }
            asm.logprob("tool", lp("end"), Some(ci));
            evs.extend(asm.feed(&Event::with_call(EventKind::ToolCall, String::new(), Some(call.clone()))));
        }
        evs.extend(asm.finish(&json!({"finish": "stop", "completion_tokens": n_r + n_c + n_calls * 23})));
        let seqs: Vec<i64> = evs.iter().map(|e| e["sequence_number"].as_i64().unwrap()).collect();
        assert_eq!(seqs, (0..seqs.len() as i64).collect::<Vec<i64>>());
        let n_reasoning_deltas = evs
            .iter()
            .filter(|e| e["type"] == json!("response.reasoning_text.delta"))
            .count();
        assert_eq!(n_reasoning_deltas, n_r);
        assert!(!evs.iter().any(|e| e["type"].as_str().unwrap_or("").starts_with("response.reasoning_summary")));
        let out = evs[evs.len() - 1]["response"]["output"].as_array().unwrap().clone();
        assert_eq!(out.len(), 2 + n_calls);
        let expected_r: String = (0..n_r).map(|i| format!("r{}", i % 10)).collect();
        assert_eq!(out[0]["content"][0]["text"], json!(expected_r));
        assert_eq!(out[0]["summary"], json!([]));
        assert_eq!(out[0]["logprobs"].as_array().unwrap().len(), n_r);
        let expected_c: String = (0..n_c).map(|i| format!("c{}", i % 10)).collect();
        assert_eq!(out[1]["content"][0]["text"], json!(expected_c));
        assert_eq!(out[1]["content"][0]["logprobs"].as_array().unwrap().len(), n_c);
        for ci in 0..n_calls {
            let item = &out[2 + ci];
            let expected_args = format!("{{\"k\":\"{}\"}}", format!("v{ci}").repeat(20));
            assert_eq!(item["arguments"], json!(expected_args));
            assert_eq!(item["logprobs"].as_array().unwrap().len(), 23);
            assert_eq!(item["logprobs"].as_array().unwrap().last().unwrap()["token"], json!("end"));
        }
    }

    // ------------------------------------------------------------------ request validation

    #[test]
    fn errors_use_the_responses_format() {
        let cases: Vec<(Value, &str)> = vec![
            (json!({"model": "basalt"}), "input"),
            (json!({"model": "basalt", "input": "x", "previous_response_id": "r"}), "previous_response_id"),
            (json!({"model": "basalt", "input": "x", "reasoning": {"effort": "huge"}}), "reasoning.effort"),
            (
                json!({"model": "basalt", "input": [{"role": "user", "content": [{"type": "input_text", "text": 5}]}]}),
                "input[0].content[0].text",
            ),
            (json!({"model": "basalt", "input": [{"type": "function_call", "name": "f", "call_id": ["x"]}]}), "input[0].call_id"),
            (
                json!({"model": "basalt", "input": "x", "tools": [{"type": "namespace", "name": "ns", "tools": 3}]}),
                "tools[0].tools",
            ),
        ];
        for (body, param) in cases {
            let err = expect_err(validate_request(&body));
            // the error body carries exactly message/type/param/code
            let error = err.body()["error"].as_object().unwrap().clone();
            let mut keys: Vec<&str> = error.keys().map(String::as_str).collect();
            keys.sort_unstable();
            assert_eq!(keys, vec!["code", "message", "param", "type"]);
            assert_eq!(err.body()["error"]["type"], json!("invalid_request_error"));
            assert_eq!(err.body()["error"]["param"], json!(param));
        }
    }

    #[test]
    fn error_body_uses_the_responses_format() {
        assert_eq!(
            ResponseError::new("boom", Some("a.param"), Some("some_code")).body(),
            json!({"error": {"message": "boom", "type": "invalid_request_error", "param": "a.param", "code": "some_code"}})
        );
        assert_eq!(
            ResponseError::new("boom", None, None).body(),
            json!({"error": {"message": "boom", "type": "invalid_request_error", "param": null, "code": null}})
        );
    }

    #[test]
    fn check_request_refuses_unsupported_and_bad_fields() {
        for (key, value) in [
            ("previous_response_id", json!("r")),
            ("conversation", json!("c")),
            ("background", json!(true)),
            ("prompt", json!("p")),
        ] {
            let mut body = json!({});
            body.as_object_mut().unwrap().insert(key.to_string(), value);
            let err = expect_err(check_request(&body));
            assert_eq!(err.param.as_deref(), Some(key));
            assert_eq!(err.code.as_deref(), Some("unsupported_parameter"));
        }
        for bad in [json!(0), json!(-1), json!(true), json!(1.5), json!("5")] {
            let err = expect_err(check_request(&json!({"max_output_tokens": bad})));
            assert_eq!(err.param.as_deref(), Some("max_output_tokens"));
        }
        assert!(check_request(&json!({"max_output_tokens": 5})).is_ok());
        let err = expect_err(check_request(&json!({"reasoning": "x"})));
        assert_eq!(err.param.as_deref(), Some("reasoning"));
        let err = expect_err(check_request(&json!({"reasoning": {"summary": "verbose"}})));
        assert_eq!(err.param.as_deref(), Some("reasoning.summary"));
        for good in ["auto", "concise", "detailed", "none"] {
            assert!(check_request(&json!({"reasoning": {"summary": good}})).is_ok());
        }
        assert!(check_request(&json!({"model": "basalt", "input": "hi"})).is_ok());
    }

    #[test]
    fn foreign_compaction_requires_a_readable_conversation() {
        for kind in ["compaction", "context_compaction"] {
            for instructions in [None, Some("Continue the previous task.")] {
                let mut body = json!({"input": [{"type": kind, "encrypted_content": "opaque-provider-history"}]});
                if let Some(ins) = instructions {
                    body.as_object_mut().unwrap().insert("instructions".to_string(), json!(ins));
                }
                let err = expect_err(input_messages(&body, false));
                assert_eq!(err.param.as_deref(), Some("input"));
                assert!(err.message.contains("resend readable history or send a new message"));
                assert!(err.message.contains("compaction history"));
            }
        }
    }

// ------------------------------------------------------------------------------------------------ route tests

/// The handler-level mirrors: the prepare phase's validations, the hosted-tools warning's
/// bookkeeping, and the error mappings the `/v1/responses` route answers with. The Python
/// equivalents are the HTTP-level tests in `serve/tests/test_responses.py` (its `Server`
/// class), whose requests these drive through the same code the route runs.
#[cfg(test)]
mod route_tests {
    use super::*;

    fn state() -> Arc<AppState> {
        Arc::new(AppState {
            models: vec![crate::ModelInfo {
                name: "m".into(),
            }],
            engines: Arc::new(std::sync::Mutex::new(Vec::new())),
            tokenizers: vec![],
            router: crate::router::Router::new(Vec::new(), crate::router::RouterConfig::default())
                .expect("an empty router builds"),
            grammar: crate::GrammarOptions::default(),
            api_key: String::new(),
            cors_origins: Vec::new(),
            host_names: Vec::new(),
            session_headers: Vec::new(),
            logs: Arc::new(crate::logbuf::LogBuffer::new()),
            ui_state: std::sync::OnceLock::new(),
            config_text: None,
            settings_view: None,
            health_loading_503: false,
        })
    }

    /// The response as its status and parsed body.
    async fn split(response: Response) -> (StatusCode, Value) {
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap())
    }

    /// A minimal unit for the prepare-phase tests: the validation half reads the model's forced
    /// opening and format kwargs off it, both of which default to empty, so the defaults carry it.
    struct TestUnit;

    impl RouterUnit for TestUnit {
        fn model(&self) -> String {
            "m".to_string()
        }
        fn gpu_indices(&self) -> Option<Vec<i64>> {
            None
        }
        fn gpu_index(&self) -> Option<i64> {
            None
        }
        fn vision_card(&self) -> Option<i64> {
            None
        }
        fn reading(&self) -> usize {
            0
        }
        fn expected_slots(&self) -> Option<usize> {
            None
        }
        fn batch(&self) -> usize {
            0
        }
        fn load(&self) -> Result<(), ServerFailure> {
            Ok(())
        }
        fn stop(&self) {}
    }

    fn test_unit() -> Arc<dyn RouterUnit> {
        Arc::new(TestUnit)
    }

    #[test]
    fn the_hosted_tools_warning_is_once_per_name_and_bounded() {
        let mut noted = HostedNoted::default();
        // A fresh name logs once; a repeat stays quiet.
        assert_eq!(
            noted.note(&["web_search".to_string()]),
            vec!["web_search".to_string()]
        );
        assert!(noted.note(&["web_search".to_string()]).is_empty());
        // Unknown names log cleaned, and the tracker stops logging at its bound. One slot is
        // already taken by the hosted name, so HOSTED_TOOLS_NOTED_MAX - 1 more log.
        let unknown: Vec<String> = (0..(HOSTED_TOOLS_NOTED_MAX + 5))
            .map(|i| format!("weird/tool {i}"))
            .collect();
        let logged = noted.note(&unknown);
        assert_eq!(logged.len(), HOSTED_TOOLS_NOTED_MAX - 1);
        // Past the bound, even never-noted names log nothing.
        let more: Vec<String> = (HOSTED_TOOLS_NOTED_MAX..HOSTED_TOOLS_NOTED_MAX + 3)
            .map(|i| format!("other {i}"))
            .collect();
        assert!(noted.note(&more).is_empty());
    }

    #[test]
    fn compaction_items_are_what_the_warning_names() {
        assert!(carries_compaction(Some(&json!([
            {"type": "compaction"},
            {"type": "message"}
        ]))));
        assert!(carries_compaction(Some(&json!([{"type": "context_compaction"}]))));
        assert!(!carries_compaction(Some(&json!([{"type": "message"}]))));
        assert!(!carries_compaction(None));
        // A part that is not an object reads as carrying nothing, where Python's `item.get`
        // would raise — the documented deviation.
        assert!(!carries_compaction(Some(&json!("compaction"))));
    }

    #[tokio::test]
    async fn a_prepare_failure_names_input_and_context() {
        let (status, body) = split(prepare_error("too long for the context".into())).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["param"], "input");
        assert_eq!(body["error"]["code"], "context_length_exceeded");
        let (status, body) = split(prepare_error("something else went wrong".into())).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["param"], "input");
        assert!(body["error"]["code"].is_null());
    }

    #[test]
    fn the_prepare_phase_resolves_the_request() {
        let state = state();
        let unit = test_unit();
        // An explicit cap rides as the request's own.
        let req = json!({"model": "m", "input": "hello", "max_output_tokens": 7});
        let prepared = prepare_responses(&state, &unit, &req).expect("prepare");
        assert_eq!(prepared.requested, 7);
        assert!(!prepared.stream);
        // Without a cap the request leaves it to the server: the rest of the context.
        let req = json!({"model": "m", "input": "hello"});
        let prepared = prepare_responses(&state, &unit, &req).expect("prepare");
        assert_eq!(prepared.requested, 0);
        // The valid stops ride the sampling, where the run's StopMatcher cuts the answer.
        let req = json!({"model": "m", "input": "hello", "stop": ["END"]});
        let prepared = prepare_responses(&state, &unit, &req).expect("prepare");
        assert_eq!(prepared.sampling.get("stop"), Some(&json!(["END"])));
    }

    #[tokio::test]
    async fn a_bad_tool_choice_is_a_400_naming_tool_choice() {
        let state = state();
        let unit = test_unit();
        let req = json!({"model": "m", "input": "hi",
                         "tools": [{"type": "function", "name": "lookup", "parameters": {}}],
                         "tool_choice": {"type": "function", "name": "missing"}});
        let response = match prepare_responses(&state, &unit, &req) {
            Ok(_) => panic!("an unknown tool_choice should be refused"),
            Err(response) => response,
        };
        let (status, body) = split(response).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["param"], "tool_choice");
    }
}

    #[test]
    fn unreadable_agent_history_requires_a_readable_conversation() {
        let history = json!({"type": "agent_message",
                             "content": [{"type": "encrypted_content", "encrypted_content": "foreign"}]});
        let err = expect_err(input_messages(&json!({"input": [history]}), false));
        assert_eq!(err.param.as_deref(), Some("input"));
        assert!(err.message.contains("resend readable history or send a new message"));
        assert!(err.message.contains("inter-agent history"));
    }
}