//! The pure half of `serve/handler_pages.py` — the console's own routes: the control-body limit, the
//! model-lookup 404 shapes, the `/api/logs` window query and the control routes' Content-Length gate.
//!
//! The coupled half — the `PageRoutes` methods that read the Router and the `shared` carrier
//! (`_props`, `_logs`'s `shared.logs.since`, `_salty`/`_salty_change`/`_config_text` over the config
//! editor, `_control_body`'s body read, `_sse`) — lands with the Router in `AppState`; this module
//! carries the decisions those handlers make, so they are written once and tested here.
//!
//! Staged with `#![allow(dead_code)]`: the routes that consume these are the coupled dispatch.
#![allow(dead_code)] // staged: the coupled dispatch (Router in AppState) consumes these

use serde_json::{json, Value};

use crate::service_core::{LOG_FIRST_LINES, LOG_MAX_LINES};

/// The body limit for the control routes (/load, /unload, /api/pricing, ...), in bytes.
/// Python's `CONTROL_BODY_MAX = 64 << 10`.
pub const CONTROL_BODY_MAX: i64 = 64 << 10;

/// What this server offers beyond the OpenAI, Anthropic and llama.cpp APIs, listed under /props
/// "basalt". Python's `CAPABILITIES`.
pub const CAPABILITIES: [&str; 3] = ["answer_now", "logprobs", "documents"];

/// The 404 body for a model name that serves nothing, or no name where several models are
/// configured, in the shape of the API called. Python's `_unknown_model`.
///
/// A request naming no model (`None`) reaches this only through `Router.service_for`. The Anthropic
/// family (/v1/messages, /v1/messages/count_tokens) answers in its own error shape; every other API
/// answers through [`crate::responses::error_body`].
pub fn unknown_model_body(path: &str, name: Option<&str>) -> Value {
    let anthropic = path.starts_with("/v1/messages");
    let text = match name {
        None if anthropic => "model: required".to_string(),
        None => "model is required".to_string(),
        Some(name) if anthropic => format!("model: {name}"),
        Some(name) => format!("The model '{name}' does not exist"),
    };
    if anthropic {
        json!({"type": "error", "error": {"type": "not_found_error", "message": text}})
    } else {
        crate::responses::error_body(&text, "invalid_request_error", Some("model"), Some("model_not_found"))
    }
}

/// OpenAI's model retrieve (GET /v1/models/{id}) for a name with no row: OpenAI's 404, whose `param`
/// is `null` (unlike [`unknown_model_body`]'s, which names "model"). Python's `_one_model`.
pub fn model_row_missing(name: &str) -> Value {
    json!({"error": {"type": "invalid_request_error", "param": null,
                     "message": format!("The model '{name}' does not exist"),
                     "code": "model_not_found"}})
}

/// GET /api/logs' window query: the newest lines after `after` and the newest id. Python's `_logs`.
///
/// `after` is `None` when the query names none or names one that is not a number (Python's `number`
/// falls back to its `None` default); a negative one is clamped to 0. `limit` defaults to
/// [`LOG_FIRST_LINES`] with no `after` and [`LOG_MAX_LINES`] with one, is clamped to 0..=500. The
/// caller reads the window as `logs.since(after.unwrap_or(0), limit)`, mirroring `after or 0`.
pub fn log_window(query: Option<&str>) -> (Option<i64>, i64) {
    let after = crate::handler_routes::first_query_param(query, "after")
        .and_then(|value| crate::flags::py_int(&value))
        .map(|value| value.max(0));
    let limit_default = if after.is_none() { LOG_FIRST_LINES } else { LOG_MAX_LINES } as i64;
    let limit = crate::handler_routes::first_query_param(query, "limit")
        .and_then(|value| crate::flags::py_int(&value))
        .map(|value| value.max(0))
        .unwrap_or(limit_default)
        .min(LOG_MAX_LINES as i64);
    (after, limit)
}

/// Split a query string into (key, first value) pairs the way Python's
/// `parse_qs(..., keep_blank_values=True)` does: split on `&`, each pair on its first `=`, a key with
/// no `=` reads as an empty value, and a repeated key keeps only its first value. Unlike
/// [`crate::handler_routes::first_query_param`] these keep blank values, so `?after=` is distinguishable
/// from no `after` at all. Percent-decoding is left to the caller: the values here are ids, a limit and
/// an instance tag, none of which the web console percent-encodes.
fn query_pairs(query: &str) -> Vec<(String, String)> {
    let mut pairs: Vec<(String, String)> = Vec::new();
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (key, value) = match pair.split_once('=') {
            Some((key, value)) => (key.to_string(), value.to_string()),
            None => (pair.to_string(), String::new()),
        };
        if !pairs.iter().any(|(seen, _)| seen == &key) {
            pairs.push((key, value));
        }
    }
    pairs
}

/// logs.py's `stream_logs` query, strictly: `after` an optional non-negative id, `limit` 1..=500
/// (defaulting to [`LOG_FIRST_LINES`] with no `after`, else [`LOG_MAX_LINES`]), and `instance` an
/// optional tag. Where [`log_window`] repairs a bad query, this refuses it — a blank or unparseable
/// `after`/`limit` is an `Err` carrying the 400's message, because `parse_qs(keep_blank_values=True)`
/// turns `?after=` into an empty string that `int()` rejects.
pub fn log_stream_query(
    query: Option<&str>,
) -> Result<(Option<i64>, i64, Option<String>), &'static str> {
    const MESSAGE: &str = "after must be non-negative; limit must be 1..500";
    let mut after_text: Option<String> = None;
    let mut limit_text: Option<String> = None;
    let mut instance: Option<String> = None;
    for (key, value) in query_pairs(query.unwrap_or("")) {
        match key.as_str() {
            "after" if after_text.is_none() => after_text = Some(value),
            "limit" if limit_text.is_none() => limit_text = Some(value),
            "instance" if instance.is_none() => instance = Some(value),
            _ => {}
        }
    }
    let after = match after_text.as_deref() {
        Some(text) => Some(crate::flags::py_int(text).ok_or(MESSAGE)?),
        None => None,
    };
    let default = if after.is_none() { LOG_FIRST_LINES } else { LOG_MAX_LINES } as i64;
    let default_text = default.to_string();
    let limit = crate::flags::py_int(limit_text.as_deref().unwrap_or(default_text.as_str())).ok_or(MESSAGE)?;
    if after.map_or(false, |value| value < 0) || !(1..=(LOG_MAX_LINES as i64)).contains(&limit) {
        return Err(MESSAGE);
    }
    Ok((after, limit, instance))
}

/// Why a control request's Content-Length was refused. Python's `_control_body` answers the first
/// with 400 and the second with 413.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlBodyError {
    /// The header is not a number.
    Invalid,
    /// The body is outside 0..=`CONTROL_BODY_MAX`.
    TooLarge,
}

/// The control routes' Content-Length gate, before the body is read. Python's `_control_body`.
///
/// An absent header reads as 0 (Python's `self.headers.get("Content-Length", "0")`). A header that
/// is not a number (Python's `int` raising `ValueError`) is [`ControlBodyError::Invalid`]; one
/// outside 0..=`CONTROL_BODY_MAX`, negatives included, is [`ControlBodyError::TooLarge`]. The
/// chunked case skips this gate entirely and is the caller's concern.
pub fn control_body_length(content_length: Option<&str>) -> Result<i64, ControlBodyError> {
    let length = crate::flags::py_int(content_length.unwrap_or("0")).ok_or(ControlBodyError::Invalid)?;
    if !(0..=CONTROL_BODY_MAX).contains(&length) {
        return Err(ControlBodyError::TooLarge);
    }
    Ok(length)
}

#[cfg(test)]
#[path = "../test/test_handler_pages.rs"]
mod tests;
