//! The raw token routes: `/tokenize`, `/detokenize` and `/api/extra/tokencount` (llama.cpp's token
//! endpoints), `/apply-template` and `/v1/messages/count_tokens`. The Rust counterpart of the token
//! half of `serve/handler_raw.py`'s `RawRoutes` and handler.py's inline tokencount branch.
//!
//! This module carries the pure tokenizer calls over the model's tokenizer, the token counts,
//! `/apply-template` (which renders through the service the Router drives), `/v1/completions`, and
//! the KoboldAI generate endpoints (`/api/v1/generate`, `/api/extra/generate/stream`) — the raw
//! completion and the horde worker's text API, which ride the same service seam through
//! `RouterUnit::run_raw`.
//!
//! Every route here resolves its model the way handler.py:793-807's shared dispatch does —
//! [`resolve_model`]: a model still registering is waited for, the `raw_model_optional` routes take
//! the shown model when they name none, the rest resolve the named one through the router, and with a
//! single model loaded an unknown non-blank name is still served by the only one (#456). The
//! generation routes register their live request, take the model's turn and load it (Python's
//! `_open_live` / `_take_turn` / `load`) and answer lifecycle failures the way `do_POST`'s except
//! clauses do. The validation and encode/decode live in the `*_core` functions, split from the
//! handlers so they are testable without an HTTP stack.

use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::State;
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Map, Value};
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::config::{checked_sampling, more_samplers_on, num, PENALTY_WINDOW_MAX};
use crate::engine_control::WakeEvent;
use crate::engine_solo::SoloFailure;
use crate::errors::ServerFailure;
use crate::handler_pages::unknown_model_body;
use crate::live::LiveRequest;
use crate::openai::{error_response, select_model_index};
use crate::router::{JoinOpts, Router, RouterUnit, Turn};
use crate::service_raw::{RawDone, RawItem, RawRunArgs};
use crate::service_run::ServiceFlow;
use crate::startup::RETRY_AFTER_S;
use crate::tokenizer::Tokenizer;
use crate::AppState;

/// A 400 carrying an OpenAI-shaped message. The handler turns it into the error body.
fn bad_request(message: &str) -> (StatusCode, String) {
    (StatusCode::BAD_REQUEST, message.to_string())
}

/// The routes that name no model when the request carries none: the shown model's tokenizer or
/// template serves them (Python's handler.py:795 `raw_model_optional`).
const RAW_MODEL_OPTIONAL_PATHS: [&str; 7] = [
    "/tokenize",
    "/detokenize",
    "/apply-template",
    "/v1/completions",
    "/api/v1/generate",
    "/api/extra/generate/stream",
    "/api/extra/tokencount",
];

/// Resolve the model a POST route serves, exactly as handler.py:793-807's shared dispatch does — the one
/// resolution the raw token routes and the chat routes (`/v1/chat/completions`, `/v1/messages`,
/// `/v1/responses`) alike ride: a model still registering is waited for (bounded), the
/// `raw_model_optional` routes take the shown model when they name none, the rest resolve the named one
/// through the router, and with a single model loaded an unknown non-blank name is still served by the
/// only one (#456). Returns the served model's index in `state.models` and `state.tokenizers`, or the
/// 404 / 503 response the request gets.
///
/// `requested` is the raw `model` field. Python's `req.get("model")` reads an absent model, a null one
/// and a non-string one distinctly, and so does this: only an absent or null name reads as none. A route
/// that parses a typed request wraps its `model` back into a `Value` to ride this too.
pub(crate) fn resolve_model(
    state: &AppState,
    path: &str,
    requested: Option<&Value>,
) -> Result<usize, Response> {
    let named = requested.is_some_and(|value| !value.is_null());
    let name = requested.and_then(Value::as_str);
    // A model still being registered is waited for, bounded (Python's `router.await_model`). Only a
    // string name can be waited for; the registry-less router answers every wait at once.
    if let Some(name) = name {
        if let Err(failure) = state.router.await_model(name) {
            return Err(model_failure_response(&failure));
        }
    }
    // Python: `shown() if raw_model_optional else service_for(requested)`.
    let raw_model_optional = !named && RAW_MODEL_OPTIONAL_PATHS.contains(&path);
    // Python's `shown()` raises ServerStarting when no model is configured; the Option-returning
    // port answers None there, so an empty router is rendered the same 503 here.
    let shown = || {
        state.router.shown().ok_or_else(|| {
            model_failure_response(&ServerFailure::ServerStarting(state.router.starting_text()))
        })
    };
    let mut unit = if raw_model_optional {
        Some(shown()?)
    } else if named {
        // A string name is looked up; a present non-string name matches no service.
        match name {
            Some(name) => state.router.service_for(Some(name)).ok().flatten(),
            None => None,
        }
    } else {
        // No model named and the route requires one: the only configured model, or ServerStarting.
        match state.router.service_for(None) {
            Ok(unit) => unit,
            Err(failure) => return Err(model_failure_response(&failure)),
        }
    };
    // One model loaded: an unknown non-blank name is still served by the shown model (#456), as
    // Strata and llama.cpp's single-model servers do. A missing, null or blank name stays a 404.
    if unit.is_none() && !state.router.multi() {
        if let Some(name) = name {
            if !name.trim().is_empty() {
                unit = Some(shown()?);
            }
        }
    }
    let unit = unit.ok_or_else(|| unknown_model_response(path, requested))?;
    // The served model's index, for the tokenizer routes and the service lookup alike.
    let served = unit.model();
    select_model_index(&state.models, Some(served.as_str()))
        .ok_or_else(|| unknown_model_response(path, requested))
}

/// The 404 for a model name that serves nothing, or no name where several models are configured, in
/// the shape of the API called (Python's `_unknown_model`).
pub(crate) fn unknown_model_response(path: &str, requested: Option<&Value>) -> Response {
    // Python echoes any present name — `f"The model '{name}' does not exist"` — string or not, so a
    // present non-string name is rendered as its JSON text; an absent or null name reads as none.
    let name: Option<String> = match requested {
        Some(value) if !value.is_null() => Some(
            value
                .as_str()
                .map(str::to_string)
                .unwrap_or_else(|| value.to_string()),
        ),
        _ => None,
    };
    (StatusCode::NOT_FOUND, Json(unknown_model_body(path, name.as_deref()))).into_response()
}

/// The 503 a model the server has not registered answers with. Python's `_starting` renders
/// `ServerStarting` with `Retry-After`; `ModelUnavailable` and the engine's own waits are plain 503
/// server_errors (handler.py:866-877).
pub(crate) fn model_failure_response(failure: &ServerFailure) -> Response {
    let mut response = (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(json!({ "error": { "type": "server_error", "message": failure.message() } })),
    )
        .into_response();
    if matches!(failure, ServerFailure::ServerStarting(_)) {
        response.headers_mut().insert(
            header::RETRY_AFTER,
            HeaderValue::from_str(&RETRY_AFTER_S.to_string()).expect("a Retry-After number"),
        );
    }
    response
}

/// The raw APIs' standard sampling keys, in the order Python's `_sampling_from_raw` copies them.
const RAW_SAMPLING_KEYS: [&str; 20] = [
    "temperature", "top_p", "min_p", "top_k", "presence_penalty", "frequency_penalty",
    "repetition_penalty", "penalty_last_n", "seed", "tfs", "typical", "top_a",
    "xtc_threshold", "xtc_probability", "dynatemp_min", "dynatemp_max", "dynatemp_exponent",
    "smoothing_factor", "smoothing_curve", "thinking_temperature",
];

/// The KoboldCpp/Horde aliases `_sampling_from_raw` maps onto the engine's field names.
const KOBOLD_SAMPLING_ALIASES: [(&str, &str); 3] = [
    ("rep_pen", "repetition_penalty"),
    ("rep_pen_range", "penalty_last_n"),
    ("sampler_seed", "seed"),
];

/// The raw APIs' sampling fields into the engine's sampling dict; `checked_sampling` validates it.
/// Python's `RawRoutes._sampling_from_raw`. `kobold` adds the KoboldCpp/Horde field names (`rep_pen`,
/// `sampler_seed`, ...). `more_samplers` is the server's `--more-samplers` flag, which Python's
/// `self.svc.require_more_samplers` reads off the service. A key that is absent or holds JSON null
/// reads as absent, exactly as Python's `req.get(k) is not None` does.
pub fn sampling_from_raw(req: &Value, kobold: bool, more_samplers: bool) -> Result<Map<String, Value>, String> {
    let mut s: Map<String, Value> = Map::new();
    for key in RAW_SAMPLING_KEYS {
        if let Some(value) = req.get(key).filter(|v| !v.is_null()) {
            s.insert(key.to_string(), value.clone());
        }
    }
    if kobold {
        // The aliases overwrite the standard names, in Python's order (a later alias wins).
        for (src, dst) in KOBOLD_SAMPLING_ALIASES {
            if let Some(value) = req.get(src).filter(|v| !v.is_null()) {
                s.insert(dst.to_string(), value.clone());
            }
        }
        // koboldcpp reads a repetition range of 0 as the whole context; the engine's cap is the window
        // max. Only a number zero counts (a bool does not), and only when `rep_pen` is a number off 1.0.
        let range_is_zero = req
            .get("rep_pen_range")
            .is_some_and(|v| !v.is_boolean() && v.as_f64() == Some(0.0));
        let rep_pen = req.get("rep_pen");
        if range_is_zero
            && rep_pen.is_some_and(num)
            && rep_pen.and_then(|v| v.as_f64()).is_some_and(|f| f != 1.0)
        {
            s.insert("penalty_last_n".to_string(), json!(PENALTY_WINDOW_MAX));
        }
        // A positive `dynatemp_range` expands into an explicit dynatemp_min/max around the temperature;
        // an absent temperature reads as 1.0, a non-number one is left to `checked_sampling` to refuse.
        let dr = req
            .get("dynatemp_range")
            .filter(|v| num(v))
            .and_then(|v| v.as_f64());
        if dr.is_some_and(|f| f > 0.0) && !s.contains_key("dynatemp_min") {
            let temperature = req.get("temperature");
            let absent = temperature.map_or(true, |v| v.is_null());
            if absent || temperature.is_some_and(num) {
                let temp = if absent { 1.0 } else { temperature.unwrap().as_f64().unwrap_or(1.0) };
                let range = dr.unwrap_or(0.0);
                s.insert("dynatemp_min".to_string(), json!((temp - range).max(0.0)));
                s.insert("dynatemp_max".to_string(), json!((temp + range).max(0.0)));
            }
        }
    }
    // Python's swap check: a min above the max is refused before the engine sees it.
    if let (Some(lo), Some(hi)) = (s.get("dynatemp_min"), s.get("dynatemp_max")) {
        if num(lo) && num(hi) {
            if let (Some(lo), Some(hi)) = (lo.as_f64(), hi.as_f64()) {
                if lo > hi {
                    return Err("dynatemp_min must not exceed dynatemp_max".to_string());
                }
            }
        }
    }
    checked_sampling(&s)?;
    // Mirrors `Service.require_more_samplers`: a sampler `--more-samplers` did not turn on is refused.
    let on = more_samplers_on(&s);
    if !on.is_empty() && !more_samplers {
        return Err(format!("{}: start the server with --more-samplers on", on.join(", ")));
    }
    // The order / mirostat / slope checks run over their own dict, as Python's second `checked_sampling`
    // does: `samplers_order` falls back to the singular `sampler_order` (koboldcpp's field is the plural,
    // the horde's the singular; both name the same thing).
    let mut controls: Map<String, Value> = Map::new();
    controls.insert("mirostat".to_string(), req.get("mirostat").cloned().unwrap_or(Value::Null));
    let order = req
        .get("samplers_order")
        .filter(|v| !v.is_null())
        .or_else(|| req.get("sampler_order").filter(|v| !v.is_null()));
    controls.insert("samplers_order".to_string(), order.cloned().unwrap_or(Value::Null));
    controls.insert("rep_pen_slope".to_string(), req.get("rep_pen_slope").cloned().unwrap_or(Value::Null));
    checked_sampling(&controls)?;
    Ok(s)
}

/// `/tokenize`: the model's token ids for `content`, special-token text read as its token unless
/// `parse_special` is false. Python's `RawRoutes._tokenize`. The validation mirrors it exactly: `content`
/// must be a string, `parse_special` a bool defaulting to true.
fn tokenize_core(tokenizer: &Tokenizer, request: &Value) -> Result<Value, (StatusCode, String)> {
    let content = request
        .get("content")
        .and_then(Value::as_str)
        .ok_or_else(|| bad_request("content: a string"))?;
    let parse = match request.get("parse_special") {
        None => true,
        Some(value) => value.as_bool().ok_or_else(|| bad_request("parse_special: true or false"))?,
    };
    // An encoder-less tokenizer is the only failure; a real (from-pack) tokenizer never errs here.
    let ids = tokenizer
        .encode(content, parse, &[], &[])
        .map_err(|error| (StatusCode::INTERNAL_SERVER_ERROR, error))?;
    Ok(json!({ "tokens": ids }))
}

/// `/detokenize`: the text of `tokens`, a list of the model's token ids. Python's `RawRoutes._detokenize`.
/// The validation mirrors it: a list of non-negative ints — a JSON bool is not an int, which `as_i64`
/// reproduces — and, because Rust's `decode` is graceful where Python's `token_bytes` raises `IndexError`,
/// each id must be inside the vocabulary. That range check is what turns an out-of-range id into the same
/// 400 Python's `except (IndexError, KeyError)` produces.
fn detokenize_core(tokenizer: &Tokenizer, request: &Value) -> Result<Value, (StatusCode, String)> {
    let entries = request
        .get("tokens")
        .and_then(Value::as_array)
        .ok_or_else(|| bad_request("tokens: a list of token ids"))?;
    let vocab_size = tokenizer.vocab_size() as u64;
    let mut ids = Vec::with_capacity(entries.len());
    for entry in entries {
        let id = entry
            .as_i64()
            .filter(|&n| n >= 0)
            .ok_or_else(|| bad_request("tokens: a list of token ids"))?;
        if id as u64 >= vocab_size {
            return Err(bad_request("tokens: an id outside the model's vocabulary"));
        }
        ids.push(id as u32);
    }
    let text = tokenizer.decode(&ids);
    Ok(json!({ "content": text }))
}

/// `/api/extra/tokencount`: the number of tokens `prompt` encodes to — the model's tokenizer, the count
/// alone. Python's handler.py tokencount branch (the route is inline in the dispatch, not a `RawRoutes`
/// method): `prompt` must be a string, and the answer is `{"results": [{"value": n}]}`.
fn tokencount_core(tokenizer: &Tokenizer, request: &Value) -> Result<Value, (StatusCode, String)> {
    let text = request
        .get("prompt")
        .and_then(Value::as_str)
        .ok_or_else(|| bad_request("prompt: a string"))?;
    // An encoder-less tokenizer is the only failure; a real (from-pack) tokenizer never errs here.
    let ids = tokenizer
        .encode(text, true, &[], &[])
        .map_err(|error| (StatusCode::INTERNAL_SERVER_ERROR, error))?;
    Ok(json!({ "results": [{ "value": ids.len() }] }))
}

/// POST /tokenize. Python's `RawRoutes._tokenize` behind the handler's model selection.
pub async fn tokenize(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let request: Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(error) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                &format!("invalid request body: {error}"),
            )
        }
    };
    let requested = request.get("model");
    let index = match resolve_model(&state, "/tokenize", requested) {
        Ok(index) => index,
        Err(response) => return response,
    };
    let tokenizer = Arc::clone(&state.tokenizers[index]);
    match tokenize_core(&tokenizer, &request) {
        Ok(value) => Json(value).into_response(),
        Err((status, message)) => error_response(status, &message),
    }
}

/// POST /detokenize. Python's `RawRoutes._detokenize` behind the handler's model selection.
pub async fn detokenize(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let request: Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(error) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                &format!("invalid request body: {error}"),
            )
        }
    };
    let requested = request.get("model");
    let index = match resolve_model(&state, "/detokenize", requested) {
        Ok(index) => index,
        Err(response) => return response,
    };
    let tokenizer = Arc::clone(&state.tokenizers[index]);
    match detokenize_core(&tokenizer, &request) {
        Ok(value) => Json(value).into_response(),
        Err((status, message)) => error_response(status, &message),
    }
}

/// POST /api/extra/tokencount. Python's handler.py tokencount branch behind the handler's model
/// selection: the model is optional (`raw_model_optional` names it), so the shown (first) model's
/// tokenizer counts, exactly as /tokenize and /detokenize resolve.
pub async fn tokencount(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let request: Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(error) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                &format!("invalid request body: {error}"),
            )
        }
    };
    let requested = request.get("model");
    let index = match resolve_model(&state, "/api/extra/tokencount", requested) {
        Ok(index) => index,
        Err(response) => return response,
    };
    let tokenizer = Arc::clone(&state.tokenizers[index]);
    match tokencount_core(&tokenizer, &request) {
        Ok(value) => Json(value).into_response(),
        Err((status, message)) => error_response(status, &message),
    }
}

/// POST /apply-template. Python's `RawRoutes._apply_template` behind the handler's model selection:
/// the chat template rendered for the request's messages, without generating or taking a slot.
pub async fn apply_template(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let request: Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(error) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                &format!("invalid request body: {error}"),
            )
        }
    };
    let requested = request.get("model");
    let index = match resolve_model(&state, "/apply-template", requested) {
        Ok(index) => index,
        Err(response) => return response,
    };
    // The route renders through the model's service, which the Router drives — Python's dispatch
    // resolves `self.svc` through the router before calling the route.
    let unit = match state.router.service_for(Some(state.models[index].name.as_str())) {
        Ok(Some(unit)) => unit,
        Ok(None) | Err(_) => return unknown_model_response("/apply-template", requested),
    };
    match unit.apply_template(&request) {
        Ok(prompt) => Json(json!({ "prompt": prompt })).into_response(),
        Err(message) => error_response(StatusCode::BAD_REQUEST, &message),
    }
}

/// POST /v1/messages/count_tokens. Python's `RawRoutes._count_tokens` behind the handler's model
/// selection: the number of tokens in the request's prompt, without generating a reply. Unlike the
/// tokenizer routes, this one names a model (it is not in `raw_model_optional`), so it resolves
/// through the router like /apply-template.
pub async fn count_tokens(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let request: Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(error) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                &format!("invalid request body: {error}"),
            )
        }
    };
    let requested = request.get("model");
    let index = match resolve_model(&state, "/v1/messages/count_tokens", requested) {
        Ok(index) => index,
        Err(response) => return response,
    };
    // The route counts through the model's service, which the Router drives — Python's dispatch
    // resolves `self.svc` through the router before calling the route.
    let unit = match state.router.service_for(Some(state.models[index].name.as_str())) {
        Ok(Some(unit)) => unit,
        Ok(None) | Err(_) => return unknown_model_response("/v1/messages/count_tokens", requested),
    };
    match unit.count_tokens(&request) {
        Ok(count) => Json(json!({ "input_tokens": count })).into_response(),
        Err(message) => error_response(StatusCode::BAD_REQUEST, &message),
    }
}

/// How many hex characters of a UUIDv4 form the raw completion id (`cmpl-<24 hex>`), matching
/// `serve/handler_raw.py`'s `"cmpl-" + uuid.uuid4().hex[:24]`.
const COMPLETION_ID_HEX: usize = 24;

/// Python's `_completions` prompt validation: a string, or a list of exactly one string (a list of
/// one is taken as that one prompt; `n` is not supported). An absent, null or non-string prompt is
/// the plain "a string or a list of strings" 400. Split from the handler so it is testable without
/// an HTTP stack.
fn completions_prompt(request: &Value) -> Result<String, String> {
    let prompt = request
        .get("prompt")
        .filter(|value| !value.is_null())
        .ok_or_else(|| "prompt: a string or a list of strings".to_string())?;
    match prompt {
        Value::Array(items) => {
            if !items.iter().all(|item| item.is_string()) {
                return Err(
                    "prompt: a string or a list of strings (one completion; a list of one is taken)"
                        .to_string(),
                );
            }
            if items.len() != 1 {
                return Err("prompt: a list names exactly one prompt (n is not supported)".to_string());
            }
            Ok(items[0].as_str().expect("every list item is a string").to_string())
        }
        Value::String(text) => Ok(text.clone()),
        _ => Err("prompt: a string or a list of strings".to_string()),
    }
}

/// A `cmpl-<24 hex>` completion id, matching `serve/handler_raw.py`'s `"cmpl-" + uuid.uuid4().hex[:24]`.
fn completion_id() -> String {
    let hex = uuid::Uuid::new_v4().simple().to_string();
    format!("cmpl-{}", &hex[..COMPLETION_ID_HEX])
}

/// A `kcpp-<24 hex>` live-request id for the KoboldAI paths, matching `serve/handler_raw.py`'s
/// `"kcpp-" + uuid.uuid4().hex[:24]`.
fn kobold_request_id() -> String {
    let hex = uuid::Uuid::new_v4().simple().to_string();
    format!("kcpp-{}", &hex[..COMPLETION_ID_HEX])
}

/// The session headers a load balancer names its flows by, in tinyllb's order (Python's
/// `SESSION_HEADERS`). Deliberately not here: `x-client-request-id`, which identifies one request
/// and would give every turn a session of its own. The configured extras (`shared.session_headers`,
/// server.py:644's `--session-headers`) come first — [`session_id_from`] takes them.
const SESSION_HEADERS: [&str; 8] = [
    "x-opencode-session-id",
    "x-opencode-session",
    "x-llm-flow-id",
    "x-claude-code-session-id",
    "x-session-id",
    "x-session-affinity",
    "x-grok-conv-id",
    "x-grok-session-id",
];

/// The conversation this request belongs to, or None when it names no session (Python's
/// `_session_id`, handler.py:180-189): the first session header carrying a non-blank value —
/// stripped, as Python's is — else the request body's own `session_id` when it is a non-blank
/// string, verbatim. The launch's configured extras (`extras`, server.py:644) are read first, and
/// a built-in an extra repeats drops out (handler.py:183). Shared with the `/v1/answer_now`
/// control route, which feeds it to the live registry (handler.py:752).
pub(crate) fn session_id_from(headers: &HeaderMap, request: &Value, extras: &[String]) -> Option<String> {
    let order: Vec<&str> = if extras.is_empty() {
        SESSION_HEADERS.to_vec()
    } else {
        extras
            .iter()
            .map(|name| name.as_str())
            .chain(
                SESSION_HEADERS
                    .iter()
                    .copied()
                    .filter(|name| !extras.iter().any(|extra| extra == name)),
            )
            .collect()
    };
    for name in order {
        let value = headers
            .get(name)
            .and_then(|value| value.to_str().ok())
            .unwrap_or("")
            .trim();
        if !value.is_empty() {
            return Some(value.to_string());
        }
    }
    match request.get("session_id") {
        Some(Value::String(text)) if !text.is_empty() => Some(text.clone()),
        _ => None,
    }
}

/// The per-request opt-in to pin a session to one slot (Python's `_pin_session`): the
/// `x-session-conversations: 1` header, stripped.
pub(crate) fn pin_session_from(headers: &HeaderMap) -> bool {
    headers
        .get("x-session-conversations")
        .and_then(|value| value.to_str().ok())
        .map(|value| value.trim() == "1")
        .unwrap_or(false)
}

/// The client's own request id (Python's `_open_live`'s `client`): stripped, blank or absent reads
/// as none, and it is kept to 256 characters.
pub(crate) fn client_request_id_from(headers: &HeaderMap) -> Option<String> {
    let value = headers
        .get("x-client-request-id")
        .and_then(|value| value.to_str().ok())
        .unwrap_or("")
        .trim();
    if value.is_empty() {
        None
    } else {
        Some(value.chars().take(256).collect())
    }
}

/// The prompt head a pooled model's turn carries so the pool can warm on it (Python's `_take_turn`:
/// `"text\n" + prompt[:POOL_PREFIX_CHARS]`, only for a pooled model whose request names no session).
/// The turn keeps the prefix to `POOL_PREFIX_CHARS`, as Python's turn does.
fn pool_prefix(
    router: &Router,
    unit: &Arc<dyn RouterUnit>,
    live: &LiveRequest,
    prompt: &str,
) -> String {
    if live.session().is_some() || !router.is_pooled(unit) {
        return String::new();
    }
    let head: String = prompt.chars().take(crate::router::POOL_PREFIX_CHARS).collect();
    format!("text\n{head}")
}

/// Ends the request's router turn and closes its live entry when the handler returns (Python's
/// `_end_request`: `router.leave(self.turn)` + `router.live.close(self.live)`). The service-level
/// `drop_embeddings` / `monitor.finish` are not on this seam yet.
pub(crate) struct TurnGuard {
    pub(crate) router: Arc<Router>,
    pub(crate) turn: Option<Arc<Turn>>,
    pub(crate) live: Arc<LiveRequest>,
}

impl Drop for TurnGuard {
    fn drop(&mut self) {
        if let Some(turn) = &self.turn {
            self.router.leave(turn);
        }
        self.router.live_close(&self.live);
    }
}

/// Wait for the turn to be granted, which may take a swap (Python's `_take_turn`'s wait loop:
/// `router.wait` / `poll_s` / `check_timeout`). The client-cancel check — `cancel.is_set()` raising
/// `ClientGone` — and the stream's keep-alive beat are deferred: this path buffers the whole answer,
/// so there is no socket to watch or write to while the request queues. The control routes' loads
/// (handler.py's `/load`, `/v1/load`) take their turns through the same loop.
pub(crate) fn wait_for_turn(router: &Router, turn: &Arc<Turn>) -> Result<(), ServerFailure> {
    wait_for_turn_until(router, turn, &AtomicBool::new(false))
}

/// [`wait_for_turn`] that also gives up, with `ClientGone`, once `gone` is set: the check runs on
/// every poll beat, so an abandoned request leaves the queue within one beat instead of waiting
/// out its whole turn.
fn wait_for_turn_until(
    router: &Router,
    turn: &Arc<Turn>,
    gone: &AtomicBool,
) -> Result<(), ServerFailure> {
    let left = || ServerFailure::ClientGone("the client left while the request waited".to_string());
    if gone.load(Ordering::SeqCst) {
        return Err(left());
    }
    if !router.wait(turn, Some(0.0))? {
        loop {
            if gone.load(Ordering::SeqCst) {
                return Err(left());
            }
            if router.wait(turn, Some(router.poll_s(turn, crate::handler_routes::TURN_POLL_S)))? {
                break;
            }
            router.check_timeout(turn)?;
        }
    }
    Ok(())
}

/// Sets its flag when dropped: the handler future being dropped (the client disconnected) is how an
/// async handler learns the client is gone. The async queue wait no longer needs it (a cancelled
/// task simply stops), so this only backs [`wait_for_turn_until`]'s tests now.
#[cfg(test)]
struct SetOnDrop(Arc<AtomicBool>);

#[cfg(test)]
impl Drop for SetOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

/// The async handlers' queue wait: [`Router::wait_async`] — an async task, not a blocking-pool
/// thread. A client that disconnects drops this future, which cancels the wait outright; the
/// handler's turn guard then leaves the queue, so the request doesn't wait for a turn, load the
/// model and generate a reply nobody will read.
pub(crate) async fn wait_for_turn_async(
    router: &Arc<Router>,
    turn: &Arc<Turn>,
) -> Result<(), ServerFailure> {
    router.wait_async(turn).await
}

/// Runs synchronous, possibly long work (a queue wait, a model load, prompt preparation, a whole
/// non-streaming generation) from an async handler without starving the runtime. Called bare, that
/// work pins a worker thread for its whole duration, so a few queued requests stall health checks,
/// auth and the console. On a multi-thread runtime this is `block_in_place`: the worker's other
/// tasks move to a fresh thread while this one blocks. A current-thread runtime (the unit tests')
/// cannot do that and panics on `block_in_place`, so the work just runs in place there.
pub(crate) fn blocking<R>(work: impl FnOnce() -> R) -> R {
    match tokio::runtime::Handle::try_current() {
        Ok(handle) if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(work)
        }
        _ => work(),
    }
}

/// Sets a run's `cancel` event when dropped, unless disarmed: the handler future being dropped (the
/// client disconnected mid-generation) is how a non-streaming handler learns the client is gone.
struct CancelOnDrop {
    cancel: Arc<crate::engine_control::WakeEvent>,
    armed: bool,
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.cancel.set();
        }
    }
}

/// A stream that sets its run's `cancel` event when the consumer drops it — the client leaving
/// mid-stream — unless the stream has already run to its end. This is the streaming half of the
/// client-disconnect wire: the chat routes answer a streaming request from a worker thread feeding
/// an SSE body, so the handler future is already gone by the time the client leaves, and dropping
/// the SSE body is the only signal that the consumer is no longer there. A request still queued at
/// the service level then sees its `cancel` at the next turn-wait beat and gives up its place
/// instead of holding it until the first token (handoff 5.3); Python's equivalent is the
/// `GeneratorExit` that reaches the queue-wait keep-alive when the SSE loop's consumer closes.
///
/// The stream ending on its own — `Poll::Ready(None)`, the worker closing the channel after the run
/// — disarms the guard, so a reply that ran to completion never cancels itself.
pub(crate) struct CancelOnStream<S> {
    inner: S,
    on_drop: CancelOnDrop,
}

impl<S> CancelOnStream<S> {
    /// Wraps `inner`, setting `cancel` if the wrapped stream is dropped before it has ended.
    pub(crate) fn new(inner: S, cancel: &Arc<WakeEvent>) -> Self {
        Self {
            inner,
            on_drop: CancelOnDrop {
                cancel: Arc::clone(cancel),
                armed: true,
            },
        }
    }
}

impl<S: futures_core::Stream + Unpin> futures_core::Stream for CancelOnStream<S> {
    type Item = S::Item;
    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        let mut this = self.as_mut();
        match futures_core::Stream::poll_next(std::pin::Pin::new(&mut this.inner), cx) {
            std::task::Poll::Ready(None) => {
                // The worker closed the channel: the run finished, so the guard coming off with the
                // response body afterwards must not read that as a disconnect.
                this.on_drop.armed = false;
                std::task::Poll::Ready(None)
            }
            outcome => outcome,
        }
    }
}

/// A non-streaming handler's generation: `work` (which owns the run, and the [`TurnGuard`], so the
/// turn is held until the run has really ended) on the blocking pool, awaited. Unlike running it
/// inline, a client that disconnects drops this future, which sets `cancel`; the run winds down at
/// its next check instead of generating a whole reply nobody will read. `Err` only when the runtime
/// shut down under the job; a panic in `work` is re-raised.
pub(crate) async fn run_unless_dropped<R: Send + 'static>(
    cancel: &Arc<crate::engine_control::WakeEvent>,
    work: impl FnOnce() -> R + Send + 'static,
) -> Result<R, ServerFailure> {
    let mut on_drop = CancelOnDrop { cancel: Arc::clone(cancel), armed: true };
    let outcome = tokio::task::spawn_blocking(work).await;
    on_drop.armed = false;
    match outcome {
        Ok(done) => Ok(done),
        Err(error) if error.is_panic() => std::panic::resume_unwind(error.into_panic()),
        Err(_) => Err(ServerFailure::ClientGone("the server is shutting down".to_string())),
    }
}





/// The status, the error body's `error` and whether the answer carries Retry-After that a lifecycle
/// failure earns (Python's `do_POST`'s except clauses, handler.py:846-879, and `_queue_refused`):
/// a full queue is a 429 with a `rate_limit_error`, a queue that ran out a 503, a busy model a 409,
/// a starting or paused server a 503 — each with Retry-After — and the rest a plain 503
/// server_error. Python's queue bodies carry `param` and `code` (`responses_error_body`). An engine
/// death carries the restart hint while the server runs (Python's `_died`); `ClientGone` writes
/// nothing in Python — the request left while it queued — and cannot arise here, the client-cancel
/// watch being deferred, so the plain 503 stands for it rather than the answer vanishing.
fn server_failure_parts(failure: &ServerFailure, stopping: bool) -> (StatusCode, Value, bool) {
    let message = failure.message();
    match failure {
        ServerFailure::QueueFull(_) => (
            StatusCode::TOO_MANY_REQUESTS,
            json!({ "message": message, "type": "rate_limit_error",
                    "param": null, "code": "rate_limit_exceeded" }),
            true,
        ),
        ServerFailure::QueueTimeout(_) => (
            StatusCode::SERVICE_UNAVAILABLE,
            json!({ "message": message, "type": "server_error",
                    "param": null, "code": "queue_timeout" }),
            true,
        ),
        ServerFailure::ModelBusy(_) => (
            StatusCode::CONFLICT,
            json!({ "type": "model_busy", "message": message }),
            false,
        ),
        ServerFailure::ServerStarting(_) | ServerFailure::ServerPaused(_) => (
            StatusCode::SERVICE_UNAVAILABLE,
            json!({ "type": "server_error", "message": message }),
            true,
        ),
        other if other.is_engine_death() => {
            let died = if stopping {
                message.to_string()
            } else {
                format!("{message}; the next request restarts it")
            };
            (
                StatusCode::SERVICE_UNAVAILABLE,
                json!({ "type": "server_error", "message": died }),
                false,
            )
        }
        // `GpuBusy`, `EngineStarting`, `ModelUnavailable`, `EngineStuck` and `WakeBlocked` read as
        // a plain 503 server_error, as Python's matching except clauses do.
        _ => (
            StatusCode::SERVICE_UNAVAILABLE,
            json!({ "type": "server_error", "message": message }),
            false,
        ),
    }
}

/// [`server_failure_parts`] as the answer: the 4xx/5xx with its OpenAI-shaped error body, plus the
/// Retry-After the starting and queue refusals carry. The control routes' handlers map their
/// engine failures through it as well (Python's `do_POST` outer except clauses).
pub(crate) fn server_failure_response(failure: &ServerFailure, stopping: bool) -> Response {
    let (status, error, retry) = server_failure_parts(failure, stopping);
    let mut response = (status, Json(json!({ "error": error }))).into_response();
    if retry {
        response.headers_mut().insert(
            header::RETRY_AFTER,
            HeaderValue::from_str(&RETRY_AFTER_S.to_string()).expect("a Retry-After number"),
        );
    }
    response
}

/// Render a raw run's failure: the request's own fault (a client error, a KV-room refusal, a context
/// overflow) is a 400, the engine's own failure a 500, and an engine that died or went silent a 503
/// the client can retry against.
pub(crate) fn render_raw_failure(failure: &SoloFailure) -> Response {
    match failure {
        SoloFailure::Request(request) => {
            let status = if request.is_engine() {
                StatusCode::INTERNAL_SERVER_ERROR
            } else {
                StatusCode::BAD_REQUEST
            };
            error_response(status, request.message())
        }
        SoloFailure::Died(_) | SoloFailure::Silent(_) => {
            error_response(StatusCode::SERVICE_UNAVAILABLE, failure.message())
        }
    }
}

/// POST /v1/completions. Python's `RawRoutes._completions` behind the handler's model selection: the
/// raw prompt continues as the model writes it — no chat template, no thinking, no tools. The answer
/// cap and the clip flag belong to the service (it reads its own engine's context facts and
/// `fit_max_tokens`, exactly as the Python handler reads `svc.engine.max_context` /
/// `svc.fit_max_tokens`), so this handler validates the request, builds the sampling map, and hands
/// the run to the model's service over the `RouterUnit::run_raw` seam.
pub async fn completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let request: Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(error) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                &format!("invalid request body: {error}"),
            )
        }
    };
    let requested = request.get("model");
    let index = match resolve_model(&state, "/v1/completions", requested) {
        Ok(index) => index,
        Err(response) => return response,
    };
    let unit = match state.router.service_for(Some(state.models[index].name.as_str())) {
        Ok(Some(unit)) => unit,
        Ok(None) | Err(_) => return unknown_model_response("/v1/completions", requested),
    };

    // Python's `_completions` validation, in its order.
    let prompt = match completions_prompt(&request) {
        Ok(prompt) => prompt,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };
    // `n`: only one choice per request. Python refuses a bool, a non-number, or any number but the
    // integer 1; `as_i64` reads none of those as 1, so anything but the integer 1 is refused here.
    if let Some(value) = request.get("n").filter(|value| !value.is_null()) {
        if value.as_i64() != Some(1) {
            return error_response(
                StatusCode::BAD_REQUEST,
                &format!("n: only 1 choice per request, not {value}"),
            );
        }
    }
    // `suffix`: a string or absent. An absent or null suffix reads as empty (no infill).
    let suffix = match request.get("suffix") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(text)) => text.clone(),
        Some(_) => return error_response(StatusCode::BAD_REQUEST, "suffix: a string"),
    };
    // `echo`: Python's `bool(req.get("echo"))` — truthy means the reply also carries the prompt.
    let echo = request
        .get("echo")
        .map(crate::deepseek41_encoding::py_truthy)
        .unwrap_or(false);
    // The answer cap as asked; `<= 0` is unset and the service fills the rest of the context.
    let max_tokens = match crate::handler_body::checked_max_tokens(
        &request,
        &["max_tokens", "max_completion_tokens"],
    ) {
        Ok(max_tokens) => max_tokens,
        Err(failure) => return error_response(StatusCode::BAD_REQUEST, &failure.message),
    };
    // `stop` strings: a bad stop is a 400 before the run starts; the valid ones ride the sampling.
    let stop = request.get("stop").filter(|value| !value.is_null());
    if let Err(message) = crate::text::stop_strings(Some(&request)) {
        return error_response(StatusCode::BAD_REQUEST, &message);
    }

    // The sampling map: the chat/horde samplers, the request's grammar, and the checked logit bias.
    // Python's raw route reads `self.svc.require_more_samplers(s)` (handler_raw.py:90): the
    // serving model's own `--more-samplers` flag (service_load.py:334-338).
    let mut sampling = match sampling_from_raw(&request, false, unit.more_samplers()) {
        Ok(sampling) => sampling,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };
    match crate::grammar::request_grammar(
        request.get("grammar"),
        request.get("grammar_schema"),
        state.grammar.gbnf,
    ) {
        Ok(Some(mut spec)) => {
            if let Some(object) = spec.as_object_mut() {
                object.insert("think".to_string(), json!(false));
            }
            if state.grammar.engine {
                sampling.insert(crate::grammar::REQUEST_KEY.to_string(), spec);
            }
        }
        Ok(None) => {}
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    }
    if let Some(stop) = stop {
        sampling.insert("stop".to_string(), stop.clone());
    }
    // The logit bias is checked against the engine's vocabulary facts. Before the engine has started
    // there is nothing to check against, so it passes through unchecked, as Python's `checked_bias`
    // does with an unstarted engine.
    let (info, batch) = {
        let engine_slot = state.engines.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        (
            engine_slot.get(index).map(|engine| engine.info()),
            engine_slot.get(index).map_or(0, |engine| engine.batch()),
        )
    };
    match crate::logit_bias::checked(request.get("logit_bias"), info.as_ref(), batch) {
        Ok(bias) => {
            sampling.insert(crate::logit_bias::REQUEST_KEY.to_string(), json!(bias));
        }
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    }

    // Register the request under its response id (Python's `_open_live`), take the model's turn —
    // which may wait for a swap — and load it (Python's `_take_turn` + `self.svc.load()`). The turn
    // guard leaves it and closes the live entry when the handler returns (Python's `_end_request`).
    let id = completion_id();
    let session = session_id_from(&headers, &request, &state.session_headers);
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
            prefix: &pool_prefix(&state.router, &unit, &live, &prompt),
            forced: false,
            request_id: Some(live.id()),
        },
    );
    guard.turn = Some(Arc::clone(&turn));
    if let Err(failure) = wait_for_turn_async(&state.router, &turn).await {
        return server_failure_response(&failure, state.router.stopping());
    }
    // The granted replica (Python's `self.svc = self.turn.replica`): a pool selection may replace
    // the service the model resolved to.
    let unit = turn.replica();
    if let Err(failure) = blocking(|| unit.load()) {
        return server_failure_response(&failure, state.router.stopping());
    }
    let args = RawRunArgs {
        prompt: prompt.clone(),
        suffix: suffix.clone(),
        max_tokens,
        sampling: Value::Object(sampling),
        session,
        pin_session: pin_session_from(&headers),
        cancel: Arc::new(WakeEvent::new()),
        live: Some(Arc::clone(&live)),
    };
    let model = state.models[index].name.clone();
    let stream = request
        .get("stream")
        .map(crate::deepseek41_encoding::py_truthy)
        .unwrap_or(false);
    if stream {
        return completions_stream(unit, guard, args, id, model, prompt, suffix, echo);
    }

    // The run goes to the blocking pool and owns everything it touches, the turn guard included: a
    // client that leaves drops this future, which sets `cancel` and ends the run, and the turn is
    // held until the run has really ended.
    let cancel = Arc::clone(&args.cancel);
    let ran = run_unless_dropped(&cancel, move || {
        let _guard = guard;
        let mut pieces: Vec<String> = Vec::new();
        let mut done: Option<RawDone> = None;
        let result = unit.run_raw(args, &mut |item: RawItem| -> ServiceFlow {
            match item {
                RawItem::Piece(piece) => {
                    pieces.push(piece);
                    ServiceFlow::Continue
                }
                RawItem::Ping => ServiceFlow::Continue,
                RawItem::Done(report) => {
                    done = Some(report);
                    ServiceFlow::Continue
                }
            }
        });
        (result, pieces, done)
    })
    .await;
    let (result, pieces, done) = match ran {
        Ok(outcome) => outcome,
        Err(failure) => return server_failure_response(&failure, state.router.stopping()),
    };
    if let Err(failure) = result {
        return render_raw_failure(&failure);
    }
    let Some(done) = done else {
        return error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "the run ended without a report",
        );
    };

    let full = pieces.concat();

    // Python's `body_text`: the prompt and suffix join the reply only under `echo`. An empty suffix
    // adds nothing, so `echo` alone is `prompt + full`.
    let body_text = if echo {
        format!("{prompt}{full}{suffix}")
    } else {
        full
    };
    let finish = crate::engine::finish_reason(&done.finish);
    let stop_reason = done.stop_sequence.clone();
    let usage = json!({
        "prompt_tokens": done.prompt_tokens,
        "completion_tokens": done.completion_tokens,
        "total_tokens": done.prompt_tokens + done.completion_tokens,
    });
    Json(json!({
        "id": id,
        "object": "text_completion",
        "created": crate::service_finish::now() as i64,
        "model": model,
        "choices": [{
            "index": 0,
            "text": body_text,
            "finish_reason": finish,
            "stop_reason": stop_reason,
        }],
        "usage": usage,
    }))
    .into_response()
}

/// True incremental SSE stream for `/v1/completions`: runs generation on a dedicated worker thread
/// and emits each `text_completion.chunk` (and `: keep-alive` comment) as items arrive, wiring
/// client-disconnect cancellation through `CancelOnStream`.
#[allow(clippy::too_many_arguments)]
fn completions_stream(
    unit: Arc<dyn RouterUnit>,
    guard: TurnGuard,
    args: RawRunArgs,
    id: String,
    model: String,
    prompt: String,
    suffix: String,
    echo: bool,
) -> Response {
    let (sender, receiver) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
    let cancel = Arc::clone(&args.cancel);
    std::thread::spawn(move || {
        let _guard = guard;
        let created = crate::service_finish::now() as i64;
        let mut head = if echo { prompt } else { String::new() };
        let tail = if echo { suffix } else { String::new() };
        let mut sent_done = false;
        let result = unit.run_raw(args, &mut |item: RawItem| -> ServiceFlow {
            match item {
                RawItem::Piece(piece) => {
                    let chunk = json!({
                        "id": id,
                        "object": "text_completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "text": format!("{head}{piece}"),
                            "finish_reason": Value::Null,
                        }],
                    });
                    head.clear();
                    if sender.send(Ok(Event::default().data(chunk.to_string()))).is_err() {
                        return ServiceFlow::Stop;
                    }
                    ServiceFlow::Continue
                }
                RawItem::Ping => {
                    if sender.send(Ok(Event::default().comment("keep-alive"))).is_err() {
                        return ServiceFlow::Stop;
                    }
                    ServiceFlow::Continue
                }
                RawItem::Done(done) => {
                    sent_done = true;
                    let usage = json!({
                        "prompt_tokens": done.prompt_tokens,
                        "completion_tokens": done.completion_tokens,
                        "total_tokens": done.prompt_tokens + done.completion_tokens,
                    });
                    let last = json!({
                        "id": id,
                        "object": "text_completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "text": format!("{head}{tail}"),
                            "finish_reason": crate::engine::finish_reason(&done.finish),
                            "stop_reason": done.stop_sequence,
                        }],
                        "usage": usage,
                    });
                    if sender.send(Ok(Event::default().data(last.to_string()))).is_err() {
                        return ServiceFlow::Stop;
                    }
                    ServiceFlow::Continue
                }
            }
        });
        if let Err(failure) = result {
            let _ = sender.send(Ok(Event::default().data(
                json!({ "error": { "message": failure.message(), "type": "server_error" } })
                    .to_string(),
            )));
        } else if !sent_done {
            let _ = sender.send(Ok(Event::default().data(
                json!({ "error": { "message": "the run ended without a report", "type": "server_error" } })
                    .to_string(),
            )));
        }
        let _ = sender.send(Ok(Event::default().data("[DONE]")));
    });
    Sse::new(CancelOnStream::new(UnboundedReceiverStream::new(receiver), &cancel)).into_response()
}

// ---------------------------------------------------------------------------
// The KoboldCpp/Horde generate routes: `/api/v1/generate` (sync) and
// `/api/extra/generate/stream` (SSE) — the horde worker's text API.
// ---------------------------------------------------------------------------

/// Python's `_kobold_generate` prompt validation: `prompt` must be a string. An absent, null or
/// non-string prompt is the plain "a string" 400. Split from the handler so it is testable without an
/// HTTP stack.
fn kobold_prompt(request: &Value) -> Result<String, String> {
    match request.get("prompt") {
        Some(Value::String(text)) => Ok(text.clone()),
        _ => Err("prompt: a string".to_string()),
    }
}

/// Python's `_kobold_generate` `stop_sequence` validation: a list of strings. An absent or null value
/// is no stops at all, and an empty list is none either (Python's `if stop:` is false for it), so both
/// read as `None`. A non-string entry is the "a list of strings" 400. Split from the handler so it is
/// testable without an HTTP stack.
fn kobold_stop_sequence(request: &Value) -> Result<Option<Value>, String> {
    let stop = match request.get("stop_sequence") {
        Some(value) if !value.is_null() => value,
        _ => return Ok(None),
    };
    let items = match stop.as_array() {
        Some(items) if items.iter().all(|item| item.is_string()) => items,
        _ => return Err("stop_sequence: a list of strings".to_string()),
    };
    // Python's `if stop:` — an empty list is falsy and carries no stops.
    if items.is_empty() {
        return Ok(None);
    }
    Ok(Some(stop.clone()))
}

/// Python's `_kobold_generate` `trim_stop` validation and the `kept_stop` decision: `trim_stop` must
/// be a bool or absent, and the reply keeps the stop string that ended the generation only when
/// `trim_stop` is the boolean false (koboldcpp's default, true, trims it). Returns whether to keep it.
/// Split from the handler so it is testable without an HTTP stack.
fn kobold_keep_stop(request: &Value) -> Result<bool, String> {
    let trim_stop = request.get("trim_stop").filter(|value| !value.is_null());
    if let Some(value) = trim_stop {
        if !value.is_boolean() {
            return Err("trim_stop: true or false".to_string());
        }
    }
    Ok(trim_stop.is_some_and(|value| value.as_bool() == Some(false)))
}

/// KoboldCpp's POST /api/v1/generate and /api/extra/generate/stream, the horde worker's text API: the
/// prompt continues raw and the reply is the horde's `{"results": [{"text": ...}]}` (sync) or a
/// `{"token": ...}` / `{"text", "events", "finish_reason"}` SSE stream. Python's
/// `RawRoutes._kobold_generate`. The answer cap and the clip flag belong to the service, as they do
/// for `/v1/completions`, so this handler validates the request, builds the sampling map (the horde
/// sampler set, grammar and `stop_sequence`), and hands the run to the model's service over the
/// `RouterUnit::run_raw` seam.
pub async fn kobold_generate(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    kobold_generate_core(&state, &headers, &body, "/api/v1/generate", false).await
}

/// The streaming sibling of [`kobold_generate`]: `/api/extra/generate/stream` answers SSE.
pub async fn kobold_generate_stream(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    kobold_generate_core(&state, &headers, &body, "/api/extra/generate/stream", true).await
}

async fn kobold_generate_core(
    state: &AppState,
    headers: &HeaderMap,
    body: &[u8],
    path: &str,
    stream: bool,
) -> Response {
    let request: Value = match serde_json::from_slice(body) {
        Ok(value) => value,
        Err(error) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                &format!("invalid request body: {error}"),
            )
        }
    };
    let requested = request.get("model");
    let index = match resolve_model(state, path, requested) {
        Ok(index) => index,
        Err(response) => return response,
    };
    let unit = match state.router.service_for(Some(state.models[index].name.as_str())) {
        Ok(Some(unit)) => unit,
        Ok(None) | Err(_) => return unknown_model_response(path, requested),
    };

    // Python's `_kobold_generate` validation, in its order.
    let prompt = match kobold_prompt(&request) {
        Ok(prompt) => prompt,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };
    // `max_length` is the answer cap as asked; `<= 0` is unset and the service fills the rest of the
    // context, exactly as it does for `/v1/completions`' `max_tokens`.
    let max_tokens = match crate::handler_body::checked_max_tokens(&request, &["max_length"]) {
        Ok(max_tokens) => max_tokens,
        Err(failure) => return error_response(StatusCode::BAD_REQUEST, &failure.message),
    };
    // The horde sampler set: `rep_pen`, `sampler_seed`, … are the koboldcpp/horde field names mapped
    // onto the engine's, and the horde-only samplers wait on `--more-samplers` — the serving
    // model's own flag (Python's `self.svc.require_more_samplers`, handler_raw.py:90).
    let mut sampling = match sampling_from_raw(&request, true, unit.more_samplers()) {
        Ok(sampling) => sampling,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };
    match crate::grammar::request_grammar(
        request.get("grammar"),
        request.get("grammar_schema"),
        state.grammar.gbnf,
    ) {
        Ok(Some(mut spec)) => {
            if let Some(object) = spec.as_object_mut() {
                object.insert("think".to_string(), json!(false));
            }
            if state.grammar.engine {
                sampling.insert(crate::grammar::REQUEST_KEY.to_string(), spec);
            }
        }
        Ok(None) => {}
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    }
    // The `stop_sequence` strings end the generation; a bad list is a 400 before the run starts. The
    // valid ones ride the sampling as `stop`, and `stop_strings` has the final say on their shape (the
    // count cap), exactly as Python's `stop_strings(sampling)` does after the assignment.
    let stop_sequence = match kobold_stop_sequence(&request) {
        Ok(stop) => stop,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };
    if let Some(stop) = stop_sequence {
        sampling.insert("stop".to_string(), stop.clone());
        let probe = json!({ "stop": stop });
        if let Err(message) = crate::text::stop_strings(Some(&probe)) {
            return error_response(StatusCode::BAD_REQUEST, &message);
        }
    }
    let keep_stop = match kobold_keep_stop(&request) {
        Ok(keep) => keep,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };

    // Register the request under its `kcpp-` id (Python's `_open_live`), take the model's turn and
    // load it (Python's `_take_turn` + `self.svc.load()`); the turn guard leaves it and closes the
    // live entry when the handler returns (Python's `_end_request`).
    let session = session_id_from(headers, &request, &state.session_headers);
    let live = state.router.live_open(
        &kobold_request_id(),
        session.as_deref(),
        client_request_id_from(headers).as_deref(),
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
            prefix: &pool_prefix(&state.router, &unit, &live, &prompt),
            forced: false,
            request_id: Some(live.id()),
        },
    );
    guard.turn = Some(Arc::clone(&turn));
    if let Err(failure) = wait_for_turn_async(&state.router, &turn).await {
        return server_failure_response(&failure, state.router.stopping());
    }
    // The granted replica (Python's `self.svc = self.turn.replica`).
    let unit = turn.replica();
    if let Err(failure) = blocking(|| unit.load()) {
        return server_failure_response(&failure, state.router.stopping());
    }
    let args = RawRunArgs {
        prompt: prompt.clone(),
        suffix: String::new(),
        max_tokens,
        sampling: Value::Object(sampling),
        session,
        pin_session: pin_session_from(headers),
        cancel: Arc::new(WakeEvent::new()),
        live: Some(Arc::clone(&live)),
    };
    if stream {
        return kobold_stream_response(unit, guard, args, keep_stop);
    }

    // The run goes to the blocking pool and owns everything it touches, the turn guard included: a
    // client that leaves drops this future, which sets `cancel` and ends the run, and the turn is
    // held until the run has really ended. This is the wire `/v1/completions` and the chat routes
    // already use (handoff 5.4): a horde worker that disconnects stops the generation at its next
    // cancel check instead of holding the model's turn until the whole reply is written.
    let cancel = Arc::clone(&args.cancel);
    let ran = run_unless_dropped(&cancel, move || {
        let _guard = guard;
        let mut items: Vec<RawItem> = Vec::new();
        let result = unit.run_raw(args, &mut |item: RawItem| -> ServiceFlow {
            items.push(item);
            ServiceFlow::Continue
        });
        (result, items)
    })
    .await;
    let (result, items) = match ran {
        Ok(outcome) => outcome,
        Err(failure) => return server_failure_response(&failure, state.router.stopping()),
    };
    if let Err(failure) = result {
        return render_raw_failure(&failure);
    }
    // The stop string the text keeps: koboldcpp leaves it in only with `trim_stop` false.
    let kept = match items.iter().find_map(|item| match item {
        RawItem::Done(done) => Some(done),
        _ => None,
    }) {
        Some(done) if keep_stop => done.stop_sequence.clone().unwrap_or_default(),
        Some(_) => String::new(),
        None => {
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "the run ended without a report",
            )
        }
    };

    let text: String = items
        .iter()
        .filter_map(|item| match item {
            RawItem::Piece(piece) => Some(piece.as_str()),
            _ => None,
        })
        .collect();
    Json(json!({ "results": [{ "text": format!("{text}{kept}") }] }))
        .into_response()
}

/// True incremental SSE stream for `/api/extra/generate/stream`: emits each `{"token": ...}`
/// event and `: keep-alive` comment as `RawItem`s arrive, with `CancelOnStream` disconnect wiring.
fn kobold_stream_response(
    unit: Arc<dyn RouterUnit>,
    guard: TurnGuard,
    args: RawRunArgs,
    keep_stop: bool,
) -> Response {
    let (sender, receiver) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
    let cancel = Arc::clone(&args.cancel);
    std::thread::spawn(move || {
        let _guard = guard;
        let mut pieces: Vec<String> = Vec::new();
        let mut sent_done = false;
        let result = unit.run_raw(args, &mut |item: RawItem| -> ServiceFlow {
            match item {
                RawItem::Piece(piece) => {
                    let event = Event::default().data(json!({ "token": piece.as_str() }).to_string());
                    pieces.push(piece);
                    if sender.send(Ok(event)).is_err() {
                        return ServiceFlow::Stop;
                    }
                    ServiceFlow::Continue
                }
                RawItem::Ping => {
                    if sender.send(Ok(Event::default().comment("keep-alive"))).is_err() {
                        return ServiceFlow::Stop;
                    }
                    ServiceFlow::Continue
                }
                RawItem::Done(done) => {
                    sent_done = true;
                    let kept = if keep_stop {
                        done.stop_sequence.unwrap_or_default()
                    } else {
                        String::new()
                    };
                    let text = format!("{}{kept}", pieces.concat());
                    let event = Event::default().data(
                        json!({
                            "text": text,
                            "events": Value::Null,
                            "finish_reason": done.finish.as_str(),
                        })
                        .to_string(),
                    );
                    if sender.send(Ok(event)).is_err() {
                        return ServiceFlow::Stop;
                    }
                    ServiceFlow::Continue
                }
            }
        });
        if let Err(failure) = result {
            let _ = sender.send(Ok(Event::default().data(
                json!({ "error": { "message": failure.message(), "type": "server_error" } })
                    .to_string(),
            )));
        } else if !sent_done {
            let _ = sender.send(Ok(Event::default().data(
                json!({ "error": { "message": "the run ended without a report", "type": "server_error" } })
                    .to_string(),
            )));
        }
    });
    Sse::new(CancelOnStream::new(UnboundedReceiverStream::new(receiver), &cancel)).into_response()
}

#[cfg(test)]
#[path = "../test/test_handler_raw.rs"]
mod tests;
