//! The control surface handler.py's `do_POST` answers: the load/unload, sleep/wake and pause
//! controls, the named-model `/v1/load` family, the engine's trim/trace/cache commands, and the
//! running request's answer-now control. Python is the authority (`handler.py:595-793`); the
//! Router's control methods — `load`, `unload`, `sleep_control`, `sleep_model`, `pause`, `trim`,
//! `trace`, `clear_cache`, `live_answer_now` — are the service layer this module wires, not
//! re-implements.
//!
//! Every control route but `/v1/answer_now` is an own-page route (handler.py's
//! `OWN_PAGE_ROUTES`): a JSON content type and a same-host Origin are required before the body
//! is read, so another site's page cannot control the server (handler_pages.py:96's
//! `_own_page`). `/load` and `/unload` carry the control-body gate (handler.py:604): their body
//! is read and discarded, capped at 64 KiB (handler_pages.py:62's `_control_body`). The other
//! control routes read their body through the 64 KiB-capped `_body` (handler.py:635) and parse
//! it as a JSON object.
//!
//! `/v1/answer_now` is the exception: `OWN_PAGE_ROUTES` does not name it, so no own-page gate
//! applies to it and — handler.py:634's `body_limit` following `own_what` — its body skips the
//! 64 KiB control cap as well. Only the foreign-page check (handler.py:597) stands before it.
//!
//! The `/v1/vram` route is NOT here: its production path ties into the VRAM-reserve worker
//! (the `_vram_worker` / `VramQueue` slice), which lands with that work; `set_vram` is
//! test-only until then (router.rs).

use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::State;
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Map, Value};

use crate::errors::{ControlFailure, ServerFailure, MODEL_BUSY_MESSAGE};
use crate::handler_pages::{self, ControlBodyError, CONTROL_BODY_MAX};
use crate::handler_raw;
use crate::handler_routes::{self, MODEL_PATHS};
use crate::openai::error_response;
use crate::router::JoinOpts;
use crate::security;
use crate::service_core::Outcome;
use crate::startup::RETRY_AFTER_S;
use crate::AppState;

/// The media type every control route demands (handler.py:194's `_is_json_content_type`).
const JSON_MEDIA_TYPE: &str = "application/json";

/// The control-body refusal handler_pages.py:73 hard-codes for an oversized `/load` or
/// `/unload` body — the plain error shape, without the API's `type` field.
const CONTROL_BODY_LIMITED: &str = "control request body is limited to 64 KiB";

/// handler_body.py:35's `_size_text(CONTROL_BODY_MAX)`: the cap's size in the unit it reads in.
fn body_limit_text() -> String {
    if CONTROL_BODY_MAX >= 1 << 20 {
        format!("{} MiB", CONTROL_BODY_MAX >> 20)
    } else {
        format!("{} KiB", CONTROL_BODY_MAX >> 10)
    }
}

/// handler.py:194's `_is_json_content_type`: the content type before its first parameter,
/// case-insensitively, exactly `application/json`. An absent header reads as the empty string.
pub(crate) fn is_json_content_type(headers: &HeaderMap) -> bool {
    headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("")
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_lowercase()
        == JSON_MEDIA_TYPE
}

pub(crate) fn unsupported_media_type() -> Response {
    (
        StatusCode::UNSUPPORTED_MEDIA_TYPE,
        Json(json!({ "error": { "message": "send application/json" } })),
    )
        .into_response()
}

pub(crate) fn not_found(message: &str) -> Response {
    (StatusCode::NOT_FOUND, Json(json!({ "error": { "message": message } }))).into_response()
}

pub(crate) fn invalid_request(message: &str) -> Response {
    error_response(StatusCode::BAD_REQUEST, message)
}

pub(crate) fn server_error(status: StatusCode, message: &str) -> Response {
    (
        status,
        Json(json!({ "error": { "type": "server_error", "message": message } })),
    )
        .into_response()
}

fn retry_after(response: Response) -> Response {
    let mut response = response;
    response.headers_mut().insert(
        header::RETRY_AFTER,
        HeaderValue::from_str(&RETRY_AFTER_S.to_string()).expect("a Retry-After number"),
    );
    response
}

/// handler.py:225's `_foreign_page`, for the control paths under `/v1/`: without an API key a
/// `/v1` POST from another site's page is refused in the forbidden shape, and an allowed page
/// still has to send JSON. Python's `shared.trusted_origins` is always empty in this port, so
/// only the CORS list joins the check; the split-page listener's own page (handler.py:281's
/// `_split_page`) is not on this seam, so a foreign origin is refused here rather than excused.
fn foreign_page_refusal(state: &Arc<AppState>, headers: &HeaderMap, path: &str) -> Option<Response> {
    if !path.starts_with("/v1/") && !MODEL_PATHS.contains(&path) {
        return None;
    }
    if !state.api_key.is_empty() {
        return None;
    }
    let origin = headers
        .get(header::ORIGIN)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("");
    if origin.is_empty() {
        return None;
    }
    let host = headers.get(header::HOST).and_then(|value| value.to_str().ok());
    if !security::origin_allowed(Some(origin), host, &state.host_names, &state.cors_origins) {
        return Some((
            StatusCode::FORBIDDEN,
            Json(json!({ "error": { "type": "forbidden", "message": format!(
                "web pages of {origin} may not use this server without an API key; start the server with --api-key KEY, or add the page's host with --allowed-host (or its origin with --cors-origin)"
            ) } })),
        )
            .into_response());
    }
    if !is_json_content_type(headers) {
        return Some(unsupported_media_type());
    }
    None
}

/// handler_pages.py:96's `_own_page`: a JSON content type and no foreign Origin, so another
/// site's page cannot control the model. `path`'s OWN_PAGE_ROUTES description words the 403.
pub(crate) fn own_page_refusal(headers: &HeaderMap, path: &str) -> Option<Response> {
    let Some(what) = handler_routes::own_page_route(path) else {
        // handler.py:602: `own_what is not None and not self._own_page(own_what)` — a path the
        // table does not name is not own-page gated.
        return None;
    };
    if !is_json_content_type(headers) {
        return Some(unsupported_media_type());
    }
    // The Origin must be this server's address (http/https); proxy-added headers prove nothing.
    let origin = headers
        .get(header::ORIGIN)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("")
        .trim()
        .trim_end_matches('/');
    if !origin.is_empty() {
        let host = headers
            .get(header::HOST)
            .and_then(|value| value.to_str().ok())
            .unwrap_or("")
            .trim()
            .to_lowercase();
        let origin_low = origin.to_lowercase();
        let (scheme, rest) = origin_low.split_once("://").unwrap_or(("", ""));
        let same_host = !scheme.is_empty()
            && !host.is_empty()
            && (scheme == "http" || scheme == "https")
            && rest == host;
        // Python's `shared.trusted_origins` is always empty in this port: nothing is trusted
        // beyond the server's own host.
        if !same_host {
            return Some((
                StatusCode::FORBIDDEN,
                Json(json!({ "error": { "message": format!("{what} only from the server's own page") } })),
            )
                .into_response());
        }
    }
    None
}

/// handler.py:604's `_control_body`, for `/load` and `/unload`: their body is read and
/// discarded, capped at 64 KiB. handler_pages.py:62-94's refusals: a Content-Length that is
/// not a number is a 400, one outside the cap a 413. ("incomplete control request body" cannot
/// arise here: hyper buffers the whole body before the handler runs, so a short read ends the
/// connection rather than the dispatch.)
pub(crate) fn control_body_refusal(headers: &HeaderMap, body: &[u8]) -> Option<Response> {
    let content_length = headers.get(header::CONTENT_LENGTH).and_then(|value| value.to_str().ok());
    if let Err(error) = handler_pages::control_body_length(content_length) {
        return Some(match error {
            ControlBodyError::Invalid => (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": { "message": "invalid Content-Length" } })),
            )
                .into_response(),
            ControlBodyError::TooLarge => (
                StatusCode::PAYLOAD_TOO_LARGE,
                Json(json!({ "error": { "message": CONTROL_BODY_LIMITED } })),
            )
                .into_response(),
        });
    }
    // A Content-Length that under-reports the buffered body cannot fool the cap here.
    if i64::try_from(body.len()).is_ok_and(|length| length > CONTROL_BODY_MAX) {
        return Some((
            StatusCode::PAYLOAD_TOO_LARGE,
            Json(json!({ "error": { "message": CONTROL_BODY_LIMITED } })),
        )
            .into_response());
    }
    None
}

/// The other control routes read their body through handler_body.py:173's `_body` with the
/// control cap: an oversized one is a 413 in the API's error shape (Python's `BadBody` reaches
/// the outer handler at handler.py:851). A bad Content-Length is a 400 there too; hyper
/// validates the header before the handler runs, so only the cap is enforced here.
pub(crate) fn body_limit_refusal(body: &[u8]) -> Option<Response> {
    if i64::try_from(body.len()).is_ok_and(|length| length > CONTROL_BODY_MAX) {
        return Some(error_response(
            StatusCode::PAYLOAD_TOO_LARGE,
            &format!("the request body is larger than {}", body_limit_text()),
        ));
    }
    None
}

/// handler.py:635-637: the body as a JSON object — an empty one reads as `{}`, Python's
/// `json.loads(self._body(body_limit) or b"{}")`. A body that is not JSON is the 400 the outer
/// `except ValueError` answers; so is one that is not an object ("send a JSON object").
pub(crate) fn parse_control_object(body: &[u8]) -> Result<Value, Response> {
    if body.is_empty() {
        return Ok(json!({}));
    }
    let value: Value = serde_json::from_slice(body)
        .map_err(|error| error_response(StatusCode::BAD_REQUEST, &format!("invalid request body: {error}")))?;
    if value.is_object() {
        Ok(value)
    } else {
        Err(invalid_request("send a JSON object"))
    }
}

/// A control call's `Err` for the routes whose Python clause is `do_POST`'s outer handler: a
/// refusal is the request's own fault (the 400 `except ValueError` answers), a timeout is the
/// graceful 504 Python's uncaught `TimeoutError` would leave the connection to guess, and the
/// engine-death family rides the outer EngineDied/EngineStuck/GpuBusy clauses
/// ([`handler_raw::server_failure_response`]).
fn control_failure_response(failure: &ControlFailure, stopping: bool) -> Response {
    match failure {
        ControlFailure::Refused(message) => invalid_request(message),
        // Python's `RamShort` is a `ValueError`: the outer `except ValueError` reads it as the
        // request's own fault, exactly like a plain refusal.
        ControlFailure::Ram(ram) => invalid_request(&ram.to_string()),
        ControlFailure::Timeout(message) => server_error(StatusCode::GATEWAY_TIMEOUT, message),
        ControlFailure::Engine(failure) => handler_raw::server_failure_response(failure, stopping),
    }
}

/// handler.py:622-629's `/load` clauses: `(GpuBusy, EngineStuck, EngineDied)` is a plain 503 —
/// no restart hint, unlike the outer EngineDied clause — and a paused server's refusal carries
/// Retry-After (`_starting`). `EngineSilent` and `EngineStartError` are `EngineDied` subclasses
/// in Python, so they land in the plain clause too. The queue refusals and the rest ride the
/// outer handler.
fn load_failure_response(failure: &ServerFailure, stopping: bool) -> Response {
    match failure {
        ServerFailure::GpuBusy(_)
        | ServerFailure::EngineStuck(_)
        | ServerFailure::EngineDied(_)
        | ServerFailure::EngineSilent(_)
        | ServerFailure::EngineStartError { .. } => {
            server_error(StatusCode::SERVICE_UNAVAILABLE, failure.message())
        }
        ServerFailure::ServerPaused(_) | ServerFailure::ServerStarting(_) => {
            retry_after(server_error(StatusCode::SERVICE_UNAVAILABLE, failure.message()))
        }
        _ => handler_raw::server_failure_response(failure, stopping),
    }
}

/// handler.py:654-659's control answer: 200 asleep/awake, 409 busy, 501 unsupported, 503 the
/// rest. A refusal carries its numbers first, then the status and why — Python's
/// `{**result.fields, "status": str(result), "reason": result.reason}`.
fn outcome_response(outcome: &Outcome) -> Response {
    let code = match outcome.status.as_str() {
        "asleep" | "awake" => StatusCode::OK,
        "busy" => StatusCode::CONFLICT,
        "unsupported" => StatusCode::NOT_IMPLEMENTED,
        _ => StatusCode::SERVICE_UNAVAILABLE,
    };
    let body = match &outcome.reason {
        Some(reason) => {
            let mut body = Map::new();
            for (key, value) in &outcome.fields {
                body.insert(key.clone(), value.clone());
            }
            body.insert("status".to_string(), json!(outcome.status));
            body.insert("reason".to_string(), json!(reason));
            Value::Object(body)
        }
        None => json!({ "status": outcome.status }),
    };
    (code, Json(body)).into_response()
}

/// handler.py:864's `except ModelBusy`: the `/v1/load` family's busy refusals.
fn model_busy_response() -> Response {
    (
        StatusCode::CONFLICT,
        Json(json!({ "error": { "type": "model_busy", "message": MODEL_BUSY_MESSAGE } })),
    )
        .into_response()
}

/// POST /load (handler.py:616-632): load the shown model ahead of a request. The control-body
/// gate reads and discards the body; the load takes the model's turn, as any request's load
/// does (`_take_turn`), and answers `{"status": "loaded"}`.
pub async fn load(State(state): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    if let Some(response) = foreign_page_refusal(&state, &headers, "/load") {
        return response;
    }
    if let Some(response) = own_page_refusal(&headers, "/load") {
        return response;
    }
    if let Some(response) = control_body_refusal(&headers, &body) {
        return response;
    }
    let Some(shown) = state.router.shown() else {
        // Python reads `.join` off `None` here (an uncaught AttributeError); the starting
        // refusal stands in for it gracefully.
        return crate::starting_refusal(&state);
    };
    let turn = state.router.join(&shown, &JoinOpts::default());
    // Python's `_take_turn` ends with `self.svc = self.turn.replica`, and the load runs on it.
    let outcome = handler_raw::blocking(|| {
        handler_raw::wait_for_turn(&state.router, &turn)
            .and_then(|()| state.router.load(&turn.replica()))
    });
    state.router.leave(&turn);
    match outcome {
        Ok(()) => (StatusCode::OK, Json(json!({ "status": "loaded" }))).into_response(),
        Err(failure) => load_failure_response(&failure, state.router.stopping()),
    }
}

/// POST /unload (handler.py:608-615): unload the shown model between requests. A busy model is
/// a 409; the rest answers its status.
pub async fn unload(State(state): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    if let Some(response) = foreign_page_refusal(&state, &headers, "/unload") {
        return response;
    }
    if let Some(response) = own_page_refusal(&headers, "/unload") {
        return response;
    }
    if let Some(response) = control_body_refusal(&headers, &body) {
        return response;
    }
    let Some(shown) = state.router.shown() else {
        // Python reads `.unload` off `None` here; the starting refusal stands in for it.
        return crate::starting_refusal(&state);
    };
    match handler_raw::blocking(|| state.router.unload(&shown, None)) {
        Ok(outcome) => {
            let code = if outcome == "busy" {
                StatusCode::CONFLICT
            } else {
                StatusCode::OK
            };
            (code, Json(json!({ "status": outcome.status }))).into_response()
        }
        Err(failure) => control_failure_response(&failure, state.router.stopping()),
    }
}

/// POST /sleep and POST /wake (handler.py:642-660), shared: every loaded model sleeps or wakes
/// (`sleep_control`), or the named one does, as idle-sleep does (`sleep_model`).
async fn sleep_wake(state: &Arc<AppState>, headers: &HeaderMap, body: &[u8], wake: bool) -> Response {
    let path = if wake { "/wake" } else { "/sleep" };
    if let Some(response) = foreign_page_refusal(state, headers, path) {
        return response;
    }
    if let Some(response) = own_page_refusal(headers, path) {
        return response;
    }
    if let Some(response) = body_limit_refusal(body) {
        return response;
    }
    let request = match parse_control_object(body) {
        Ok(request) => request,
        Err(response) => return response,
    };
    // handler.py:643-644: an empty object, or exactly `{"model": NAME}`.
    let shaped = request.as_object().is_some_and(|object| {
        object.is_empty() || (object.len() == 1 && object.contains_key("model"))
    });
    if !shaped {
        return invalid_request("send an empty JSON object, or {\"model\": NAME}");
    }
    let outcome = match request.get("model") {
        Some(value) => {
            // handler.py:645-652: one model, as idle-sleep does: its next request wakes it. A
            // name that is not a string resolves to no service (Python's `service_for`); a
            // `null` one goes to the only model configured, as `service_for(None)` does. The
            // registry wait stands for the non-string name, which Python's `await_model` cannot
            // match either.
            if let Some(name) = value.as_str() {
                if let Err(failure) = handler_raw::blocking(|| state.router.await_model(name)) {
                    return handler_raw::server_failure_response(&failure, state.router.stopping());
                }
            }
            let resolved = match value {
                Value::String(_) => value.as_str().map(|name| state.router.service_for(Some(name))),
                Value::Null => Some(state.router.service_for(None)),
                _ => Some(Ok(None)),
            };
            let target = match resolved {
                Some(Ok(target)) => target,
                Some(Err(failure)) => {
                    return handler_raw::server_failure_response(&failure, state.router.stopping())
                }
                _ => None,
            };
            let Some(target) = target else {
                return not_found("model not found");
            };
            handler_raw::blocking(|| state.router.sleep_model(&target, wake))
        }
        None => handler_raw::blocking(|| state.router.sleep_control(wake)),
    };
    match outcome {
        Ok(outcome) => outcome_response(&outcome),
        Err(failure) => control_failure_response(&failure, state.router.stopping()),
    }
}

/// POST /sleep: every loaded model sleeps until POST /wake, or the named one does.
pub async fn sleep(State(state): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    sleep_wake(&state, &headers, &body, false).await
}

/// POST /wake: every loaded model wakes, or the named one does.
pub async fn wake(State(state): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    sleep_wake(&state, &headers, &body, true).await
}

/// POST /pause (handler.py:661-670): refuse new requests at once; unload if asked. The pause
/// stands either way — the unload's answer rides along under `unload`.
pub async fn pause(State(state): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    if let Some(response) = foreign_page_refusal(&state, &headers, "/pause") {
        return response;
    }
    if let Some(response) = own_page_refusal(&headers, "/pause") {
        return response;
    }
    if let Some(response) = body_limit_refusal(&body) {
        return response;
    }
    let request = match parse_control_object(&body) {
        Ok(request) => request,
        Err(response) => return response,
    };
    // handler.py:662-663: an empty object, or exactly `{"unload": true|false}`.
    let shaped = request.as_object().is_some_and(|object| {
        object.is_empty() || (object.len() == 1 && object.contains_key("unload"))
    });
    if !shaped {
        return invalid_request("send an empty JSON object, or {\"unload\": true|false}");
    }
    let unload = match request.get("unload") {
        None => false,
        Some(Value::Bool(flag)) => *flag,
        // handler.py:665-666: `req.get("unload", False)` reads a present `null` as not a bool.
        Some(_) => return invalid_request("unload: true or false"),
    };
    match handler_raw::blocking(|| state.router.pause(unload)) {
        Ok(outcome) => {
            let body = if outcome == "paused" {
                json!({ "status": "paused" })
            } else {
                json!({ "status": "paused", "unload": outcome.status })
            };
            (StatusCode::OK, Json(body)).into_response()
        }
        Err(failure) => control_failure_response(&failure, state.router.stopping()),
    }
}

/// POST /v1/load, /v1/unload, /models/load, /models/unload (handler.py:675-706), shared. These
/// are NOT aliases of `/load` and `/unload`: they name a model, answer the model's own
/// `v1_status` with the engine's version, and refuse a busy model with 409 model_busy.
async fn model_control(
    state: &Arc<AppState>,
    headers: &HeaderMap,
    body: &[u8],
    path: &str,
    unload: bool,
) -> Response {
    if let Some(response) = foreign_page_refusal(state, headers, path) {
        return response;
    }
    if let Some(response) = own_page_refusal(headers, path) {
        return response;
    }
    if let Some(response) = body_limit_refusal(body) {
        return response;
    }
    let request = match parse_control_object(body) {
        Ok(request) => request,
        Err(response) => return response,
    };
    // handler.py:676-677: a model still being registered is waited for, bounded.
    let requested = request.get("model").filter(|value| !value.is_null());
    if let Some(value) = requested {
        if let Some(name) = value.as_str() {
            if let Err(failure) = handler_raw::blocking(|| state.router.await_model(name)) {
                return handler_raw::server_failure_response(&failure, state.router.stopping());
            }
        }
    }
    // handler.py:678: the shown model, or the named one's service. A name that is not a string
    // resolves to no service (Python's `service_for`), and so is the caller's 404.
    let target = match requested {
        None => state.router.shown(),
        Some(value) => match value.as_str() {
            Some(name) => match state.router.service_for(Some(name)) {
                Ok(target) => target,
                Err(failure) => return handler_raw::server_failure_response(&failure, state.router.stopping()),
            },
            None => None,
        },
    };
    let Some(target) = target else {
        return not_found("model not found");
    };
    let status = if unload {
        // handler.py:683-686: a busy model refuses the unload with 409 model_busy.
        match handler_raw::blocking(|| state.router.unload(&target, None)) {
            Ok(outcome) if outcome == "busy" => return model_busy_response(),
            Ok(outcome) => outcome.status,
            Err(failure) => return control_failure_response(&failure, state.router.stopping()),
        }
    } else if state.router.is_pooled(&target) || target.loading() {
        // handler.py:687-690: a load in progress: wait for it like any request.
        let turn = state.router.join(&target, &JoinOpts::default());
        let outcome = handler_raw::blocking(|| {
            handler_raw::wait_for_turn(&state.router, &turn).and_then(|()| state.router.load(&target))
        });
        state.router.leave(&turn);
        match outcome {
            Ok(()) => "loaded".to_string(),
            Err(failure) => return handler_raw::server_failure_response(&failure, state.router.stopping()),
        }
    } else {
        // handler.py:691-703: another model's turn: this load waits for it, then takes the
        // service's FIFO without waiting — held or busy reads as 409 model_busy.
        let turn = state.router.join(&target, &JoinOpts::default());
        let outcome = handler_raw::blocking(|| {
            handler_raw::wait_for_turn(&state.router, &turn).and_then(|()| target.control_load())
        });
        state.router.leave(&turn);
        match outcome {
            Ok(()) => "loaded".to_string(),
            Err(failure) if matches!(failure, ServerFailure::ModelBusy(_)) => return model_busy_response(),
            Err(failure) => return handler_raw::server_failure_response(&failure, state.router.stopping()),
        }
    };
    // handler.py:705-706: the status, the model's v1_status, and the engine's version.
    let mut body = Map::new();
    body.insert("status".to_string(), json!(status));
    if let Value::Object(fields) = target.v1_status() {
        for (key, value) in fields {
            body.insert(key, value);
        }
    }
    let engine = state
        .router
        .build()
        .and_then(|build| build.get("version").cloned())
        .unwrap_or(Value::Null);
    body.insert("engine".to_string(), engine);
    (StatusCode::OK, Json(Value::Object(body))).into_response()
}

/// POST /v1/load: load the shown (or named) model, answering its status.
pub async fn v1_load(State(state): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    model_control(&state, &headers, &body, "/v1/load", false).await
}

/// POST /v1/unload: unload the shown (or named) model, answering its status.
pub async fn v1_unload(State(state): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    model_control(&state, &headers, &body, "/v1/unload", true).await
}

/// POST /models/load: the `/v1/load` branch under the console's `/models` prefix.
pub async fn model_load(State(state): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    model_control(&state, &headers, &body, "/models/load", false).await
}

/// POST /models/unload: the `/v1/unload` branch under the console's `/models` prefix.
pub async fn model_unload(State(state): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    model_control(&state, &headers, &body, "/models/unload", true).await
}

/// handler.py:773-782 and 783-793's mappings, shared by /v1/trace and /v1/cache/clear: a 200
/// answer, a 504 no-answer, a 503 dead engine, a 409 refusal — each in the server_error shape.
fn engine_command_response(result: Result<Value, ControlFailure>) -> Response {
    match result {
        Ok(out) => (StatusCode::OK, Json(out)).into_response(),
        Err(ControlFailure::Timeout(message)) => server_error(StatusCode::GATEWAY_TIMEOUT, &message),
        Err(ControlFailure::Engine(failure)) => server_error(StatusCode::SERVICE_UNAVAILABLE, failure.message()),
        Err(ControlFailure::Refused(message)) => server_error(StatusCode::CONFLICT, &message),
        // Python's `RamShort` is a `ValueError`: the 409 clause, like a plain refusal.
        Err(ControlFailure::Ram(ram)) => server_error(StatusCode::CONFLICT, &ram.to_string()),
    }
}

/// POST /v1/trim (handler.py:756-762): move conversations to disk, give RAM back. A busy
/// engine's refusal is a 409 carrying the same body; the engine's death a plain 503; and a
/// refusal the outer `except ValueError` answers as the request's own fault (400) — Python
/// catches nothing else here, so a timeout's graceful 504 stands in for its ride-out.
pub async fn trim(State(state): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    if let Some(response) = foreign_page_refusal(&state, &headers, "/v1/trim") {
        return response;
    }
    if let Some(response) = own_page_refusal(&headers, "/v1/trim") {
        return response;
    }
    if let Some(response) = body_limit_refusal(&body) {
        return response;
    }
    if let Err(response) = parse_control_object(&body) {
        return response;
    }
    match state.router.trim() {
        Ok(out) => {
            let busy = out.get("status").and_then(Value::as_str) == Some("busy");
            let code = if busy { StatusCode::CONFLICT } else { StatusCode::OK };
            (code, Json(out)).into_response()
        }
        Err(ControlFailure::Engine(failure)) => {
            server_error(StatusCode::SERVICE_UNAVAILABLE, failure.message())
        }
        Err(ControlFailure::Refused(message)) => invalid_request(&message),
        // Python's `RamShort` is a `ValueError`: the outer `except ValueError` answers 400.
        Err(ControlFailure::Ram(ram)) => invalid_request(&ram.to_string()),
        Err(ControlFailure::Timeout(message)) => server_error(StatusCode::GATEWAY_TIMEOUT, &message),
    }
}

/// The `/v1/vram` body's refusal line (handler.py:767): `reserve_mib` is the start's (`null`) or
/// a whole number of MiB, 0 or more.
const RESERVE_MIB_MESSAGE: &str =
    "reserve_mib: a whole number of MiB (0 or more), or null for the start's";

/// POST /v1/vram (handler.py:764-772): resize the VRAM reserve — keep `reserve_mib` of VRAM free,
/// `null` for the start's. An applied resize answers 200; a queued one 202 (`pending`), applied
/// when the running requests finish. The engine's death a plain 503; a refusal the outer
/// `except ValueError` answers as the request's own fault (400) — Python catches nothing else
/// here, so a timeout's graceful 504 stands in for its ride-out.
pub async fn vram(State(state): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    if let Some(response) = foreign_page_refusal(&state, &headers, "/v1/vram") {
        return response;
    }
    if let Some(response) = own_page_refusal(&headers, "/v1/vram") {
        return response;
    }
    if let Some(response) = body_limit_refusal(&body) {
        return response;
    }
    let request = match parse_control_object(&body) {
        Ok(request) => request,
        Err(response) => return response,
    };
    // handler.py:765-767: `reserve_mib` is absent or `null` for the start's, else a whole number
    // of MiB, 0 or more — a bool, a float or a non-number is the request's own fault. serde's
    // `is_i64()` reads an integer literal as one and a JSON float (`4096.0`) as not, exactly as
    // Python's `isinstance(r, int)` does.
    let reserve_mib = match request.get("reserve_mib") {
        None | Some(Value::Null) => None,
        Some(Value::Number(figure)) if figure.is_i64() => match figure.as_i64() {
            Some(mib) if mib >= 0 => Some(mib),
            _ => return invalid_request(RESERVE_MIB_MESSAGE),
        },
        Some(_) => return invalid_request(RESERVE_MIB_MESSAGE),
    };
    match state.router.vram(reserve_mib) {
        Ok(out) => {
            // handler.py:770: a queued resize answers 202, an applied one 200.
            let pending = out.get("status").and_then(Value::as_str) == Some("pending");
            let code = if pending { StatusCode::ACCEPTED } else { StatusCode::OK };
            (code, Json(out)).into_response()
        }
        Err(ControlFailure::Engine(failure)) => {
            server_error(StatusCode::SERVICE_UNAVAILABLE, failure.message())
        }
        Err(ControlFailure::Refused(message)) => invalid_request(&message),
        // Python's `RamShort` is a `ValueError`: the outer `except ValueError` answers 400.
        Err(ControlFailure::Ram(ram)) => invalid_request(&ram.to_string()),
        Err(ControlFailure::Timeout(message)) => server_error(StatusCode::GATEWAY_TIMEOUT, &message),
    }
}

/// POST /v1/trace (handler.py:773-782): the shown model's flight recorder dump.
pub async fn trace(State(state): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    if let Some(response) = foreign_page_refusal(&state, &headers, "/v1/trace") {
        return response;
    }
    if let Some(response) = own_page_refusal(&headers, "/v1/trace") {
        return response;
    }
    if let Some(response) = body_limit_refusal(&body) {
        return response;
    }
    if let Err(response) = parse_control_object(&body) {
        return response;
    }
    engine_command_response(state.router.trace())
}

/// POST /v1/cache/clear (handler.py:783-793): empty the conversation cache's RAM and disk tiers.
pub async fn cache_clear(State(state): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    if let Some(response) = foreign_page_refusal(&state, &headers, "/v1/cache/clear") {
        return response;
    }
    if let Some(response) = own_page_refusal(&headers, "/v1/cache/clear") {
        return response;
    }
    if let Some(response) = body_limit_refusal(&body) {
        return response;
    }
    if let Err(response) = parse_control_object(&body) {
        return response;
    }
    engine_command_response(state.router.clear_cache())
}

/// POST /v1/answer_now (handler.py:747-755): ask a running request to end its thinking and
/// answer. Not an own-page route — handler.py's `OWN_PAGE_ROUTES` does not name it — so no
/// own-page gate and no control-body cap apply (handler.py:634's `body_limit` follows
/// `own_what`); only the foreign-page check stands before its body, which is parsed as a JSON
/// object like the other control routes'. A named request takes no session; otherwise the
/// session headers or the body's own `session_id` name it (handler.py:752). A refusal is
/// answered with its own status and body (handler.py:753-754).
pub async fn answer_now(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Some(response) = foreign_page_refusal(&state, &headers, "/v1/answer_now") {
        return response;
    }
    let request = match parse_control_object(&body) {
        Ok(request) => request,
        Err(response) => return response,
    };
    // handler.py:748-750: `request_id` is a string or absent — JSON null reads as absent — and
    // anything else is the request's own fault, which the outer `except ValueError` answers 400.
    let rid = match request.get("request_id") {
        None | Some(Value::Null) => None,
        Some(Value::String(text)) => Some(text.as_str()),
        Some(_) => return invalid_request("request_id: a string"),
    };
    // handler.py:752: `None if rid else self._session_id(req)` — a named request takes no
    // session; otherwise the session headers or the body's own `session_id` name it.
    let session = match rid {
        Some(text) if !text.is_empty() => None,
        _ => handler_raw::session_id_from(&headers, &request, &state.session_headers),
    };
    match state.router.live_answer_now(rid, session.as_deref()) {
        Ok(out) => (StatusCode::OK, Json(out)).into_response(),
        Err(refused) => {
            let status =
                StatusCode::from_u16(refused.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
            (status, Json(refused.body())).into_response()
        }
    }
}
