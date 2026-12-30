#[allow(unused_imports)]
use super::*;

pub(super) const JSON_MEDIA_TYPE: &str = "application/json";

/// The control-body refusal handler_pages.py:73 hard-codes for an oversized `/load` or
/// `/unload` body — the plain error shape, without the API's `type` field.
pub(super) const CONTROL_BODY_LIMITED: &str = "control request body is limited to 64 KiB";

/// handler_body.py:35's `_size_text(CONTROL_BODY_MAX)`: the cap's size in the unit it reads in.
pub(super) fn body_limit_text() -> String {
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

pub(super) fn retry_after(response: Response) -> Response {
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
pub(super) fn foreign_page_refusal(state: &Arc<AppState>, headers: &HeaderMap, path: &str) -> Option<Response> {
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
pub(super) fn control_failure_response(failure: &ControlFailure, stopping: bool) -> Response {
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
pub(super) fn load_failure_response(failure: &ServerFailure, stopping: bool) -> Response {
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
pub(super) fn outcome_response(outcome: &Outcome) -> Response {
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
pub(super) fn model_busy_response() -> Response {
    (
        StatusCode::CONFLICT,
        Json(json!({ "error": { "type": "model_busy", "message": MODEL_BUSY_MESSAGE } })),
    )
        .into_response()
}
