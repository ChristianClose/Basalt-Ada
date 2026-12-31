#[allow(unused_imports)]
use super::*;

struct LeaveGuard<'a> {
    router: &'a crate::router::Router,
    turn: Arc<crate::router::Turn>,
}

impl Drop for LeaveGuard<'_> {
    fn drop(&mut self) {
        handler_raw::blocking(|| self.router.leave(&self.turn));
    }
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
    let Some(shown) = handler_raw::blocking(|| state.router.shown()) else {
        // Python reads `.join` off `None` here (an uncaught AttributeError); the starting
        // refusal stands in for it gracefully.
        return crate::starting_refusal(&state);
    };
    let turn = handler_raw::blocking(|| state.router.join(&shown, &JoinOpts::default()));
    let _leave = LeaveGuard {
        router: &state.router,
        turn: Arc::clone(&turn),
    };
    // Python's `_take_turn` ends with `self.svc = self.turn.replica`, and the load runs on it.
    let outcome = match handler_raw::wait_for_turn_async(&state.router, &turn).await {
        Ok(()) => handler_raw::blocking(|| state.router.load(&turn.replica())),
        Err(failure) => Err(failure),
    };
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
    let Some(shown) = handler_raw::blocking(|| state.router.shown()) else {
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
pub(super) async fn sleep_wake(state: &Arc<AppState>, headers: &HeaderMap, body: &[u8], wake: bool) -> Response {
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
            let resolved = handler_raw::blocking(|| match value {
                Value::String(_) => value.as_str().map(|name| state.router.service_for(Some(name))),
                Value::Null => Some(state.router.service_for(None)),
                _ => Some(Ok(None)),
            });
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
pub(super) async fn model_control(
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
    let target = handler_raw::blocking(|| match requested {
        None => Ok(state.router.shown()),
        Some(value) => match value.as_str() {
            Some(name) => state.router.service_for(Some(name)),
            None => Ok(None),
        },
    });
    let target = match target {
        Ok(target) => target,
        Err(failure) => return handler_raw::server_failure_response(&failure, state.router.stopping()),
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
    } else if handler_raw::blocking(|| state.router.is_pooled(&target) || target.loading()) {
        // handler.py:687-690: a load in progress: wait for it like any request.
        let turn = handler_raw::blocking(|| state.router.join(&target, &JoinOpts::default()));
        let _leave = LeaveGuard {
            router: &state.router,
            turn: Arc::clone(&turn),
        };
        let outcome = match handler_raw::wait_for_turn_async(&state.router, &turn).await {
            Ok(()) => handler_raw::blocking(|| state.router.load(&target)),
            Err(failure) => Err(failure),
        };
        match outcome {
            Ok(()) => "loaded".to_string(),
            Err(failure) => return handler_raw::server_failure_response(&failure, state.router.stopping()),
        }
    } else {
        // handler.py:691-703: another model's turn: this load waits for it, then takes the
        // service's FIFO without waiting — held or busy reads as 409 model_busy.
        let turn = handler_raw::blocking(|| state.router.join(&target, &JoinOpts::default()));
        let _leave = LeaveGuard {
            router: &state.router,
            turn: Arc::clone(&turn),
        };
        let outcome = match handler_raw::wait_for_turn_async(&state.router, &turn).await {
            Ok(()) => handler_raw::blocking(|| target.control_load()),
            Err(failure) => Err(failure),
        };
        match outcome {
            Ok(()) => "loaded".to_string(),
            Err(failure) if matches!(failure, ServerFailure::ModelBusy(_)) => return model_busy_response(),
            Err(failure) => return handler_raw::server_failure_response(&failure, state.router.stopping()),
        }
    };
    // handler.py:705-706: the status, the model's v1_status, and the engine's version.
    let body = handler_raw::blocking(|| {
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
        body
    });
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
pub(super) fn engine_command_response(result: Result<Value, ControlFailure>) -> Response {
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
    match handler_raw::blocking(|| state.router.trim()) {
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
pub(super) const RESERVE_MIB_MESSAGE: &str =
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
    match handler_raw::blocking(|| state.router.vram(reserve_mib)) {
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
    engine_command_response(handler_raw::blocking(|| state.router.trace()))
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
    engine_command_response(handler_raw::blocking(|| state.router.clear_cache()))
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
    match handler_raw::blocking(|| state.router.live_answer_now(rid, session.as_deref())) {
        Ok(out) => (StatusCode::OK, Json(out)).into_response(),
        Err(refused) => {
            let status =
                StatusCode::from_u16(refused.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
            (status, Json(refused.body())).into_response()
        }
    }
}
