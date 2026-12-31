#[allow(unused_imports)]
use super::*;

/// handler.py's `/health`: the server's health and the model it is showing. `loaded`, `loading`,
/// `model` and `max_context` are the shown service's own state (Python's `router.shown()`), not a
/// guess from the configured model list — a model whose engine has ended reads `loaded: false`, and
/// a load under way reads `loading: true` (review item 4). With no service shown, nothing is loaded.
pub(crate) async fn health(State(state): State<Arc<AppState>>) -> Response {
    handler_raw::blocking(|| {
        let shown = state.router.shown();
        let body = match &shown {
            Some(svc) => json!({
                "status": "ok",
                "service": SERVICE_NAME,
                "loaded": svc.loaded(),
                "loading": svc.loading(),
                "model": svc.model(),
                "max_context": svc.engine_max_context(),
            }),
            None => json!({
                "status": "ok",
                "service": SERVICE_NAME,
                "loaded": false,
                "loading": false,
                "model": null,
                "max_context": 0,
            }),
        };
        // handler.py:517-524: `--health-loading 503` — a proxy in front takes any 200 as ready, so
        // the load answers 503 with the progress the web page reads, in the shape it reads. Python's
        // base body also carries `percent` (handler.py:514); this port's base body is the slimmer
        // one it has always answered, and the 503 carries the progress as `progress`.
        if state.health_loading_503 {
            if let Some(svc) = &shown {
                if svc.loading() {
                    // Python's message map (handler.py:519-520) keys the load's kind; the "ngram"
                    // kind has no Rust LoadKind yet, so it reads as the default below — as Python's
                    // `.get(kind, default)` would for any kind outside its map.
                    let load = svc.load_progress();
                    let kind = load
                        .as_ref()
                        .and_then(|l| l.get("kind"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let message = match kind {
                        "ngram" => "loading the n-gram table",
                        "wake" => "waking the model",
                        _ => "loading the model's weights",
                    };
                    let pct = load
                        .as_ref()
                        .and_then(|l| l.get("percent"))
                        .and_then(Value::as_f64);
                    let mut body = body;
                    body["status"] = json!("loading");
                    body["progress"] = match pct {
                        Some(p) => json!(p / 100.0),
                        None => Value::Null,
                    };
                    body["message"] = json!(message);
                    let mut response = (StatusCode::SERVICE_UNAVAILABLE, Json(body)).into_response();
                    response.headers_mut().insert(
                        header::RETRY_AFTER,
                        HeaderValue::from_str(&crate::startup::RETRY_AFTER_S.to_string())
                            .expect("a Retry-After number"),
                    );
                    return response;
                }
            }
        }
        Json(body).into_response()
    })
}

/// handler.py's `/v1/models` and `/models`: every configured model's row. "data" is the OpenAI
/// list shape; "models" is what newer Codex builds decode. The rows are the router's: each
/// service's `model_entry` with its load status.
pub(crate) async fn list_models(State(state): State<Arc<AppState>>) -> Json<Value> {
    let models = handler_raw::blocking(|| state.router.models());
    Json(json!({ "object": "list", "data": models, "models": models }))
}

/// handler.py's `_logs`: GET /api/logs?after=<id>&limit=<n> — the newest ring lines after that
/// id, and the newest id. The window query is [`handler_pages::log_window`]'s; the ring is read
/// with `since`, its cursor `after or 0`. The API key gates this route at the request gate.
pub(crate) async fn api_logs(State(state): State<Arc<AppState>>, req: Request) -> Json<Value> {
    let (after, limit) = handler_pages::log_window(req.uri().query());
    let (lines, last) = handler_raw::blocking(|| state.logs.since(after.unwrap_or(0), limit as usize));
    Json(json!({
        "lines": serde_json::to_value(&lines).expect("log lines serialize"),
        "last": last,
    }))
}

/// How long a quiet log stream stays quiet before an SSE comment, in seconds. Python's `>= 10`.
pub(crate) const LOG_STREAM_HEARTBEAT_S: u64 = 10;

/// The `/api/logs/stream` producer: Python's `stream_logs` loop. The ring's current window goes out
/// immediately as an `event: logs` frame, then waits on [`logbuf::LogBuffer::subscribe`] so new lines
/// push without polling and without lost wakeups. Every [`LOG_STREAM_HEARTBEAT_S`] seconds of quiet
/// sends an SSE comment.
pub(crate) async fn run_log_stream(
    logs: Arc<logbuf::LogBuffer>,
    permit: tokio::sync::OwnedSemaphorePermit,
    after: Option<i64>,
    limit: i64,
    instance: Option<String>,
    tx: tokio::sync::mpsc::Sender<Result<axum::response::sse::Event, std::convert::Infallible>>,
) {
    let _permit = permit; // one stream slot, held for the life of the stream
    let mut after = after;
    let mut instance = instance;
    let mut initial = true;
    let mut heartbeat = std::time::Instant::now();
    let mut rx = logs.subscribe();
    loop {
        let _ = *rx.borrow_and_update();
        let snapshot = logs.snapshot(after, limit as usize, instance.as_deref());
        if initial || !snapshot.lines.is_empty() || snapshot.reset {
            let event = axum::response::sse::Event::default()
                .event("logs")
                .data(serde_json::to_string(&snapshot).unwrap_or_default());
            if tx.send(Ok(event)).await.is_err() {
                break; // the client is gone
            }
            after = Some(snapshot.next);
            instance = Some(snapshot.instance_id);
            initial = false;
            heartbeat = std::time::Instant::now();
            continue;
        }
        let wait = std::time::Duration::from_secs(LOG_STREAM_HEARTBEAT_S)
            .saturating_sub(heartbeat.elapsed());
        match tokio::time::timeout(wait, rx.changed()).await {
            Ok(Ok(())) => {}
            Ok(Err(_)) => break,
            Err(_) => {
                let beat = axum::response::sse::Event::default().comment("heartbeat");
                if tx.send(Ok(beat)).await.is_err() {
                    break;
                }
                heartbeat = std::time::Instant::now();
            }
        }
    }
}

/// logs.py's `stream_logs`: GET /api/logs/stream — a server-sent-events feed of the ring. The query is
/// validated strictly ([`handler_pages::log_stream_query`]); one of the ring's
/// [`logbuf::LOG_STREAM_SLOTS`] stream slots is taken (a 503 when all are busy); then `event: logs`
/// frames stream until the client disconnects. The API key gates this route at the request gate, as
/// it does `/api/logs`.
pub(crate) async fn api_logs_stream(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let (after, limit, instance) = match handler_pages::log_stream_query(req.uri().query()) {
        Ok(parsed) => parsed,
        Err(message) => {
            return json_status_response(
                StatusCode::BAD_REQUEST,
                &json!({ "error": { "message": message } }),
            )
        }
    };
    let Some(permit) = state.logs.try_acquire_client() else {
        return json_status_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &json!({ "error": { "message": "Too many log streams (maximum 8)" } }),
        );
    };
    let (tx, rx) = tokio::sync::mpsc::channel(64);
    let logs = state.logs.clone();
    tokio::spawn(run_log_stream(logs, permit, after, limit, instance, tx));
    let sse = axum::response::sse::Sse::new(tokio_stream::wrappers::ReceiverStream::new(rx));
    axum::response::IntoResponse::into_response(sse)
}

/// ui_state.py's `stream_state` producer loop: wait for the publisher's version to advance, then
/// send the current frame as `event: state` — or an SSE comment once [`ui_state::STATE_HEARTBEAT_S`]
/// seconds pass without one, so the connection stays alive. The loop ends when the client is gone
/// (`send` fails once the receiver is dropped) or the publisher is closed; the `permit` (one of the
/// stream slots) is held until then. Python's `state.cv` wait has no direct counterpart: the
/// publisher's `watch` channel carries the version, and [`ui_state::UIState::is_stopped`] is
/// Python's `stop` event.
pub(crate) async fn run_state_stream(
    ui_state: Arc<ui_state::UIState>,
    permit: tokio::sync::OwnedSemaphorePermit,
    tx: tokio::sync::mpsc::Sender<Result<axum::response::sse::Event, std::convert::Infallible>>,
) {
    let _permit = permit; // one stream slot, held for the life of the stream
    let mut rx = ui_state.subscribe();
    ui_state.start(); // Python's `state.start()`: spawn the publisher unless it is running.
    let mut version = 0u64; // the client-local `version`, starting at 0 (Python's `version = 0`).
    loop {
        if ui_state.is_stopped() {
            break;
        }
        // Python: `wait_for(lambda: stop or version != state.version, timeout=10)`. When the
        // publisher's version already differs, a frame is ready without waiting.
        if rx.borrow().version == version {
            match tokio::time::timeout(
                std::time::Duration::from_secs(ui_state::STATE_HEARTBEAT_S),
                rx.changed(),
            )
            .await
            {
                Ok(Ok(())) => {}
                Ok(Err(_)) => break, // the publisher is gone
                Err(_) => {} // the window elapsed: fall through to the heartbeat
            }
        }
        if ui_state.is_stopped() {
            break;
        }
        let published = rx.borrow_and_update().clone();
        // Python: `(edit_frame if edits else frame) if version != state.version else None`. The
        // `edit_frame` twin is deferred, so an advanced version is always the plain frame.
        let event = if version != published.version {
            version = published.version;
            axum::response::sse::Event::default()
                .event("state")
                .data(&*published.frame_json)
        } else {
            axum::response::sse::Event::default().comment("heartbeat")
        };
        if tx.send(Ok(event)).await.is_err() {
            break; // the client is gone
        }
    }
}

/// ui_state.py's `stream_state`: GET /api/state/stream — a server-sent-events feed of the console
/// state. One of the publisher's [`ui_state::STATE_STREAM_SLOTS`] stream slots is taken (a 503 when
/// all are busy); then versioned `event: state` frames stream until the client disconnects. The API
/// key gates this route at the request gate, as it does `/api/logs`. Python's `edits` flag — which
/// selects the `config_restart` frame for a client that may edit the config — waits on
/// `config_text`, which is not wired up yet.
pub(crate) async fn api_state_stream(State(state): State<Arc<AppState>>) -> Response {
    let router = state.router.clone();
    let ui_state = state
        .ui_state
        .get_or_init(|| Arc::new(ui_state::UIState::new(router)))
        .clone();
    let Some(permit) = ui_state.try_acquire_client() else {
        return json_status_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &json!({ "error": { "message": "Too many UI streams (maximum 8)" } }),
        );
    };
    let (tx, rx) = tokio::sync::mpsc::channel(64);
    tokio::spawn(run_state_stream(ui_state, permit, tx));
    let sse = axum::response::sse::Sse::new(tokio_stream::wrappers::ReceiverStream::new(rx));
    axum::response::IntoResponse::into_response(sse)
}

/// handler.py's `_one_model`: OpenAI's model retrieve (GET /v1/models/{id}) — the row the list has
/// for this id, else OpenAI's 404. The name is taken from the raw path the way handler.py takes
/// it (split at "/models/", `unquote`d, slashes trimmed), and a trailing slash reads the list, as
/// Python's dispatch does after `request_path` normalises the target.
pub(crate) async fn one_model(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let path = handler_routes::request_path(req.uri().path());
    if path == "/v1/models" || path == "/models" {
        let models = handler_raw::blocking(|| state.router.models());
        return json_status_response(
            StatusCode::OK,
            &json!({ "object": "list", "data": models, "models": models }),
        );
    }
    let Some(name) = path.splitn(2, "/models/").nth(1) else {
        return not_found_response();
    };
    let name = handler_routes::path_unquote(name).trim_matches('/').to_string();
    let row = handler_raw::blocking(|| {
        state.router.models().into_iter().find(|row| {
            row.get("id").and_then(Value::as_str) == Some(name.as_str())
        })
    });
    match row {
        Some(row) => json_status_response(StatusCode::OK, &row),
        None => json_status_response(StatusCode::NOT_FOUND, &handler_pages::model_row_missing(&name)),
    }
}

/// handler.py's `/openapi.json`: the API's own OpenAPI 3.1 document. The engine build version that
/// `router.build()` carries in handler.py lands with the Router; until then the document reports the
/// "0" fallback that `spec(None)` gives — exactly what Python answers when the server read no build.
pub(crate) async fn openapi_json() -> Response {
    static SPEC_BYTES: std::sync::LazyLock<axum::body::Bytes> = std::sync::LazyLock::new(|| {
        axum::body::Bytes::from(
            serde_json::to_vec(&openapi::spec(None)).expect("openapi spec serialises"),
        )
    });
    let mut res = Response::new(Body::from(SPEC_BYTES.clone()));
    *res.status_mut() = StatusCode::OK;
    res.headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
    res
}

/// handler.py's `/api/extra/version`: a stub that lets a client believe it is talking to KoboldCpp.
pub(crate) async fn extra_version() -> Json<Value> {
    Json(json!({ "result": "KoboldCpp", "version": "1.122.1-basalt-raw" }))
}

/// handler.py's `/docs`: the Swagger UI page, which loads the spec over a relative URL.
pub(crate) async fn docs_html() -> Response {
    html_response(&openapi::docs_page("/docs"))
}

/// handler.py's `/redoc`: the ReDoc page, which loads the spec over a relative URL.
pub(crate) async fn redoc_html() -> Response {
    html_response(&openapi::docs_page("/redoc"))
}

/// handler.py's `_html`: a page of this server. Another site's page may not frame it — its buttons
/// control the model — so the CSP names only this server's own origin and the trusted origins. No
/// flag sets the trusted origins yet, so they are empty here as `shared.trusted_origins` is in Python.
pub(crate) fn html_response(body: &str) -> Response {
    let mut res = Response::new(Body::from(body.to_string()));
    *res.status_mut() = StatusCode::OK;
    let headers = res.headers_mut();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("text/html; charset=utf-8"));
    let csp = security::frame_ancestors(&[]);
    headers.insert(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_str(&csp).expect("the frame-ancestors CSP is a header value"),
    );
    headers.insert(
        header::CONTENT_LENGTH,
        HeaderValue::from_str(&body.len().to_string()).expect("a byte length is a number"),
    );
    res
}

/// handler.py's `/fonts/<name>`: the console's fonts. See [`asset_response`].
pub(crate) async fn font_asset(req: Request) -> Response {
    handler_raw::blocking(|| asset_response(&req, "fonts"))
}

/// handler.py's `/web/<name>`: the console's stylesheets, scripts and images. See [`asset_response`].
pub(crate) async fn web_asset(req: Request) -> Response {
    handler_raw::blocking(|| asset_response(&req, "web"))
}

/// One static-asset answer, mirroring handler.py's `/fonts/` and `/web/` do_GET branches. The name is
/// re-derived from the *normalised* request path (trailing slashes stripped, as `request_path` does),
/// so the checks handler.py makes — no path separator, a known extension, the file on disk — are the
/// ones applied, and a path that loses its prefix to normalisation is the 404 its fall-through gives.
pub(crate) fn asset_response(req: &Request, kind: &str) -> Response {
    let prefix = if kind == "fonts" { "/fonts/" } else { "/web/" };
    let path = handler_routes::request_path(req.uri().path());
    let Some(name) = path.strip_prefix(prefix) else {
        return not_found_response();
    };
    let base = config::root().join("serve").join("web");
    let file = if kind == "fonts" {
        base.join("fonts").join(name)
    } else {
        base.join(name)
    };
    let Some((content_type, cache_control)) = handler_routes::asset(kind, name, file.is_file()) else {
        return not_found_response();
    };
    match std::fs::read(&file) {
        Ok(body) => {
            let len = body.len();
            let mut res = Response::new(Body::from(body));
            *res.status_mut() = StatusCode::OK;
            let headers = res.headers_mut();
            headers.insert(
                header::CONTENT_TYPE,
                HeaderValue::from_str(content_type).expect("an asset content type is a header value"),
            );
            headers.insert(header::CACHE_CONTROL, HeaderValue::from_static(cache_control));
            headers.insert(header::CONTENT_LENGTH, HeaderValue::from(len));
            res
        }
        // It was a file a moment ago; losing that race is a harmless 404.
        Err(_) => not_found_response(),
    }
}

/// handler.py's console shell, served at "/" and "/api-monitor": `index.html`. On the single socket
/// this server runs, no API-origin script is injected — that belongs to the split-port web listener
/// (`api_origin_script`) and lands with server.py.
pub(crate) async fn console_index() -> Response {
    let file = config::root().join("serve").join("web").join("index.html");
    match handler_raw::blocking(|| std::fs::read(&file)) {
        Ok(body) => html_response(&String::from_utf8_lossy(&body)),
        Err(_) => not_found_response(),
    }
}

/// The 404 handler.py's asset branches and its tail answer an unknown path with.
pub(crate) fn not_found_response() -> Response {
    let body = serde_json::to_vec(&json!({ "error": { "message": "not found" } })).expect("a body serialises");
    let mut res = Response::new(Body::from(body));
    *res.status_mut() = StatusCode::NOT_FOUND;
    res.headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
    res
}

/// handler.py's `_salty` `/api/docs/search`: a BM25 search over the docs tree, wrapped in the
/// `{"results": [...]}` envelope the console's chat tools read. A `DocsError` answers with its own
/// status and `{"error": {"message": ...}}`, as `_salty` does. The API-key gate has already run
/// (handler.py authorises these routes in `do_GET` too); a search names no model, so no engine is
/// touched.
pub(crate) async fn docs_search(req: Request) -> Response {
    let q = handler_routes::first_query_param(req.uri().query(), "q").unwrap_or_default();
    match handler_raw::blocking(|| docs_api::INDEX.search(&q)) {
        Ok(results) => json_status_response(
            StatusCode::OK,
            &json!({ "results": serde_json::to_value(&results).expect("search hits serialise") }),
        ),
        Err(e) => docs_error_response(&e),
    }
}

/// handler.py's `_salty` `/api/docs/read`: one docs page, or one section of it. See [`docs_search`].
pub(crate) async fn docs_read(req: Request) -> Response {
    let path = handler_routes::first_query_param(req.uri().query(), "path").unwrap_or_default();
    let section = handler_routes::first_query_param(req.uri().query(), "section");
    match handler_raw::blocking(|| docs_api::INDEX.read(&path, section.as_deref())) {
        Ok(result) => json_status_response(
            StatusCode::OK,
            &serde_json::to_value(&result).expect("a read result serialises"),
        ),
        Err(e) => docs_error_response(&e),
    }
}

/// A `DocsError` as `_salty` answers it: the error's own status and `{"error": {"message": ...}}`.
pub(crate) fn docs_error_response(e: &docs_api::DocsError) -> Response {
    json_status_response(
        StatusCode::from_u16(e.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
        &json!({ "error": { "message": e.message } }),
    )
}

/// A JSON answer at a chosen status, as handler.py's `_json` produces it: the body as
/// `application/json`. The `_cors` it also attaches is `/v1/`-gated, and these paths are not, so
/// nothing else rides along.
pub(crate) fn json_status_response(status: StatusCode, body: &Value) -> Response {
    let bytes = serde_json::to_vec(body).expect("a body serialises");
    let mut res = Response::new(Body::from(bytes));
    *res.status_mut() = status;
    res.headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
    res
}
