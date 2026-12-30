#[allow(unused_imports)]
use super::*;

/// The default most a request body may hold, in bytes — Python's `shared.max_payload`
/// (startup.py:30's `256 << 20`). A body larger than this is a 413 before a handler reads it
/// further: the HTTP stack's body limit, as handler_body.rs's module note documents production
/// handlers riding. Production reads the launch's `--max-payload-mib` (data/flags.toml's default
/// 256) through `max_payload_bytes` into `build_router_limited`; this constant is the table's
/// default and what the tests' plain `build_router` rides.
pub(crate) const MAX_PAYLOAD_BYTES: usize = 256 * 1024 * 1024;

/// The server's route table at the default body cap. Test-only: production reads the launch's
/// `--max-payload-mib` through `max_payload_bytes` into `build_router_limited`.
#[cfg(test)]
pub(crate) fn build_router(state: Arc<AppState>) -> Router {
    build_router_limited(state, MAX_PAYLOAD_BYTES)
}

/// [`build_router`] with the stack's body cap set explicitly: Python's `shared.max_payload`
/// (server.py:652's `a.max_payload_mib << 20`), which the launch's `--max-payload-mib` sets and
/// `max_payload_bytes` refuses under 1 MiB.
///
/// The server's route table. A request no route — or no method on a route — claimed is answered by
/// [`unrouted_fallback`], which mirrors handler.py's `do_GET`/`do_POST` tails (405/501/404). Each
/// route carries it as its method fallback so a wrong method on a known path gets the same JSON
/// refusal a client would see for an unknown path, rather than axum's bare 405.
pub(crate) fn build_router_limited(state: Arc<AppState>, max_payload: usize) -> Router {
    let routed = Router::new()
        .route("/health", get(health).fallback(unrouted_fallback))
        // handler.py:506's alias: `/api/health` is the same health check under the API's name.
        .route("/api/health", get(health).fallback(unrouted_fallback))
        .route("/v1/models", get(list_models).fallback(unrouted_fallback))
        .route("/models", get(list_models).fallback(unrouted_fallback))
        // OpenAI's model retrieve (handler.py's `_one_model`): the row the list has for this id,
        // else OpenAI's 404. The name is re-derived from the raw path in the handler, as the
        // asset routes re-derive theirs.
        .route("/v1/models/{*name}", get(one_model).fallback(unrouted_fallback))
        .route("/models/{*name}", get(one_model).fallback(unrouted_fallback))
        // The API's own document and the two documentation pages handler.py's `do_GET` answers
        // publicly, plus the version stub that lets a client believe it is talking to KoboldCpp.
        .route("/openapi.json", get(openapi_json).fallback(unrouted_fallback))
        .route("/docs", get(docs_html).fallback(unrouted_fallback))
        .route("/redoc", get(redoc_html).fallback(unrouted_fallback))
        .route("/api/extra/version", get(extra_version).fallback(unrouted_fallback))
        // The console: its shell at "/" and "/api-monitor", and its static files under /fonts/ and
        // /web/. handler.py answers all of these publicly.
        .route("/", get(console_index).fallback(unrouted_fallback))
        .route("/api-monitor", get(console_index).fallback(unrouted_fallback))
        .route("/fonts/{*name}", get(font_asset).fallback(unrouted_fallback))
        .route("/web/{*name}", get(web_asset).fallback(unrouted_fallback))
        // The request monitor: its records over every model, and the clear that forgets the
        // finished ones. handler.py answers the read authorised like the other /api/ routes and
        // gates the clear as an own-page control route with the control-body cap.
        .route("/api/monitor", get(handler_console::monitor_data).fallback(unrouted_fallback))
        .route(
            "/api/monitor/clear",
            post(handler_console::monitor_clear).fallback(unrouted_fallback),
        )
        // The costing controls: set the shown model's prices and move its totals aside. handler.py
        // gates both as own-page routes read through the plain body cap.
        .route("/api/pricing", post(handler_console::pricing).fallback(unrouted_fallback))
        .route(
            "/api/totals-reset",
            post(handler_console::totals_reset).fallback(unrouted_fallback),
        )
        // The console's config editor: read/check/merge/save, all POSTs of the server's own page
        // (handler.py:640-641 dispatches every /api/config/<what> to `_config_text`, and anything
        // the dispatch names under that prefix that is not read/check/merge falls through to the
        // save there too).
        .route(
            "/api/config/read",
            post(handler_console::config_editor).fallback(unrouted_fallback),
        )
        .route(
            "/api/config/check",
            post(handler_console::config_editor).fallback(unrouted_fallback),
        )
        .route(
            "/api/config/merge",
            post(handler_console::config_editor).fallback(unrouted_fallback),
        )
        .route(
            "/api/config/save",
            post(handler_console::config_editor).fallback(unrouted_fallback),
        )
        // The console chat's config tool: GET gives what the server was started with (handler.py's
        // `_salty`, 164-180 — authorised like the other /api/ routes, not own-page gated), and the
        // two POSTs propose and save a change to the config file (handler.py:638-639 dispatching
        // to `_salty_change`, handler_pages.py:182-217).
        .route(
            "/api/salty/config",
            get(handler_console::salty_config).fallback(unrouted_fallback),
        )
        .route(
            "/api/salty/propose",
            post(handler_console::salty_change).fallback(unrouted_fallback),
        )
        .route(
            "/api/salty/save",
            post(handler_console::salty_change).fallback(unrouted_fallback),
        )
        // The console chat's read-only docs tools: a BM25 search and a page/section read over the
        // docs/ tree. handler.py's `_salty` answers them, authorised like the other /api/ routes —
        // the gate does that check, as these paths are not public.
        .route("/api/docs/search", get(docs_search).fallback(unrouted_fallback))
        .route("/api/docs/read", get(docs_read).fallback(unrouted_fallback))
        .route("/api/logs", get(api_logs).fallback(unrouted_fallback))
        .route("/api/logs/stream", get(api_logs_stream).fallback(unrouted_fallback))
        .route("/api/state/stream", get(api_state_stream).fallback(unrouted_fallback))
        // The status surface handler.py's `do_GET` answers: the shown model's status and slot
        // rows, the Prometheus/JSON metrics scrape, the `/props` server properties, and the
        // `/v1/status` fold. The gate checks their API key like the other non-public paths, as
        // `_authorized` does in Python.
        .route("/status", get(status_page).fallback(unrouted_fallback))
        .route("/metrics", get(metrics_page).fallback(unrouted_fallback))
        .route("/slots", get(slots_page).fallback(unrouted_fallback))
        .route("/props", get(props_page).fallback(unrouted_fallback))
        .route("/v1/status", get(v1_status_page).fallback(unrouted_fallback))
        // The control surface handler.py's `do_POST` answers: the load/unload, sleep/wake and
        // pause controls, the named-model `/v1/load` family, the VRAM reserve, and the engine's
        // trim/trace/cache commands. The gate checks their API key like the other non-public
        // paths, as `_authorized` does in Python; the handlers enforce the own-page/JSON and
        // control-body gates handler.py's dispatch applies before reading any body.
        .route("/load", post(handler_control::load).fallback(unrouted_fallback))
        .route("/unload", post(handler_control::unload).fallback(unrouted_fallback))
        .route("/sleep", post(handler_control::sleep).fallback(unrouted_fallback))
        .route("/wake", post(handler_control::wake).fallback(unrouted_fallback))
        .route("/pause", post(handler_control::pause).fallback(unrouted_fallback))
        .route("/models/load", post(handler_control::model_load).fallback(unrouted_fallback))
        .route("/models/unload", post(handler_control::model_unload).fallback(unrouted_fallback))
        .route("/v1/load", post(handler_control::v1_load).fallback(unrouted_fallback))
        .route("/v1/unload", post(handler_control::v1_unload).fallback(unrouted_fallback))
        .route("/v1/trim", post(handler_control::trim).fallback(unrouted_fallback))
        .route("/v1/trace", post(handler_control::trace).fallback(unrouted_fallback))
        .route("/v1/cache/clear", post(handler_control::cache_clear).fallback(unrouted_fallback))
        .route("/v1/vram", post(handler_control::vram).fallback(unrouted_fallback))
        // handler.py:747's answer-now control: not an own-page route, so only the foreign-page
        // check stands between a request and its body (handler_control.rs documents the rest).
        .route("/v1/answer_now", post(handler_control::answer_now).fallback(unrouted_fallback))
        .route(
            "/v1/chat/completions",
            post(openai::chat_completions).fallback(unrouted_fallback),
        )
        .route("/v1/responses", post(responses::responses).fallback(unrouted_fallback))
        .route("/v1/messages", post(anthropic::messages).fallback(unrouted_fallback))
        .route("/v1/completions", post(handler_raw::completions).fallback(unrouted_fallback))
        .route(
            "/v1/messages/count_tokens",
            post(handler_raw::count_tokens).fallback(unrouted_fallback),
        )
        .route("/tokenize", post(handler_raw::tokenize).fallback(unrouted_fallback))
        .route("/detokenize", post(handler_raw::detokenize).fallback(unrouted_fallback))
        .route("/api/extra/tokencount", post(handler_raw::tokencount).fallback(unrouted_fallback))
        .route("/apply-template", post(handler_raw::apply_template).fallback(unrouted_fallback))
        .route(
            "/api/v1/generate",
            post(handler_raw::kobold_generate).fallback(unrouted_fallback),
        )
        .route(
            "/api/extra/generate/stream",
            post(handler_raw::kobold_generate_stream).fallback(unrouted_fallback),
        )
        .fallback(unrouted_fallback)
        .with_state(state.clone());
    // The gate wraps the WHOLE routed app, not each route, so the target normalisation it does
    // lands before axum matches a path — the way handler.py's `do_GET`/`do_POST` open with
    // `request_path(self.path)` before dispatch. An empty shell hands every request to this one
    // fallback service, so `build_router` still returns a `Router` that `axum::serve` and the
    // tests both accept.
    Router::<()>::new()
        .fallback_service(routed)
        .layer(middleware::from_fn_with_state(state, gate))
        // The stack's body limit: a request body past Python's `max_payload` is a 413 at extraction,
        // before a handler reads it (handler_body.rs's module note). Python enforces the same cap in
        // `handler_body.py`'s `_body` and refuses with a 413 there.
        .layer(DefaultBodyLimit::max(max_payload))
}

/// The answer to a request no route (or no method on a route) claimed, mirroring the tails of
/// handler.py's `do_GET` and `do_POST`: a 405 naming the method for a non-POST on a POST-only
/// route, a 501 for an unserved OpenAI family, and a 404 otherwise (an unknown `/v1/` path in
/// OpenAI's own shape for a POST). The target is normalised first, as handler.py's `request_path`
/// does. Used both as the router's fallback and as each route's method fallback.
pub(crate) async fn unrouted_fallback(req: Request) -> Response {
    let path = handler_routes::request_path(req.uri().path());
    refusal_response(&handler_routes::unrouted(req.method().as_str(), path))
}

/// A [`handler_routes::Refusal`] as an axum response: the JSON body, `application/json`, and any
/// extra headers (the 405's `Allow: POST`).
pub(crate) fn refusal_response(refusal: &handler_routes::Refusal) -> Response {
    let body = serde_json::to_vec(&refusal.body).expect("a refusal body serialises");
    let mut res = Response::new(Body::from(body));
    *res.status_mut() = StatusCode::from_u16(refusal.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let headers = res.headers_mut();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
    for (name, value) in &refusal.headers {
        if let (Ok(name), Ok(value)) = (HeaderName::from_bytes(name.as_bytes()), HeaderValue::from_str(value)) {
            headers.insert(name, value);
        }
    }
    res
}

/// The gate every request passes through before a route sees it, mirroring what handler.py's
/// `do_OPTIONS`, `do_GET` and `do_POST` do before they dispatch: answer a CORS preflight, refuse an
/// unauthorised request, then attach the CORS headers onto the answer. The dispatch itself (which
/// page or API route serves the path) stays axum's; this adds only the two things every request
/// shares. It wraps the whole router, so a request the fallback refuses is gated too.
pub(crate) async fn gate(State(state): State<Arc<AppState>>, mut req: Request, next: Next) -> Response {
    let headers = req.headers().clone();
    let method = req.method().clone();
    let uri = req.uri().clone();

    // A preflight carries no credentials, so it is never checked against the API key (handler.py's
    // `do_OPTIONS`): it is answered with the CORS headers and nothing else.
    if method == Method::OPTIONS {
        return preflight(&state, &uri, &headers);
    }

    // The API key check. handler.py checks it once at the top of `do_POST` (every POST) and per
    // route in `do_GET` (every route but the page and its health checks); over the routes this
    // server serves the effect is the same — a POST always, a non-public GET.
    if needs_auth(&method, handler_routes::request_path(uri.path())) {
        let refusal = handler_routes::unauthorized(
            &state.api_key,
            headers.get(header::AUTHORIZATION).and_then(|value| value.to_str().ok()),
            headers.get("x-api-key").and_then(|value| value.to_str().ok()),
        );
        if let Some(refusal) = refusal {
            return refusal_response(&refusal);
        }
    }

    // handler.py's dispatch normalises the target before it matches any route — `do_GET` and
    // `do_POST` open with `path = request_path(self.path)`, which drops the query, a trailing
    // slash and the /v1/v1 alias — so every route sees the normalised path. This gate wraps the
    // whole router, so the rewrite lands before axum matches: "/v1/models/" reads the list
    // route, as it does in Python. The captured `uri` stays the raw target, as the CORS target
    // is Python's `self.path`.
    let normalized = handler_routes::request_path(uri.path());
    if normalized != uri.path() {
        let target = match uri.query() {
            Some(query) => format!("{normalized}?{query}"),
            None => normalized.to_string(),
        };
        if let Ok(rebuilt) = target.parse::<Uri>() {
            *req.uri_mut() = rebuilt;
        }
    }

    let mut res = next.run(req).await;
    attach_cors(&state, &uri, &headers, &mut res);
    res
}

/// The answer to a CORS preflight (handler.py's `do_OPTIONS`): 204 with the CORS headers, or a 404
/// when the surface does not serve the path. One socket serves every path, so the 404 is only
/// reachable once the API and web listeners are split.
pub(crate) fn preflight(state: &Arc<AppState>, uri: &Uri, headers: &HeaderMap) -> Response {
    if !handler_routes::serves(handler_routes::request_path(uri.path()), None) {
        let body = serde_json::to_vec(&json!({ "error": { "message": "not found" } })).expect("a body serialises");
        let mut res = Response::new(Body::from(body));
        *res.status_mut() = StatusCode::NOT_FOUND;
        res.headers_mut()
            .insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
        return res;
    }
    let mut res = Response::new(Body::empty());
    *res.status_mut() = StatusCode::NO_CONTENT;
    attach_cors(state, uri, headers, &mut res);
    res.headers_mut()
        .insert(header::CONTENT_LENGTH, HeaderValue::from_static("0"));
    res
}

/// Attach the CORS headers handler.py's `_cors` produces onto an answer, for the origins this server
/// serves. The split-page origin decision is false while one socket answers every path (handler.py's
/// `_split_page` needs the API surface); the target's query is stripped inside `cors_headers`.
pub(crate) fn attach_cors(state: &Arc<AppState>, uri: &Uri, headers: &HeaderMap, res: &mut Response) {
    let target = uri.path_and_query().map(|pq| pq.as_str()).unwrap_or_else(|| uri.path());
    let Some(cors) = handler_routes::cors_headers(
        target,
        headers.get(header::ORIGIN).and_then(|value| value.to_str().ok()),
        &state.cors_origins,
        false,
        headers
            .get("access-control-request-headers")
            .and_then(|value| value.to_str().ok()),
    ) else {
        return;
    };
    let out = res.headers_mut();
    for (name, value) in cors {
        if let (Ok(name), Ok(value)) = (HeaderName::from_bytes(name.as_bytes()), HeaderValue::from_str(&value)) {
            out.insert(name, value);
        }
    }
}

/// Whether a request must carry the API key: every POST (handler.py's `do_POST` authorises once at
/// its top, before any route) and every non-public GET (its `do_GET` authorises each route but the
/// page, its assets, the health checks, the API's own document and the version stub). The tail a GET
/// falls off — the 404 and 405 — is not checked in handler.py; requiring the key for it too is the
/// one deviation here, and it only shows when a key is set and a client probes an unknown path.
pub(crate) fn needs_auth(method: &Method, path: &str) -> bool {
    method == Method::POST || !public_path(path)
}

/// The paths `do_GET` answers without an API key: the page and its assets, the health checks, the
/// API's own document, and the version stub (handler.py's public `do_GET` branches).
pub(crate) fn public_path(path: &str) -> bool {
    matches!(
        path,
        ""
            | "/api-monitor"
            | "/health"
            | "/api/health"
            | "/api/extra/version"
            | "/openapi.json"
            | "/docs"
            | "/redoc"
    ) || path.starts_with("/fonts/")
        || path.starts_with("/web/")
}

