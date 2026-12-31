#[allow(unused_imports)]
use super::*;

/// The 503 the starting guard answers while the server has no model registered — Python's
/// `_starting`: a `server_error` naming the start-up progress, with `Retry-After`. handler.py's
/// `@starting_guard` wraps the whole `do_GET`, and the router's `shown` stands in for the
/// `ServerStarting` it raises before a model is registered.
pub(crate) fn starting_refusal(state: &Arc<AppState>) -> Response {
    handler_raw::model_failure_response(&errors::ServerFailure::ServerStarting(
        state.router.starting_text(),
    ))
}

/// handler.py's `/status` (527-555): the shown model's status body — the live-request merge, the
/// elapsed and rate figures and the `started`/`first_token` pop are `ServiceCore::status_body`'s,
/// the port of the logic the handler inlines.
pub(crate) async fn status_page(State(state): State<Arc<AppState>>) -> Response {
    handler_raw::blocking(|| match state.router.shown() {
        Some(svc) => json_status_response(StatusCode::OK, &svc.status_body()),
        None => starting_refusal(&state),
    })
}

/// handler.py's `/slots` (569-571): the shown model's slot rows as a JSON array. The 503 while
/// starting is the same guard as `/status`'s — `router.shown()` raises `ServerStarting` there too.
pub(crate) async fn slots_page(State(state): State<Arc<AppState>>) -> Response {
    handler_raw::blocking(|| match state.router.shown() {
        Some(svc) => {
            let rows = state.router.slot_rows(&svc);
            json_status_response(StatusCode::OK, &Value::Array(rows))
        }
        None => starting_refusal(&state),
    })
}

/// handler.py's `/props` (566-568 → handler_pages.py's `_props`, 25-60): the llama.cpp
/// server-properties body of the shown (or `?model=`-named) model — the generation defaults under
/// llama.cpp's spellings, the slot total, the template and its caps, the modalities and the
/// `basalt` block. The `?model=` 404 and the starting guard read as `/metrics`'s do; the wait for
/// a load in progress and the "not running" 503 are Python's.
pub(crate) async fn props_page(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let name = handler_routes::first_query_param(req.uri().query(), "model");
    handler_raw::blocking(|| {
    // Python: `svc = router.shown() if name is None else router.service_for(name)`.
    let shown = match &name {
        None => state.router.shown(),
        Some(name) => state.router.service_for(Some(name.as_str())).ok().flatten(),
    };
    let Some(svc) = shown else {
        return match &name {
            None => starting_refusal(&state),
            Some(_) => model_not_found(),
        };
    };
    // Python: `if not router.multi: svc.wait_load()` — a load in progress is waited for, not
    // refused; `(GpuBusy, EngineStuck, EngineDied)` with their `EngineStartError`/`EngineSilent`
    // subclasses answers the 503 `server_error` the mapper writes.
    if !state.router.multi() {
        if let Err(failure) = svc.wait_load() {
            return handler_raw::model_failure_response(&failure);
        }
    }
    // Python: `if not svc.loaded() and not getattr(svc.engine, "unloaded", False)` — an engine
    // that ended without being unloaded is not running; this 503 carries no error type.
    if !svc.loaded() && !svc.engine_unloaded() {
        return json_status_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &json!({ "error": { "message": "the engine is not running" } }),
        );
    }
    // The sampling keys `/props` keeps, in Python's filter tuple's order, and the two it renames
    // to llama.cpp's spellings (Python's `names` map).
    const SAMPLING_KEYS: [&str; 9] = [
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "seed",
        "repetition_penalty",
        "presence_penalty",
        "frequency_penalty",
        "penalty_last_n",
    ];
    const RENAMED_SAMPLING: [(&str, &str); 2] = [
        ("repetition_penalty", "repeat_penalty"),
        ("penalty_last_n", "repeat_last_n"),
    ];
    let mut params = Map::new();
    for (key, value) in svc.sampling_defaults() {
        if !SAMPLING_KEYS.contains(&key.as_str()) {
            continue;
        }
        // Python's `names.get(k, k)`: the two renames above, the key itself for the rest.
        let renamed = RENAMED_SAMPLING
            .iter()
            .find(|pair| pair.0 == key.as_str())
            .map_or(key.as_str(), |pair| pair.1);
        params.insert(renamed.to_string(), value);
    }
    // Python: `params["n_predict"] = -1`.
    params.insert("n_predict".to_string(), json!(-1));
    // Python: `version = build["version"] if build else None`; `if version:` reads an absent or
    // empty version as none, so `build_info` stays out and `basalt.version` is null.
    let version = state
        .router
        .build()
        .and_then(|build| build.get("version").cloned())
        .and_then(|value| value.as_str().map(str::to_string))
        .filter(|text| !text.is_empty());
    let video_on = svc.video_on();
    // Python's caps object, serialized under its own field names.
    let caps = serde_json::to_value(svc.chat_template_caps()).expect("the caps are a flat object");
    // Python's dict literal, key for key; the conditional `model_path` and `build_info` and the
    // `basalt` block are inserted below, in their order.
    let mut body = json!({
        "default_generation_settings": {
            "n_ctx": svc.engine_max_context(),
            "params": params,
        },
        "total_slots": state
            .router
            .replicas_for(&svc)
            .iter()
            .map(|replica| replica.slot_stats().total)
            .sum::<i64>(),
        "model_alias": svc.model(),
        "chat_template": svc.template_source(),
        "modalities": { "vision": svc.has_vision(), "video": video_on },
        "models_autoload": svc.supports_restart(),
        "is_sleeping": !svc.loaded(),
        "chat_template_caps": caps,
    })
    .as_object()
    .cloned()
    .unwrap_or_default();
    // Python: `if getattr(svc.engine, "model_path", None): props["model_path"] = ...` — a missing
    // or empty path reads as none.
    if let Some(path) = svc.engine_model_path().filter(|path| !path.is_empty()) {
        body.insert("model_path".to_string(), json!(path));
    }
    // Python: `if version: props["build_info"] = "basalt " + str(version)`.
    if let Some(text) = &version {
        body.insert("build_info".to_string(), json!(format!("basalt {text}")));
    }
    // Python's comment: "video" only where a video can be read — image input on, a model that
    // reads video, FFmpeg found.
    let mut capabilities: Vec<&str> = handler_pages::CAPABILITIES.to_vec();
    if video_on {
        capabilities.push("video");
    }
    body.insert(
        "basalt".to_string(),
        json!({ "version": version, "capabilities": capabilities }),
    );
    json_status_response(StatusCode::OK, &Value::Object(body))
    })
}

/// The 404 an unknown `?model=` answers (handler.py's `{"error": {"message": "model not found"}}`),
/// on both the JSON and the text path.
pub(crate) fn model_not_found() -> Response {
    json_status_response(
        StatusCode::NOT_FOUND,
        &json!({ "error": { "message": "model not found" } }),
    )
}

/// The Prometheus text answer: handler.py's `/metrics` sends `Content-Type: PROM_CT`,
/// `Cache-Control: no-cache` and an explicit `Content-Length` beside the body.
pub(crate) fn prometheus_response(body: &str) -> Response {
    let mut res = Response::new(Body::from(body.to_string()));
    *res.status_mut() = StatusCode::OK;
    let headers = res.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static(prometheus::CONTENT_TYPE),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    headers.insert(header::CONTENT_LENGTH, HeaderValue::from(body.len()));
    res
}

/// handler.py's `/metrics` (465-492): the Prometheus text exposition when the request asks for it
/// (`?format=prometheus` or an Accept header), else the JSON report of one model (`?model=`) or of
/// the shown model combined. An unknown `?model=` is a 404 on both paths; with no model registered
/// the JSON path answers the starting guard's 503, while the text path renders whatever services
/// exist — none: an empty document — as Python's does.
pub(crate) async fn metrics_page(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let query = req.uri().query();
    let name = handler_routes::first_query_param(query, "model");
    let format = handler_routes::first_query_param(query, "format");
    let accept = req
        .headers()
        .get(header::ACCEPT)
        .and_then(|value| value.to_str().ok());

    handler_raw::blocking(|| {
    if prometheus::wants_prometheus(accept, format.as_deref()) {
        // Python: `svcs = [router.service_for(name)]` (a 404 when it misses), else every service.
        let services: Vec<Arc<dyn router::RouterUnit>> = match &name {
            Some(name) => match state.router.service_for(Some(name.as_str())) {
                Ok(Some(svc)) => vec![svc],
                _ => return model_not_found(),
            },
            None => state.router.services(),
        };
        // The router's report seams state the snapshot as JSON; the renderer reads the typed
        // figures, so the bridge parses one back (`PromSnapshot::from_value`).
        let entries: Vec<(Value, prometheus::PromSnapshot)> = state
            .router
            .prom_entries(&services)
            .into_iter()
            .map(|(report, snapshot)| (report, prometheus::PromSnapshot::from_value(&snapshot)))
            .collect();
        prometheus_response(&prometheus::render_prometheus(&entries))
    } else {
        // Python: `shown = router.shown() if name is None else router.service_for(name)`; the
        // `shown` raises `ServerStarting` (the 503 below), `service_for` answers None (the 404).
        let shown = match &name {
            None => state.router.shown(),
            Some(name) => state.router.service_for(Some(name.as_str())).ok().flatten(),
        };
        match shown {
            Some(svc) => {
                let report = state.router.metrics(
                    &svc,
                    &router::MetricsOpts {
                        combined: name.is_none(),
                        ..router::MetricsOpts::default()
                    },
                );
                json_status_response(StatusCode::OK, &report)
            }
            // Python's `shown()` raises before a model is registered; the guard answers the 503.
            None if name.is_none() => starting_refusal(&state),
            None => model_not_found(),
        }
    }
    })
}

/// handler.py's `/v1/status` (572-578): the shown model's `v1_status` folded with the engine's
/// version, the model list, the swap, the start-up registry and the router's extra fields —
/// `{**status, engine, models, swap, **startup, **extra_fields}`, later keys winning. With no
/// service configured the placeholder `{"service": "basalt"}` stands in and a 200 answers:
/// Python's conditional guards `shown()` here, so the starting guard never fires on this route.
pub(crate) async fn v1_status_page(State(state): State<Arc<AppState>>) -> Response {
    handler_raw::blocking(|| {
    let status = if state.router.services().is_empty() {
        json!({ "service": "basalt" })
    } else {
        // Python's `shown()` raises `ServerStarting` before a model is registered; with a service
        // configured the front stands, so the placeholder is the unreachable defensive default.
        state
            .router
            .shown()
            .map(|svc| svc.v1_status())
            .unwrap_or_else(|| json!({ "service": "basalt" }))
    };
    let mut body = status.as_object().cloned().unwrap_or_default();
    // Python's `build["version"] if build else None`.
    body.insert(
        "engine".to_string(),
        state
            .router
            .build()
            .and_then(|build| build.get("version").cloned())
            .unwrap_or(Value::Null),
    );
    body.insert("models".to_string(), Value::Array(state.router.models()));
    body.insert("swap".to_string(), state.router.swap_status());
    if let Some(startup) = state.router.registry_status() {
        body.insert("startup".to_string(), startup);
    }
    if let Some(extra) = state.router.extra_fields().as_object() {
        for (key, value) in extra {
            body.insert(key.clone(), value.clone());
        }
    }
    json_status_response(StatusCode::OK, &Value::Object(body))
    })
}
