#[allow(unused_imports)]
use super::*;

/// A 400 carrying an OpenAI-shaped message. The handler turns it into the error body.
pub(super) fn bad_request(message: &str) -> (StatusCode, String) {
    (StatusCode::BAD_REQUEST, message.to_string())
}

/// The routes that name no model when the request carries none: the shown model's tokenizer or
/// template serves them (Python's handler.py:795 `raw_model_optional`).
pub(super) const RAW_MODEL_OPTIONAL_PATHS: [&str; 7] = [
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
    blocking(|| {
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
    })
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
pub(super) const RAW_SAMPLING_KEYS: [&str; 20] = [
    "temperature", "top_p", "min_p", "top_k", "presence_penalty", "frequency_penalty",
    "repetition_penalty", "penalty_last_n", "seed", "tfs", "typical", "top_a",
    "xtc_threshold", "xtc_probability", "dynatemp_min", "dynatemp_max", "dynatemp_exponent",
    "smoothing_factor", "smoothing_curve", "thinking_temperature",
];

/// The KoboldCpp/Horde aliases `_sampling_from_raw` maps onto the engine's field names.
pub(super) const KOBOLD_SAMPLING_ALIASES: [(&str, &str); 3] = [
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
pub(super) fn tokenize_core(tokenizer: &Tokenizer, request: &Value) -> Result<Value, (StatusCode, String)> {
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
pub(super) fn detokenize_core(tokenizer: &Tokenizer, request: &Value) -> Result<Value, (StatusCode, String)> {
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
pub(super) fn tokencount_core(tokenizer: &Tokenizer, request: &Value) -> Result<Value, (StatusCode, String)> {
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
    match blocking(|| tokenize_core(&tokenizer, &request)) {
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
    match blocking(|| detokenize_core(&tokenizer, &request)) {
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
    match blocking(|| tokencount_core(&tokenizer, &request)) {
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
    let unit = match blocking(|| state.router.service_for(Some(state.models[index].name.as_str()))) {
        Ok(Some(unit)) => unit,
        Ok(None) | Err(_) => return unknown_model_response("/apply-template", requested),
    };
    match blocking(|| unit.apply_template(&request)) {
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
    let unit = match blocking(|| state.router.service_for(Some(state.models[index].name.as_str()))) {
        Ok(Some(unit)) => unit,
        Ok(None) | Err(_) => return unknown_model_response("/v1/messages/count_tokens", requested),
    };
    match blocking(|| unit.count_tokens(&request)) {
        Ok(count) => Json(json!({ "input_tokens": count })).into_response(),
        Err(message) => error_response(StatusCode::BAD_REQUEST, &message),
    }
}
