//! The console's state-carrying routes: the request monitor (GET `/api/monitor`, POST
//! `/api/monitor/clear`), the pricing and totals controls, the Salty config tools, the console's
//! config editor and llama.cpp's `/props`. Python is the authority (`serve/handler.py`'s
//! dispatch and `serve/handler_pages.py`'s `_props`/`_salty`/`_salty_change`/`_config_text`);
//! the services they drive — [`crate::monitor`], the pricing and totals fields, the config
//! editor and text editor — are the ported service layer this module wires, not re-implements.
//!
//! The gates are handler.py's dispatch, in its order: the API key (the `gate` middleware in
//! `main.rs`, as `_authorized` does there), then the own-page check for the routes
//! `OWN_PAGE_ROUTES` names ([`crate::handler_control::own_page_refusal`]), then the control-body
//! gate for `/load`, `/unload` and `/api/monitor/clear`, then the 64 KiB-capped body read the
//! other POST routes share. The pure decisions live in [`crate::handler_pages`]; this module is
//! the coupled half that reads the Router and the server's start-up state.
#![allow(dead_code)] // staged: the families below land with their own commits

use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::{ConnectInfo, Request, State};
use axum::http::{HeaderMap, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};

use crate::config_edit::EditError;
use crate::handler_control;
use crate::handler_routes;
use crate::monitor::{self, Monitor};
use crate::router;
use crate::security;
use crate::AppState;

/// The monitors of every configured model, in the router's order (Python's `router.services`).
/// The caller keeps the services alive: the references borrow from them.
fn monitors_of(services: &[Arc<dyn crate::router::RouterUnit>]) -> Vec<&Monitor> {
    services.iter().filter_map(|unit| unit.monitor()).collect()
}

/// GET /api/monitor (handler.py:456-463): the monitor's answer over every configured model —
/// one list of requests, newest first — or the one request `?id=` names, a 404 when no model
/// keeps it. The gate has already checked the API key, as `_authorized` does in Python.
pub async fn monitor_data(State(state): State<Arc<AppState>>, req: Request) -> Response {
    // Python's `(q.get("id") or [None])[0]`: the first `id` value, None when there is none or
    // it is blank (`parse_qs` drops blank values, and `first_query_param` skips them too).
    let request_id = handler_routes::first_query_param(req.uri().query(), "id");
    let services = state.router.services();
    let monitors = monitors_of(&services);
    match monitor::gather(&monitors, request_id.as_deref()) {
        // `gather` answers None only for a named id no model keeps: Python's 404.
        Some(data) => (StatusCode::OK, Json(data)).into_response(),
        None => handler_control::not_found("request not found"),
    }
}

/// POST /api/monitor/clear (handler.py:604-606): forget every model's finished requests; the
/// answer counts those still in flight. The dispatch gates it as an own-page route and reads
/// its body through the control-body cap, discarding it — Python's `_control_body` — so another
/// site's page cannot clear the monitor.
pub async fn monitor_clear(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Some(response) = handler_control::own_page_refusal(&headers, "/api/monitor/clear") {
        return response;
    }
    if let Some(response) = handler_control::control_body_refusal(&headers, &body) {
        return response;
    }
    let services = state.router.services();
    let monitors = monitors_of(&services);
    (StatusCode::OK, Json(monitor::clear(&monitors))).into_response()
}

/// handler.py:709-721's pricing validation: the four cost fields, each absent, null, or a finite
/// non-negative number — a bool, a non-number, a non-finite or a negative one is the request's own
/// fault (Python's `ValueError` → 400). The updates come back in the table's order, which is the
/// order Python's `changed` list carries them in.
pub fn pricing_updates(request: &Value) -> Result<Vec<(String, Option<f64>)>, String> {
    /// The four price fields, in the order handler.py checks them.
    const FIELDS: [&str; 4] = [
        "cost_input_per_million",
        "cost_output_per_million",
        "cost_cache_write_per_million",
        "cost_cache_hit_per_million",
    ];
    let mut updates = Vec::new();
    for field in FIELDS {
        let Some(value) = request.get(field) else { continue };
        if value.is_null() {
            updates.push((field.to_string(), None));
            continue;
        }
        // Python's `isinstance(v, bool) or not isinstance(v, (int, float))`: a bool is not a
        // number here, and neither is a string, a list or an object.
        let number = match value {
            Value::Number(number) => number,
            _ => return Err(format!("{field}: a number or null")),
        };
        let figure = number
            .as_f64()
            .ok_or_else(|| format!("{field}: a number or null"))?;
        if !figure.is_finite() {
            return Err(format!("{field}: a finite number or null"));
        }
        if figure < 0.0 {
            return Err(format!("{field}: a non-negative number or null"));
        }
        updates.push((field.to_string(), Some(figure)));
    }
    Ok(updates)
}

/// POST /api/pricing (handler.py:707-731): set the shown model's prices, rewrite its totals file
/// and answer the totals with the prices folded in. The dispatch gates it as an own-page route and
/// reads its body through the plain body cap — Python's `_body`, not `_control_body`.
pub async fn pricing(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Some(response) = handler_control::own_page_refusal(&headers, "/api/pricing") {
        return response;
    }
    if let Some(response) = handler_control::body_limit_refusal(&body) {
        return response;
    }
    let request = match handler_control::parse_control_object(&body) {
        Ok(request) => request,
        Err(response) => return response,
    };
    let updates = match pricing_updates(&request) {
        Ok(updates) => updates,
        Err(message) => return handler_control::invalid_request(&message),
    };
    // Python reads `router.shown()` before the lock; the starting refusal stands in for the
    // `AttributeError` an empty router would raise, as the other console routes' stand-in does.
    let Some(shown) = state.router.shown() else {
        return crate::starting_refusal(&state);
    };
    let totals = shown.set_pricing(&updates);
    let changed: Vec<&str> = updates.iter().map(|(field, _)| field.as_str()).collect();
    (
        StatusCode::OK,
        Json(json!({ "status": "ok", "changed": changed, "totals": totals })),
    )
        .into_response()
}

/// POST /api/totals-reset (handler.py:733-745): move the shown model's totals file aside, restart
/// its costing window and answer where the old window went. The dispatch gates it as an own-page
/// route and reads its body through the plain body cap, as `/api/pricing` does.
pub async fn totals_reset(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Some(response) = handler_control::own_page_refusal(&headers, "/api/totals-reset") {
        return response;
    }
    if let Some(response) = handler_control::body_limit_refusal(&body) {
        return response;
    }
    if let Err(response) = handler_control::parse_control_object(&body) {
        return response;
    }
    let Some(shown) = state.router.shown() else {
        return crate::starting_refusal(&state);
    };
    match shown.reset_totals() {
        Ok(answer) => (StatusCode::OK, Json(answer)).into_response(),
        // Python's `{"error": "no totals file configured"}` for a service without one.
        Err(router::TotalsResetError::NoFile) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": { "message": "no totals file configured" } })),
        )
            .into_response(),
        // Python's uncaught `OSError` from the rename: an uncaught error leaves the connection,
        // and the ported convention answers it a 500 naming the failure.
        Err(router::TotalsResetError::Io(message)) => {
            handler_control::server_error(StatusCode::INTERNAL_SERVER_ERROR, &message)
        }
    }
}

/// One of the config editor's answers: its `Ok` is the 200 body, and its errors are Python's —
/// a `ValueError` the dispatch's outer clause answers 400, a `Conflict` the route's own 409, and
/// the write's `OSError` the route's own 500 naming the failure.
fn editor_answer(result: Result<Value, EditError>) -> Response {
    match result {
        Ok(value) => (StatusCode::OK, Json(value)).into_response(),
        Err(EditError::Value(message)) => handler_control::invalid_request(&message),
        Err(EditError::Conflict(message)) => (
            StatusCode::CONFLICT,
            Json(json!({ "error": { "message": message } })),
        )
            .into_response(),
        Err(EditError::Io(message)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": { "message": format!("the config file can't be written: {message}") } })),
        )
            .into_response(),
    }
}

/// POST /api/config/<what> (handler.py:640-641 dispatching to handler_pages.py's `_config_text`,
/// 219-260): the console's config editor, all POSTs of the server's own page. `read` gives the
/// file as text, `check` its problems by line — or, with a `target`, the text a change of Salty's
/// would make — `merge` puts an edit on the file as it is now, and anything else the dispatch
/// names saves it, 409 when the file is another one by now. The dispatch gates it as an own-page
/// route read through the control body cap; the peer address the save's `local`/`here` decisions
/// read comes off ConnectInfo, as Python's `self.client_address` does.
pub async fn config_editor(
    State(state): State<Arc<AppState>>,
    peer: ConnectInfo<std::net::SocketAddr>,
    uri: Uri,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Some(response) = handler_control::own_page_refusal(&headers, uri.path()) {
        return response;
    }
    if let Some(response) = handler_control::body_limit_refusal(&body) {
        return response;
    }
    let request = match handler_control::parse_control_object(&body) {
        Ok(request) => request,
        Err(response) => return response,
    };
    // Python's `editor = getattr(shared, "config_text", None)`: a server without the editor
    // answers the 409 before anything else.
    let Some(editor) = state.config_text.as_ref() else {
        return (
            StatusCode::CONFLICT,
            Json(json!({ "error": { "message": "this server's settings are not known" } })),
        )
            .into_response();
    };
    // Python's `here = on_this_machine(self.client_address, self.headers)` and
    // `local = may_save(self.client_address, self.headers, shared.api_key, shared.host_names)`.
    let peer_text = peer.0.ip().to_string();
    let view = security::AxumHeaders(&headers);
    let here = security::on_this_machine(Some(&peer_text), Some(&view));
    let local =
        security::may_save(Some(&peer_text), Some(&view), &state.api_key, &state.host_names);
    // Python's `path.rpartition("/")[2]`: the action names the route.
    let what = uri.path().rsplit_once('/').map_or("", |(_, last)| last);
    match what {
        "read" => editor_answer(editor.read(
            request.get("revision").and_then(Value::as_str),
            local,
        )),
        "check" => {
            if let Some(target) = request.get("target") {
                editor_answer(editor.preview(
                    target,
                    request.get("changes").unwrap_or(&Value::Null),
                    request.get("remove").and_then(Value::as_bool) == Some(true),
                    local,
                ))
            } else {
                editor_answer(editor.check(
                    request.get("text").unwrap_or(&Value::Null),
                    local,
                    here,
                ))
            }
        }
        "merge" => {
            // Python's `change = (req["target"], req.get("changes"), req.get("remove") is True)
            // if "target" in req else None`.
            let base = request.get("base").cloned().unwrap_or(Value::Null);
            let text = request.get("text").cloned().unwrap_or(Value::Null);
            let picks = request.get("picks").cloned().unwrap_or(Value::Null);
            let change = request.get("target").map(|target| {
                (
                    target.clone(),
                    request.get("changes").cloned().unwrap_or(Value::Null),
                    request.get("remove").and_then(Value::as_bool) == Some(true),
                )
            });
            editor_answer(editor.merge(&base, &text, &picks, local, change))
        }
        // Python: anything else the dispatch names under /api/config/ falls through to the save.
        _ => {
            if !local {
                return (
                    StatusCode::FORBIDDEN,
                    Json(json!({ "error": { "message": "without an API key the config can be changed only from a browser on the server's own machine or its private network" } })),
                )
                    .into_response();
            }
            // Python's `if router.registering`: the start still reads the file for its models.
            if state.router.registering() {
                return (
                    StatusCode::SERVICE_UNAVAILABLE,
                    Json(json!({ "error": { "message": "the server is still starting: save again in a moment" } })),
                )
                    .into_response();
            }
            // Python passes `req.get("revision")` through; a missing or non-string one never
            // matches the file's revision, so the empty string — which never matches either —
            // stands in for it.
            let revision = request.get("revision").and_then(Value::as_str).unwrap_or("");
            match editor.save(request.get("text").unwrap_or(&Value::Null), revision, here) {
                Ok(done) => {
                    println!(
                        "[server] {}: edited in the console, the file before is {} (used at the next start)",
                        done["file"].as_str().unwrap_or_default(),
                        done["backup"].as_str().unwrap_or_default(),
                    );
                    (StatusCode::OK, Json(done)).into_response()
                }
                Err(error) => editor_answer(Err(error)),
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// handler.py:709-721's validation as a pure decision: absent fields stay out of the updates,
    /// nulls pass through as None, numbers pass through as figures, and a bool, a non-number,
    /// a non-finite or a negative one is the request's fault with Python's own words.
    #[test]
    fn the_pricing_updates_follow_the_validation() {
        // Absent fields: no updates at all.
        assert_eq!(pricing_updates(&json!({})).unwrap(), Vec::new());
        // Numbers in the table's order, with nulls kept as None.
        let updates = pricing_updates(&json!({
            "cost_cache_hit_per_million": null,
            "cost_input_per_million": 3.0,
            "cost_output_per_million": 0,
        }))
        .unwrap();
        assert_eq!(
            updates,
            vec![
                ("cost_input_per_million".to_string(), Some(3.0)),
                ("cost_output_per_million".to_string(), Some(0.0)),
                ("cost_cache_hit_per_million".to_string(), None),
            ]
        );
        // The refusals, each in Python's words.
        assert_eq!(
            pricing_updates(&json!({ "cost_input_per_million": "3" })).unwrap_err(),
            "cost_input_per_million: a number or null"
        );
        assert_eq!(
            pricing_updates(&json!({ "cost_input_per_million": true })).unwrap_err(),
            "cost_input_per_million: a number or null"
        );
        assert_eq!(
            pricing_updates(&json!({ "cost_input_per_million": [1] })).unwrap_err(),
            "cost_input_per_million: a number or null"
        );
        assert_eq!(
            pricing_updates(&json!({ "cost_output_per_million": -1.5 })).unwrap_err(),
            "cost_output_per_million: a non-negative number or null"
        );
    }
}
