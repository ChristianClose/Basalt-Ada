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
use axum::extract::{Request, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};

use crate::handler_control;
use crate::handler_routes;
use crate::monitor::{self, Monitor};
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