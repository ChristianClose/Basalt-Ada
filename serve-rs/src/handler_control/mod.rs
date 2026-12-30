//! Control-plane POST handlers for load/unload, sleep/wake, pause, trim/vram/trace/cache, and answer_now.


#[allow(unused_imports)]
use std::sync::Arc;
#[allow(unused_imports)]
use axum::body::Bytes;
#[allow(unused_imports)]
use axum::extract::State;
#[allow(unused_imports)]
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
#[allow(unused_imports)]
use axum::response::{IntoResponse, Response};
#[allow(unused_imports)]
use axum::Json;
#[allow(unused_imports)]
use serde_json::{json, Map, Value};
#[allow(unused_imports)]
use crate::errors::{ControlFailure, ServerFailure, MODEL_BUSY_MESSAGE};
#[allow(unused_imports)]
use crate::handler_pages::{self, ControlBodyError, CONTROL_BODY_MAX};
#[allow(unused_imports)]
use crate::handler_raw;
#[allow(unused_imports)]
use crate::handler_routes::{self, MODEL_PATHS};
#[allow(unused_imports)]
use crate::openai::error_response;
#[allow(unused_imports)]
use crate::router::JoinOpts;
#[allow(unused_imports)]
use crate::security;
#[allow(unused_imports)]
use crate::service_core::Outcome;
#[allow(unused_imports)]
use crate::startup::RETRY_AFTER_S;
#[allow(unused_imports)]
use crate::AppState;

mod gates;
mod routes;

#[allow(unused_imports)]
pub use gates::*;
#[allow(unused_imports)]
pub use routes::*;

