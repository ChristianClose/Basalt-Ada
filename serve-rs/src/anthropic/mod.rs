//! Anthropic-compatible POST /v1/messages handler, SSE emitter, and message collector.
#![allow(dead_code)]

#[allow(unused_imports)]
use std::collections::{BTreeMap, HashSet};
#[allow(unused_imports)]
use std::convert::Infallible;
#[allow(unused_imports)]
use std::sync::Arc;
#[allow(unused_imports)]
use serde_json::{json, Map, Value};
#[allow(unused_imports)]
use axum::body::Bytes;
#[allow(unused_imports)]
use axum::extract::State;
#[allow(unused_imports)]
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
#[allow(unused_imports)]
use axum::response::sse::{Event as SseEvent, Sse};
#[allow(unused_imports)]
use axum::response::{IntoResponse, Response};
#[allow(unused_imports)]
use axum::Json;
#[allow(unused_imports)]
use tokio::sync::mpsc;
#[allow(unused_imports)]
use tokio_stream::wrappers::UnboundedReceiverStream;
#[allow(unused_imports)]
use crate::engine_control::WakeEvent;
#[allow(unused_imports)]
use crate::engine_solo::SoloFailure;
#[allow(unused_imports)]
use crate::errors::{RequestError, ServerFailure};
#[allow(unused_imports)]
use crate::frontend::anthropic_to_messages;
#[allow(unused_imports)]
use crate::grammar;
#[allow(unused_imports)]
use crate::handler_body::{checked_max_tokens, BadBody};
#[allow(unused_imports)]
use crate::handler_raw::{
    client_request_id_from, pin_session_from, resolve_model, session_id_from,
    unknown_model_response, blocking, run_unless_dropped, TurnGuard, wait_for_turn_async,
};
#[allow(unused_imports)]
use crate::live::LiveRequest;
#[allow(unused_imports)]
use crate::logprobs::{self, Channel, LpEntry};
#[allow(unused_imports)]
use crate::qwen4::{is_truthy, LATE_SYSTEM};
#[allow(unused_imports)]
use crate::router::{JoinOpts, Router, RouterUnit};
#[allow(unused_imports)]
use crate::service_core;
#[allow(unused_imports)]
use crate::service_run::{
    debug_req, ChatPrepareArgs, ChatPrompt, ChatRunArgs, PrepareFailure, ServiceFlow,
};
#[allow(unused_imports)]
use crate::structured;
#[allow(unused_imports)]
use crate::text::stop_strings;
#[allow(unused_imports)]
use crate::tool_calls::{forced_call, Event, EventKind};
#[allow(unused_imports)]
use crate::AppState;

mod emitter;
mod collect;
mod handler;
mod prepare;

#[allow(unused_imports)]
pub use emitter::*;
#[allow(unused_imports)]
pub use collect::*;
#[allow(unused_imports)]
pub use handler::*;
#[allow(unused_imports)]
pub use prepare::*;

#[cfg(test)]
#[path = "../../test/test_anthropic.rs"]
mod tests;
