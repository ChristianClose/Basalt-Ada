//! Stateless OpenAI Responses API (POST /v1/responses), input converters, and Assembler.
#![allow(dead_code)]

#[allow(unused_imports)]
use std::collections::{HashMap, HashSet};
#[allow(unused_imports)]
use std::convert::Infallible;
#[allow(unused_imports)]
use std::sync::atomic::{AtomicBool, Ordering};
#[allow(unused_imports)]
use std::sync::{Arc, Mutex};
#[allow(unused_imports)]
use serde_json::{json, Map, Value};
#[allow(unused_imports)]
use base64::Engine as _;
#[allow(unused_imports)]
use axum::body::Bytes;
#[allow(unused_imports)]
use axum::extract::State;
#[allow(unused_imports)]
use axum::http::{HeaderMap, StatusCode};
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
use crate::anthropic::{DoneFacts, ServiceItem};
#[allow(unused_imports)]
use crate::documents::{expand_documents, has_document};
#[allow(unused_imports)]
use crate::engine_control::WakeEvent;
#[allow(unused_imports)]
use crate::engine_solo::SoloFailure;
#[allow(unused_imports)]
use crate::errors::{RequestError, ServerFailure};
#[allow(unused_imports)]
use crate::grammar;
#[allow(unused_imports)]
use crate::handler_raw::{
    client_request_id_from, pin_session_from, resolve_model, sampling_from_raw, session_id_from,
    TurnGuard, blocking, run_unless_dropped, unknown_model_response, wait_for_turn_async,
};
#[allow(unused_imports)]
use crate::live::LiveRequest;
#[allow(unused_imports)]
use crate::logprobs::{self, MAX_TOP, REQUEST_KEY as LOGPROBS_KEY};
#[allow(unused_imports)]
use crate::openai::error_response;
#[allow(unused_imports)]
use crate::qwen4::{
    self, effort_kwargs, is_truthy, py_json_dump, py_repr, EffortChoice, LATE_SYSTEM,
};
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

mod types;
mod input_items;
mod input;
mod tools;
mod validate;
mod assembler;
mod emitter;
mod handler;
mod prepare;

#[allow(unused_imports)]
pub use types::*;
#[allow(unused_imports)]
pub use input_items::*;
#[allow(unused_imports)]
pub use input::*;
#[allow(unused_imports)]
pub use tools::*;
#[allow(unused_imports)]
pub use validate::*;
#[allow(unused_imports)]
pub use assembler::*;
#[allow(unused_imports)]
pub use emitter::*;
#[allow(unused_imports)]
pub use handler::*;
#[allow(unused_imports)]
pub use prepare::*;

#[cfg(test)]
#[path = "../../test/test_responses.rs"]
mod tests;
