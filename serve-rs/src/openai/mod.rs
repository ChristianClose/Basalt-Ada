//! OpenAI-compatible POST /v1/chat/completions handler, tool streamer, and SSE emitter.
#![allow(dead_code)]

#[allow(unused_imports)]
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
#[allow(unused_imports)]
use std::convert::Infallible;
#[allow(unused_imports)]
use std::sync::{Arc, Mutex};
#[allow(unused_imports)]
use std::time::{SystemTime, UNIX_EPOCH};
#[allow(unused_imports)]
use axum::body::Bytes;
#[allow(unused_imports)]
use axum::extract::State;
#[allow(unused_imports)]
use axum::http::{HeaderMap, StatusCode};
#[allow(unused_imports)]
use axum::response::sse::{Event, Sse};
#[allow(unused_imports)]
use axum::response::{IntoResponse, Response};
#[allow(unused_imports)]
use axum::Json;
#[allow(unused_imports)]
use serde::Deserialize;
#[allow(unused_imports)]
use serde_json::{json, Map, Value};
#[allow(unused_imports)]
use tokio::sync::mpsc;
#[allow(unused_imports)]
use tokio_stream::wrappers::ReceiverStream;
#[allow(unused_imports)]
use crate::anthropic::ServiceItem;
#[allow(unused_imports)]
use crate::engine::finish_reason;
#[allow(unused_imports)]
use crate::engine_control::WakeEvent;
#[allow(unused_imports)]
use crate::grammar;
#[allow(unused_imports)]
use crate::handler_raw::{
    client_request_id_from, pin_session_from, render_raw_failure, resolve_model,
    server_failure_response, session_id_from, unknown_model_response, blocking, TurnGuard,
    run_unless_dropped, wait_for_turn_async,
};
#[allow(unused_imports)]
use crate::live::LiveRequest;
#[allow(unused_imports)]
use crate::logit_bias;
#[allow(unused_imports)]
use crate::logprobs;
#[allow(unused_imports)]
use crate::qwen4;
#[allow(unused_imports)]
use crate::qwen4::THINK_CLOSE;
#[allow(unused_imports)]
use crate::router::{JoinOpts, Router, RouterUnit};
#[allow(unused_imports)]
use crate::service_run::{ChatPrepareArgs, ChatPrompt, ChatRunArgs, PrepareFailure, ServiceFlow};
#[allow(unused_imports)]
use crate::service_status::PromptProgressView;
#[allow(unused_imports)]
use crate::structured;
#[allow(unused_imports)]
use crate::tool_calls::{forced_call, Event as OutEvent, EventKind, ToolCall};
#[allow(unused_imports)]
use crate::{AppState, ModelInfo};

mod request;
mod tools;
mod handler;
mod emitter;

#[allow(unused_imports)]
pub use request::*;
#[allow(unused_imports)]
pub use tools::*;
#[allow(unused_imports)]
pub use handler::*;
#[allow(unused_imports)]
pub use emitter::*;

#[cfg(test)]
#[path = "../../test/test_openai.rs"]
mod tests;
