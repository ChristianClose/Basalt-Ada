//! Raw token endpoints (/tokenize, /detokenize, /apply-template, /v1/completions, Kobold) and turn/blocking helpers.


#[allow(unused_imports)]
use std::convert::Infallible;
#[allow(unused_imports)]
use std::sync::atomic::{AtomicBool, Ordering};
#[allow(unused_imports)]
use std::sync::Arc;
#[allow(unused_imports)]
use axum::body::Bytes;
#[allow(unused_imports)]
use axum::extract::State;
#[allow(unused_imports)]
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
#[allow(unused_imports)]
use axum::response::sse::{Event, Sse};
#[allow(unused_imports)]
use axum::response::{IntoResponse, Response};
#[allow(unused_imports)]
use axum::Json;
#[allow(unused_imports)]
use serde_json::{json, Map, Value};
#[allow(unused_imports)]
use tokio::sync::mpsc;
#[allow(unused_imports)]
use tokio_stream::wrappers::UnboundedReceiverStream;
#[allow(unused_imports)]
use crate::config::{checked_sampling, more_samplers_on, num, PENALTY_WINDOW_MAX};
#[allow(unused_imports)]
use crate::engine_control::WakeEvent;
#[allow(unused_imports)]
use crate::engine_solo::SoloFailure;
#[allow(unused_imports)]
use crate::errors::ServerFailure;
#[allow(unused_imports)]
use crate::handler_pages::unknown_model_body;
#[allow(unused_imports)]
use crate::live::LiveRequest;
#[allow(unused_imports)]
use crate::openai::{error_response, select_model_index};
#[allow(unused_imports)]
use crate::router::{JoinOpts, Router, RouterUnit, Turn};
#[allow(unused_imports)]
use crate::service_raw::{RawDone, RawItem, RawRunArgs};
#[allow(unused_imports)]
use crate::service_run::ServiceFlow;
#[allow(unused_imports)]
use crate::startup::RETRY_AFTER_S;
#[allow(unused_imports)]
use crate::tokenizer::Tokenizer;
#[allow(unused_imports)]
use crate::AppState;

mod tokenize;
mod blocking;
mod completions;
mod kobold;

#[allow(unused_imports)]
pub use tokenize::*;
#[allow(unused_imports)]
pub use blocking::*;
#[allow(unused_imports)]
pub use completions::*;
#[allow(unused_imports)]
pub use kobold::*;

#[cfg(test)]
#[path = "../../test/test_handler_raw.rs"]
mod tests;
