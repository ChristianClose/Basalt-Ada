//! Request/turn loop for chat generations (`ServiceCore::run` / `run_chat_unit`).
#![allow(dead_code)]

#[allow(unused_imports)]
use std::collections::{HashMap, HashSet, VecDeque};
#[allow(unused_imports)]
use std::sync::{Arc, Mutex};
#[allow(unused_imports)]
use std::time::Duration;
#[allow(unused_imports)]
use serde_json::{json, Map, Value};
#[allow(unused_imports)]
use crate::anthropic::{DoneFacts, ServiceItem};
#[allow(unused_imports)]
use crate::dialect::Dialect;
#[allow(unused_imports)]
use crate::engine_control::WakeEvent;
#[allow(unused_imports)]
use crate::engine_solo::{SoloFailure, SoloFlow, SoloYield};
#[allow(unused_imports)]
use crate::engine_stats::{ProgressState, RunState, RunStats};
#[allow(unused_imports)]
use crate::errors::{RequestError, ServerFailure};
#[allow(unused_imports)]
use crate::grammar::{GPROMPT_KEY, REQUEST_KEY as GRAMMAR_KEY};
#[allow(unused_imports)]
use crate::live::{LiveRequest, LiveState};
#[allow(unused_imports)]
use crate::logprobs::{self, Channels, PickToken, REQUEST_KEY as LOGPROBS_KEY};
#[allow(unused_imports)]
use crate::markup::{
    dead_markup_tail, markup_names, tool_retry_note, ToolMarkupHold, TOOL_RETRY_MIN_ROOM,
};
#[allow(unused_imports)]
use crate::output_parser::Parser;
#[allow(unused_imports)]
use crate::prompt::{PromptText, CLIP_KEY, REPLY_KEY};
#[allow(unused_imports)]
use crate::qwen4::{py_repr, IM_END};
#[allow(unused_imports)]
use crate::deepseek41_encoding::py_truthy;
#[allow(unused_imports)]
use crate::service_core::{
    pass_effective, AnswerRoom, CoreTokenizer, EngineFacts, EnginePass, PassPrompt, ServiceCore,
    KEEPALIVE_S, QUEUE_BEAT_S, QUOTE_CONTINUE_MAX, WRAP_SOFT_MAX,
};
#[allow(unused_imports)]
use crate::service_finish::{RequestStatus, WaitingRow};
#[allow(unused_imports)]
use crate::service_prompt::{note_progress, progress_due};
#[allow(unused_imports)]
use crate::service_think::{phase_sampling, ContinuationArgs, ThinkWatch};
#[allow(unused_imports)]
use crate::service_turn::{wait_turn_on, TurnWait};
#[allow(unused_imports)]
use crate::text::{stop_strings, ControlSource, Detokenizer, DetokSource, StopMatcher};
#[allow(unused_imports)]
use crate::tool_calls::{forced_call, Event, EventKind};
#[allow(unused_imports)]
use std::sync::atomic::AtomicBool;

mod types;
mod step;
mod passes;
mod retry;
mod runner;
mod debug;

#[allow(unused_imports)]
pub use types::*;
#[allow(unused_imports)]
pub use step::*;
#[allow(unused_imports)]
pub use passes::*;
#[allow(unused_imports)]
pub use retry::*;
#[allow(unused_imports)]
pub use runner::*;
#[allow(unused_imports)]
pub use debug::*;

#[cfg(test)]
#[path = "../../test/test_service_run.rs"]
mod tests;
