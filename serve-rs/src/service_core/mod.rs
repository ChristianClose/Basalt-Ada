//! Core service state, EngineFacts trait, prompt rendering, token budgeting, and media encoding.
#![allow(dead_code)]

#[allow(unused_imports)]
use std::cell::RefCell;
#[allow(unused_imports)]
use std::collections::{HashMap, HashSet, VecDeque};
#[allow(unused_imports)]
use std::path::PathBuf;
#[allow(unused_imports)]
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
#[allow(unused_imports)]
use std::sync::{Arc, Mutex};
#[allow(unused_imports)]
use serde_json::{json, Map, Value};
#[allow(unused_imports)]
use crate::chat_template::ChatTemplate;
#[allow(unused_imports)]
use crate::dialect::Dialect;
#[allow(unused_imports)]
use crate::engine_console::ConsoleLines;
#[allow(unused_imports)]
use crate::engine_control::WakeEvent;
#[allow(unused_imports)]
use crate::engine_lines::PreemptClock;
#[allow(unused_imports)]
use crate::engine_run::ConversationTotals;
#[allow(unused_imports)]
use crate::engine_slots::SlotView;
#[allow(unused_imports)]
use crate::engine_solo::{SoloFlow, SoloFailure, SoloYield};
#[allow(unused_imports)]
use crate::engine_stats::{ProgressState, RunState, RunStats};
#[allow(unused_imports)]
use crate::errors::{
    overflow_error, room_error, ControlFailure, RequestError, ServerFailure, CTX_SLACK,
};
#[allow(unused_imports)]
use crate::frontend::{anthropic_to_messages, mark_think_literals, media_of, unmark_think_literals};
#[allow(unused_imports)]
use crate::live::LiveRequest;
#[allow(unused_imports)]
use crate::prompt::{log_shortening, PromptText};
#[allow(unused_imports)]
use crate::prometheus::PromStats;
#[allow(unused_imports)]
use crate::qwen4::{effort_kwargs, EffortChoice};
#[allow(unused_imports)]
use crate::router::TotalsResetError;
#[allow(unused_imports)]
use crate::service_finish::{HistoryRow, LiveEntry, RequestCtx, RequestStatus, SlotLast, WaitingRow};
#[allow(unused_imports)]
use crate::service_run::{ChatPrepared, ChatPrepareArgs, ChatPrompt, PrepareFailure};
#[allow(unused_imports)]
use crate::service_status::BestBook;
#[allow(unused_imports)]
pub(crate) use crate::service_finish::now;
#[allow(unused_imports)]
use crate::service_turn::{Fifo, VramQueue};
#[allow(unused_imports)]
use crate::structured::{anthropic_format, check_format};
#[allow(unused_imports)]
use crate::text::{control_literals, stop_strings, ByteTokenizer, ControlSource, Detokenizer, DetokSource};
#[allow(unused_imports)]
use crate::tool_calls::forced_call;
#[allow(unused_imports)]
use crate::totals::{totals_add_saved, totals_load_file, totals_reset_file, totals_with_cost, totals_write_file};
#[allow(unused_imports)]
use crate::vision::Vision;

mod helpers;
mod timings;
mod traits;
mod core;
mod totals_ops;
mod prepare;
mod prepare_ctx;
mod prepare_media;
mod media;

#[allow(unused_imports)]
pub use helpers::*;
#[allow(unused_imports)]
pub use timings::*;
#[allow(unused_imports)]
pub use traits::*;
#[allow(unused_imports)]
pub use core::*;
#[allow(unused_imports)]
pub use totals_ops::*;
#[allow(unused_imports)]
pub use prepare::*;
#[allow(unused_imports)]
pub use prepare_ctx::*;
#[allow(unused_imports)]
pub use prepare_media::*;
#[allow(unused_imports)]
pub use media::*;

#[cfg(test)]
#[path = "../../test/test_service_core.rs"]
mod tests;
