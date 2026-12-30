//! Raw completion path (ServiceCore::run_raw) and split-lock RawRun phases.
#![allow(dead_code)]

#[allow(unused_imports)]
use std::collections::{HashMap, HashSet, VecDeque};
#[allow(unused_imports)]
use std::sync::atomic::AtomicBool;
#[allow(unused_imports)]
use std::sync::{Arc, Mutex};
#[allow(unused_imports)]
use std::time::Duration;
#[allow(unused_imports)]
use serde_json::Value;
#[allow(unused_imports)]
use crate::engine_control::WakeEvent;
#[allow(unused_imports)]
use crate::engine_solo::{SoloFailure, SoloFlow, SoloYield};
#[allow(unused_imports)]
use crate::engine_stats::{ProgressState, RunState};
#[allow(unused_imports)]
use crate::errors::{RequestError, ServerFailure};
#[allow(unused_imports)]
use crate::live::{LiveRequest, LiveState};
#[allow(unused_imports)]
use crate::logprobs::PickToken;
#[allow(unused_imports)]
use crate::service_core::{
    pass_effective, CoreTokenizer, EngineFacts, EnginePass, PassPrompt, ServiceCore, Timings,
    KEEPALIVE_S, QUEUE_BEAT_S, RATE_SAMPLES,
};
#[allow(unused_imports)]
use crate::service_finish::{LiveEntry, RequestStatus, WaitingRow};
#[allow(unused_imports)]
use crate::service_run::{current_prompt_ids, fresh_last_for, timings_value, ReqPrompt, ServiceFlow, WaitKey};
#[allow(unused_imports)]
use crate::service_turn::{Fifo, FifoGuard, TurnWait, VramQueue, wait_turn_on};
#[allow(unused_imports)]
use crate::text::{stop_strings, ControlSource, Detokenizer, DetokSource, StopMatcher};

mod step;
mod run;
mod phases;

#[allow(unused_imports)]
pub use step::*;
#[allow(unused_imports)]
pub use run::*;
#[allow(unused_imports)]
pub use phases::*;

#[cfg(test)]
#[path = "../../test/test_service_raw.rs"]
mod tests;
