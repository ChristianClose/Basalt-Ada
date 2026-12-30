//! Batched engine protocol codec and multi-phase request state machine.
#![allow(dead_code)]

#[allow(unused_imports)]
use std::collections::{HashMap, HashSet, VecDeque};
#[allow(unused_imports)]
use std::sync::atomic::{AtomicU64, Ordering};
#[allow(unused_imports)]
use std::sync::{Arc, Condvar, Mutex};
#[allow(unused_imports)]
use std::time::{Duration, Instant};
#[allow(unused_imports)]
use crate::engine_control::{
    attach_wake, monotonic_secs, DeadlinePassed, LineQueue, ProgressDeadline, ProgressPump,
    PumpOutcome, QueueEmpty, WakeEvent,
};
#[allow(unused_imports)]
use crate::engine_lines::{int_fact, request_err};
#[allow(unused_imports)]
use crate::engine_run::{EngineRun, Queue, QueueItem};
#[allow(unused_imports)]
use crate::engine_solo::{SoloFailure, SoloFlow, SoloYield, HEARTBEAT_S, KILL_WAIT_S, SILENT_NOTE};
#[allow(unused_imports)]
use crate::engine_slots::{
    check_bdone, fact_set, is_digit_word, RequestStamps, SlotState, WaitEntry, BDONE_WAIT_S,
    YIELDS_MAX,
};
#[allow(unused_imports)]
use crate::engine_stats::{note_bdone, PromptProgress, RunState, SlotDrafts};
#[allow(unused_imports)]
use crate::errors::RequestError;
#[allow(unused_imports)]
use crate::logprobs::{self as logprobs, PickToken};
#[allow(unused_imports)]
use crate::prompt::PromptText;

mod codec;
mod control;
mod slots;
mod runner;
mod control_phase;
mod slot_phase;
mod admission;
mod machine;

#[allow(unused_imports)]
pub use codec::*;
#[allow(unused_imports)]
pub use control::*;
#[allow(unused_imports)]
pub use slots::*;
#[allow(unused_imports)]
pub use runner::*;
#[allow(unused_imports)]
pub use control_phase::*;
#[allow(unused_imports)]
pub use slot_phase::*;
#[allow(unused_imports)]
pub use admission::*;
#[allow(unused_imports)]
pub use machine::*;

#[cfg(test)]
#[path = "../../test/test_engine_batch.rs"]
mod tests;
