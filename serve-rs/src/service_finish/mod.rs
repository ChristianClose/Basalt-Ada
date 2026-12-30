//! Request lifecycle accounting, per-pass counters, settlement, and completion history.
#![allow(dead_code)]

#[allow(unused_imports)]
use std::collections::{HashSet, VecDeque};
#[allow(unused_imports)]
use std::sync::{Arc, Mutex};
#[allow(unused_imports)]
use serde_json::{json, Map, Value};
#[allow(unused_imports)]
use crate::engine_stats::{RunState, RunStats};
#[allow(unused_imports)]
use crate::live::LiveRequest;
#[allow(unused_imports)]
use crate::prometheus::Record;
#[allow(unused_imports)]
use crate::service_core::{
    done_line, prompt_tokens_seen, py_round, request_timings, CoreTokenizer, ServiceCore, Timings,
};
#[allow(unused_imports)]
use crate::service_status::BestRow;
#[allow(unused_imports)]
use crate::text::{ControlSource, DetokSource};

mod types;
mod accounting;

#[allow(unused_imports)]
pub use types::*;
#[allow(unused_imports)]
pub use accounting::*;

#[cfg(test)]
#[path = "../../test/test_service_finish.rs"]
mod tests;
