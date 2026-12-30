//! Live token rates, slot tables, scheduler state, KV pool metrics, and /status /metrics payloads.
#![allow(dead_code)]

#[allow(unused_imports)]
use std::cmp::Ordering;
#[allow(unused_imports)]
use std::collections::{HashMap, HashSet, VecDeque};
#[allow(unused_imports)]
use std::sync::{Arc, Mutex};
#[allow(unused_imports)]
use indexmap::IndexMap;
#[allow(unused_imports)]
use serde_json::{json, Map, Value};
#[allow(unused_imports)]
use crate::engine_console::{engine_facts, fact_int, hardware_view};
#[allow(unused_imports)]
use crate::engine_slots::SlotView;
#[allow(unused_imports)]
use crate::engine_stats::ProgressState;
#[allow(unused_imports)]
use crate::live::request_fields;
#[allow(unused_imports)]
use crate::prometheus::{HistSnap, PromSnapshot};
#[allow(unused_imports)]
use crate::service_core::{
    py_round, spill_of, CoreTokenizer, ServiceCore, BEST_MAX_READ_TOK_S, BEST_MIN_OUT, BEST_MIN_READ,
    RATE_MIN_SPAN_S, RATE_WINDOW_S, REQUESTS_SHOWN,
};
#[allow(unused_imports)]
use crate::service_finish::{now, RequestStatus};
#[allow(unused_imports)]
use crate::service_run::timings_value;
#[allow(unused_imports)]
use crate::telemetry::Telemetry;
#[allow(unused_imports)]
use crate::text::{ControlSource, DetokSource};
#[allow(unused_imports)]
use crate::totals::totals_with_cost;

mod types;
mod slots;
mod slot_table;
mod metrics;
mod status;

#[allow(unused_imports)]
pub use types::*;
#[allow(unused_imports)]
pub use slots::*;
#[allow(unused_imports)]
pub use slot_table::*;
#[allow(unused_imports)]
pub use metrics::*;
#[allow(unused_imports)]
pub use status::*;

#[cfg(test)]
#[path = "../../test/test_service_status.rs"]
mod tests;
