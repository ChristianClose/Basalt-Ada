//! Multi-model request router, FIFO/affinity/prefix scheduler, parking/swap worker, and control delegation.
#![allow(dead_code)]

#[allow(unused_imports)]
use blake2::digest::consts::U16;
#[allow(unused_imports)]
use blake2::{Blake2b, Digest};
#[allow(unused_imports)]
use std::cmp::Ordering;
#[allow(unused_imports)]
use std::collections::{BTreeSet, HashMap, VecDeque};
#[allow(unused_imports)]
use std::sync::atomic::AtomicBool;
#[allow(unused_imports)]
use std::sync::{Arc, Condvar, Mutex, Weak};
#[allow(unused_imports)]
use std::thread;
#[allow(unused_imports)]
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
#[allow(unused_imports)]
use serde_json::{json, Map, Value};
#[allow(unused_imports)]
use tokio::sync::watch;
#[allow(unused_imports)]
use crate::anthropic::ServiceItem;
#[allow(unused_imports)]
use crate::console::tagged;
#[allow(unused_imports)]
use crate::dialect::Caps;
#[allow(unused_imports)]
use crate::engine_solo::SoloFailure;
#[allow(unused_imports)]
use crate::errors::{ControlFailure, RequestError, ServerFailure};
#[allow(unused_imports)]
use crate::live::{AnswerNowRefused, LiveRequest, LiveRequests};
#[allow(unused_imports)]
use crate::parking::ModelCache;
#[allow(unused_imports)]
use crate::pool_load::{parallel_loads_admitted, PoolReplica};
#[allow(unused_imports)]
use crate::prometheus::Peaks;
#[allow(unused_imports)]
use crate::service_core::{py_round, Outcome, REQUESTS_SHOWN};
#[allow(unused_imports)]
use crate::service_raw::{RawItem, RawRunArgs};
#[allow(unused_imports)]
use crate::service_run::{ChatPrepared, ChatPrepareArgs, ChatRunArgs, PrepareFailure, ServiceFlow};
#[allow(unused_imports)]
use crate::service_status::{pool_kv, KvCell, SlotStats};
#[allow(unused_imports)]
use crate::telemetry::Telemetry;
#[allow(unused_imports)]
use crate::startup::{Registry, FAILED, READY, REGISTER_WAIT_S, STARTING, Served};

mod helpers;
mod unit;
mod turn;
mod state;
mod queue;
mod lifecycle;
mod status;
mod swap;
mod control;
mod worker;

#[allow(unused_imports)]
pub use helpers::*;
#[allow(unused_imports)]
pub use unit::*;
#[allow(unused_imports)]
pub use turn::*;
#[allow(unused_imports)]
pub use state::*;
#[allow(unused_imports)]
pub use queue::*;
#[allow(unused_imports)]
pub use lifecycle::*;
#[allow(unused_imports)]
pub use status::*;
#[allow(unused_imports)]
pub use swap::*;
#[allow(unused_imports)]
pub use control::*;
#[allow(unused_imports)]
pub use worker::*;

#[cfg(test)]
#[path = "../../test/test_router.rs"]
mod tests;
