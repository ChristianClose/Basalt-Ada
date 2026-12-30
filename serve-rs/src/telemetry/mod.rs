//! 1 Hz background hardware telemetry sampler (port of `serve/telemetry.py`).
#![allow(dead_code)]

#[allow(unused_imports)]
use crate::nvml::{GpuReadings, Nvml};
#[allow(unused_imports)]
use serde_json::{Map, Value};
#[allow(unused_imports)]
use std::collections::{BTreeMap, BTreeSet, VecDeque};
#[allow(unused_imports)]
use std::sync::atomic::{AtomicBool, Ordering};
#[allow(unused_imports)]
use std::sync::{Arc, Condvar, Mutex};
#[allow(unused_imports)]
use std::time::Duration;

mod procfs;
mod sampler;

#[allow(unused_imports)]
pub use procfs::*;
#[allow(unused_imports)]
pub use sampler::*;

#[cfg(test)]
#[path = "../../test/test_telemetry.rs"]
mod tests;
