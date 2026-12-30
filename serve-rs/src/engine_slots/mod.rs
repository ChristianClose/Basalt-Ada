//! Batched slot selection, session affinity, KV admission queue, and BDONE validation.
#![allow(dead_code)]

#[allow(unused_imports)]
use std::collections::{HashMap, HashSet};
#[allow(unused_imports)]
use std::sync::atomic::{AtomicU64, Ordering};
#[allow(unused_imports)]
use crate::errors::RequestError;

mod admission;
mod slots;

#[allow(unused_imports)]
pub use admission::*;
#[allow(unused_imports)]
pub use slots::*;

#[cfg(test)]
#[path = "../../test/test_engine_slots.rs"]
mod tests;
