//! Prometheus metrics text format and cumulative statistics (port of `serve/prometheus.py`).


#[allow(unused_imports)]
use std::collections::BTreeMap;
#[allow(unused_imports)]
use std::sync::Mutex;
#[allow(unused_imports)]
use indexmap::IndexMap;
#[allow(unused_imports)]
use serde_json::{Map, Value};

mod stats;
mod format;
mod render_model;
mod render_engine;
mod render_host;

#[allow(unused_imports)]
pub use stats::*;
#[allow(unused_imports)]
pub use format::*;
#[allow(unused_imports)]
pub use render_model::*;
#[allow(unused_imports)]
pub use render_engine::*;
#[allow(unused_imports)]
pub use render_host::*;

#[cfg(test)]
#[path = "../../test/test_prometheus.rs"]
mod tests;
