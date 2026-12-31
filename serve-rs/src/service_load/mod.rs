//! Model lifecycle, load/wake/sleep/unload, VRAM reserve sizing, and background idle/VRAM workers.
#![allow(dead_code)]

#[allow(unused_imports)]
use std::collections::HashMap;
#[allow(unused_imports)]
use std::sync::atomic::Ordering;
#[allow(unused_imports)]
use std::sync::{Arc, Mutex};
#[allow(unused_imports)]
use std::time::Duration;
#[allow(unused_imports)]
use serde_json::{json, Map, Value};
#[allow(unused_imports)]
use crate::config::more_samplers_on;
#[allow(unused_imports)]
use crate::errors::{ControlFailure, ServerFailure};
#[allow(unused_imports)]
use crate::grammar::{grammar_spec, unenforced};
#[allow(unused_imports)]
use crate::nvml::Nvml;
#[allow(unused_imports)]
use crate::service_core::{CoreTokenizer, LoadKind, Outcome, RamShort, ServiceCore};
#[allow(unused_imports)]
use crate::service_finish::now;
#[allow(unused_imports)]
use crate::text::{ControlSource, DetokSource};
#[allow(unused_imports)]
use crate::vram;

mod gates;
mod lifecycle;
mod shared_ops;
mod vram_ops;

#[allow(unused_imports)]
pub use gates::*;
#[allow(unused_imports)]
pub use lifecycle::*;
#[allow(unused_imports)]
pub use shared_ops::*;
#[allow(unused_imports)]
pub use vram_ops::*;

#[cfg(test)]
#[path = "../../test/test_service_load.rs"]
mod tests;
