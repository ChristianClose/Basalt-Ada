//! Core tool-call types, schema inspection, parameter decoding, and XML boundary scanners.
#![allow(dead_code)]

#[allow(unused_imports)]
use serde_json::{Map, Value};
#[allow(unused_imports)]
use std::collections::{HashMap, HashSet};

mod types;
mod schema;
mod decode;

#[allow(unused_imports)]
pub use types::*;
#[allow(unused_imports)]
pub use schema::*;
#[allow(unused_imports)]
pub use decode::*;

#[cfg(test)]
#[path = "../../test/test_tool_calls.rs"]
mod tests;
