//! DeepSeek-V4.1 dialect, template bridge, and DSML tool-call streaming parser.
#![allow(dead_code)]

#[allow(unused_imports)]
use std::sync::LazyLock;
#[allow(unused_imports)]
use regex::Regex;
#[allow(unused_imports)]
use serde_json::{json, Map, Value};
#[allow(unused_imports)]
use crate::deepseek41_encoding as enc;
#[allow(unused_imports)]
use crate::dialect::{Caps, Dialect};
#[allow(unused_imports)]
use crate::tool_calls::{hold_back, Event, EventKind, ToolCall};

mod template;
mod parser;
mod dialect;

#[allow(unused_imports)]
pub use template::*;
#[allow(unused_imports)]
pub use parser::*;
#[allow(unused_imports)]
pub use dialect::*;

#[cfg(test)]
#[path = "../../test/test_deepseek41.rs"]
mod tests;
