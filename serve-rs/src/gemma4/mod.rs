//! Gemma 4 dialect, Jinja renderer wrapper, and call/channel streaming parser.
#![allow(dead_code)]

#[allow(unused_imports)]
use crate::chat_template::{ChatTemplate, TemplateRequestError};
#[allow(unused_imports)]
use crate::dialect::{Caps, Dialect};
#[allow(unused_imports)]
use crate::qwen4::{is_truthy, py_repr};
#[allow(unused_imports)]
use crate::tool_calls::{hold_back, Event, EventKind, ToolCall};
#[allow(unused_imports)]
use indexmap::IndexMap;
#[allow(unused_imports)]
use regex::Regex;
#[allow(unused_imports)]
use serde_json::{Map, Value};
#[allow(unused_imports)]
use std::sync::LazyLock;

mod parse_value;
mod parser;
mod dialect;

#[allow(unused_imports)]
pub use parse_value::*;
#[allow(unused_imports)]
pub use parser::*;
#[allow(unused_imports)]
pub use dialect::*;

#[cfg(test)]
#[path = "../../test/test_gemma4.rs"]
mod tests;
