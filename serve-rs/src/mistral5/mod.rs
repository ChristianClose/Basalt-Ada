//! Mistral 5 dialect, v15 instruct tokenizer renderer, and [THINK]/[TOOL_CALLS] parser.
#![allow(dead_code)]

#[allow(unused_imports)]
use crate::chat_template::{py_json_dumps, TemplateRequestError};
#[allow(unused_imports)]
use crate::dialect::{Caps, Dialect};
#[allow(unused_imports)]
use crate::qwen4::{is_truthy, py_repr};
#[allow(unused_imports)]
use crate::tool_calls::{hold_back, Event, EventKind, ToolCall};
#[allow(unused_imports)]
use fancy_regex::Regex;
#[allow(unused_imports)]
use serde_json::{json, Map, Value};
#[allow(unused_imports)]
use std::sync::LazyLock;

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
#[path = "../../test/test_mistral5.rs"]
mod tests;
