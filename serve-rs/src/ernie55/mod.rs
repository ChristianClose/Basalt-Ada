//! ERNIE 5.5 Flash dialect, pure-Rust prompt renderer, and ernie:think/tool_call parser.
#![allow(dead_code)]

#[allow(unused_imports)]
use crate::chat_template::{py_json_dumps, TemplateRequestError};
#[allow(unused_imports)]
use crate::dialect::{Caps, Dialect};
#[allow(unused_imports)]
use crate::qwen4::{is_truthy, py_json_dump, py_repr};
#[allow(unused_imports)]
use crate::tool_calls::{
    decode_param, hold_back, text_kinds, tool_properties, Event, EventKind, ToolCall,
};
#[allow(unused_imports)]
use regex::Regex;
#[allow(unused_imports)]
use serde_json::{Map, Value};
#[allow(unused_imports)]
use std::collections::HashMap;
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
#[path = "../../test/test_ernie55.rs"]
mod tests;
