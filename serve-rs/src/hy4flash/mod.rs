//! Hy4-flash dialect with suffix-parameterized special tokens and Hy4Parser.
#![allow(dead_code)]

#[allow(unused_imports)]
use crate::chat_template::{ChatTemplate, TemplateRequestError};
#[allow(unused_imports)]
use crate::dialect::{Caps, Dialect};
#[allow(unused_imports)]
use crate::qwen4::{py_json_dump, py_repr};
#[allow(unused_imports)]
use crate::tool_calls::{decode_param, hold_back, text_kinds, tool_properties, Event, EventKind, ToolCall};
#[allow(unused_imports)]
use fancy_regex::Regex;
#[allow(unused_imports)]
use serde_json::{Map, Value};
#[allow(unused_imports)]
use std::collections::HashMap;
#[allow(unused_imports)]
use std::sync::LazyLock;

mod tags;
mod parser;
mod dialect;

#[allow(unused_imports)]
pub use tags::*;
#[allow(unused_imports)]
pub use parser::*;
#[allow(unused_imports)]
pub use dialect::*;

#[cfg(test)]
#[path = "../../test/test_hy4flash.rs"]
mod tests;
