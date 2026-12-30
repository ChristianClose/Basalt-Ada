//! Muse Glimmer dialect, Jinja renderer bridge, and multi-recipient streaming parser.
#![allow(dead_code)]

#[allow(unused_imports)]
use std::sync::LazyLock;
#[allow(unused_imports)]
use indexmap::IndexMap;
#[allow(unused_imports)]
use serde_json::{Map, Value};
#[allow(unused_imports)]
use crate::chat_template::{ChatTemplate, TemplateRequestError};
#[allow(unused_imports)]
use crate::dialect::{Caps, Dialect};
#[allow(unused_imports)]
use crate::tool_calls::{
    decode_param, hold_back, text_kinds, tool_properties, Event, EventKind, ToolCall,
};

mod helpers;
mod parser;
mod parser_scan;
mod dialect;

#[allow(unused_imports)]
pub use helpers::*;
#[allow(unused_imports)]
pub use parser::*;
#[allow(unused_imports)]
pub use parser_scan::*;
#[allow(unused_imports)]
pub use dialect::*;

#[cfg(test)]
#[path = "../../test/test_museglimmer.rs"]
mod tests;
