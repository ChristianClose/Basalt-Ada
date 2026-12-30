//! Inkling 2 dialect, streaming JSON prefix validator, block/XML parsers, and renderer.
#![allow(dead_code)]

#[allow(unused_imports)]
use std::sync::LazyLock;
#[allow(unused_imports)]
use indexmap::IndexMap;
#[allow(unused_imports)]
use serde_json::{json, Map, Value};
#[allow(unused_imports)]
use crate::chat_template::{ChatTemplate, TemplateRequestError};
#[allow(unused_imports)]
use crate::dialect::{Caps, Dialect};
#[allow(unused_imports)]
use crate::output_parser::CodeTracker;
#[allow(unused_imports)]
use crate::tool_calls::{decode_param, hold_back, tool_properties, Event, EventKind, ToolCall};

mod json_prefix;
mod blocks;
mod xml_calls;
mod dialect;

#[allow(unused_imports)]
pub use json_prefix::*;
#[allow(unused_imports)]
pub use blocks::*;
#[allow(unused_imports)]
pub use xml_calls::*;
#[allow(unused_imports)]
pub use dialect::*;

#[cfg(test)]
#[path = "../../test/test_inkling2.rs"]
mod tests;
