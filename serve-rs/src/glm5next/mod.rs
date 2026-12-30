//! GLM-5.3-Flash dialect and GlmParser incremental state machine.
#![allow(dead_code)]

#[allow(unused_imports)]
use std::collections::HashMap;
#[allow(unused_imports)]
use serde_json::{Map, Value};
#[allow(unused_imports)]
use crate::chat_template::{ChatTemplate, TemplateRequestError};
#[allow(unused_imports)]
use crate::dialect::{Caps, Dialect};
#[allow(unused_imports)]
use crate::qwen4::{is_truthy, py_json_dump, py_repr};
#[allow(unused_imports)]
use crate::output_parser::{Parser, ReplyParserState};
#[allow(unused_imports)]
use crate::tool_calls::{decode_param, hold_back, tool_properties, Event, EventKind, ToolCall};

mod parser;
mod dialect;

#[allow(unused_imports)]
pub use parser::*;
#[allow(unused_imports)]
pub use dialect::*;

#[cfg(test)]
#[path = "../../test/test_glm5next.rs"]
mod tests;
