//! Qwen4 chat-protocol encoder, thinking-control resolver, dialect, and control-mark parser.
#![allow(dead_code)]

#[allow(unused_imports)]
use serde_json::Value;
#[allow(unused_imports)]
use crate::chat_template::{ChatTemplate, TemplateRequestError};
#[allow(unused_imports)]
use crate::dialect::{Caps, Dialect};
#[allow(unused_imports)]
use crate::output_parser::{OutputParser, Parser, ParserState};
#[allow(unused_imports)]
use crate::tool_calls::{hold_back, Event};

mod types;
mod thinking;
mod encode;
mod dialect;

#[allow(unused_imports)]
pub use types::*;
#[allow(unused_imports)]
pub use thinking::*;
#[allow(unused_imports)]
pub use encode::*;
#[allow(unused_imports)]
pub use dialect::*;

#[cfg(test)]
#[path = "../../test/test_qwen4.rs"]
mod tests;
