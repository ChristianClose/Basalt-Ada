//! Base streaming reply parser, Markdown CodeTracker, and Parser/ReplyParserState traits.
#![allow(dead_code)]

#[allow(unused_imports)]
use crate::tool_calls::{
    call_end, decode_param, dquote_count, hold_back, may_reopen, param_end_info, parse_tool_call,
    strip_word_apostrophes, tail, text_kinds, tool_properties, Event, EventKind, ToolCall,
    CALL_END, CALL_START, CLOSE_NONE, CLOSE_PENDING, FUNC_END, FUNC_START, PARAM_END, PARAM_START,
    QUOTE_OPENERS, THINK_END, THINK_QUOTE_WINDOW,
};
#[allow(unused_imports)]
use serde_json::{Map, Value};
#[allow(unused_imports)]
use std::collections::HashMap;

mod state;
mod parser;
mod feed;

#[allow(unused_imports)]
pub use state::*;
#[allow(unused_imports)]
pub use parser::*;
#[allow(unused_imports)]
pub use feed::*;

#[cfg(test)]
#[path = "../../test/test_output_parser.rs"]
mod tests;
