//! DeepSeek-V4.1 prompt encoder and completion parser for DSML tool calls and thinking mode.
#![allow(dead_code)]

#[allow(unused_imports)]
use serde_json::{json, Map, Value};

mod tools;
mod vision;
mod render;
mod encode;

#[allow(unused_imports)]
pub use tools::*;
#[allow(unused_imports)]
pub use vision::*;
#[allow(unused_imports)]
pub use render::*;
#[allow(unused_imports)]
pub use encode::*;

#[cfg(test)]
#[path = "../../test/test_deepseek41_encoding.rs"]
mod tests;
