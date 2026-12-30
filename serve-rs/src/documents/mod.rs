//! Document expansion for PDF, OOXML (docx/pptx/xlsx), and text blocks.
#![allow(dead_code)]

#[allow(unused_imports)]
use std::io::{Cursor, Read};
#[allow(unused_imports)]
use std::sync::LazyLock;
#[allow(unused_imports)]
use base64::{engine::general_purpose::STANDARD, Engine as _};
#[allow(unused_imports)]
use regex::Regex;
#[allow(unused_imports)]
use serde_json::{json, Value};
#[allow(unused_imports)]
use crate::qwen4::{is_truthy, py_repr};

mod pdf;
mod office;
mod helpers;

#[allow(unused_imports)]
pub use pdf::*;
#[allow(unused_imports)]
pub use office::*;
#[allow(unused_imports)]
pub use helpers::*;


#[cfg(test)]
#[path = "../../test/test_documents.rs"]
mod tests;
