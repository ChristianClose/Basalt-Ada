//! Literal-tag marking/unmarking and OpenAI/Anthropic request conversion (port of `serve/frontend.py`).
#![allow(dead_code)]

#[allow(unused_imports)]
use std::collections::{HashMap, HashSet, VecDeque};
#[allow(unused_imports)]
use std::sync::{Arc, LazyLock, Mutex, RwLock};
#[allow(unused_imports)]
use indexmap::IndexMap;
#[allow(unused_imports)]
use regex::{Captures, Regex};
#[allow(unused_imports)]
use serde_json::{json, Map, Value};
#[allow(unused_imports)]
use crate::dialect::{LITERAL_TAGS, TOOL_LITERAL_TAGS};
#[allow(unused_imports)]
use crate::documents::{expand_documents, has_document};
#[allow(unused_imports)]
use crate::qwen4::{
    budget_effort, effort_kwargs, is_truthy, object_list, py_json_dump, thinking_kwargs,
    EffortChoice, ThinkingKwargs, ThinkingRequest,
};

mod tags;
mod mark;
mod media;
mod tools;
mod convert;

#[allow(unused_imports)]
pub use tags::*;
#[allow(unused_imports)]
pub use mark::*;
#[allow(unused_imports)]
pub use media::*;
#[allow(unused_imports)]
pub use tools::*;
#[allow(unused_imports)]
pub use convert::*;


#[cfg(test)]
#[path = "../../test/test_frontend.rs"]
mod tests;
