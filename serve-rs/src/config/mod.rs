//! Parsing of `basalt_config.json` (JSONC) and construction of the engine command line.

#[allow(unused_imports)]
use std::collections::{BTreeMap, HashMap, HashSet};
#[allow(unused_imports)]
use std::path::{Component, Path, PathBuf};
#[allow(unused_imports)]
use std::sync::{LazyLock, OnceLock};
#[allow(unused_imports)]
use regex::Regex;
#[allow(unused_imports)]
use serde_json::{Map, Value};
#[allow(unused_imports)]
use toml::Value as Toml;
#[allow(unused_imports)]
use crate::flag_table;
#[allow(unused_imports)]
use crate::qwen4::py_repr;
#[allow(unused_imports)]
use crate::text::{valid_think_close, valid_think_close_seq, THINK_CLOSE_MAX};

mod loader;
mod sampling;
mod helpers;
mod flags;
mod cli;
mod file;
mod check;

#[allow(unused_imports)]
pub use loader::*;
#[allow(unused_imports)]
pub use sampling::*;
#[allow(unused_imports)]
pub use helpers::*;
#[allow(unused_imports)]
pub use flags::*;
#[allow(unused_imports)]
pub use cli::*;
#[allow(unused_imports)]
pub use file::*;
#[allow(unused_imports)]
pub use check::*;

#[cfg(test)]
#[path = "../../test/test_config.rs"]
mod tests;
