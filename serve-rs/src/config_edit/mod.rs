//! The config file editor — a port of `serve/config_edit.py`: the text edit, what may be proposed,
//! and the file on disk.

#[allow(unused_imports)]
use crate::config::{
    build_parser, check_engine_values, config_dir, config_name, engine_flags_of_bin,
    engine_words, entry_options, model_options, model_settings, option_words, problems,
    read_config, server_options, without_secrets, Parsed,
};
#[allow(unused_imports)]
use crate::config_json::without_comments;
#[allow(unused_imports)]
use crate::difflib::get_close_matches;
#[allow(unused_imports)]
use crate::flag_table;
#[allow(unused_imports)]
use crate::qwen4::py_repr;
#[allow(unused_imports)]
use crate::start_checks::{check_start, model_file_problems};
#[allow(unused_imports)]
use crate::vision::{flag_refused, gpu_text, PlanRun};
#[allow(unused_imports)]
use regex::Regex;
#[allow(unused_imports)]
use serde_json::{json, Map, Value};
#[allow(unused_imports)]
use sha2::{Digest, Sha256};
#[allow(unused_imports)]
use std::cmp::Ordering;
#[allow(unused_imports)]
use std::collections::{BTreeMap, HashSet};
#[allow(unused_imports)]
use std::ffi::CString;
#[allow(unused_imports)]
use std::io::Write;
#[allow(unused_imports)]
use std::os::raw::{c_char, c_int, c_uint};
#[cfg(unix)]
#[allow(unused_imports)]
use std::os::unix::ffi::OsStrExt;
#[cfg(unix)]
#[allow(unused_imports)]
use std::os::unix::fs::{MetadataExt, PermissionsExt};
#[allow(unused_imports)]
use std::path::{Component, Path, PathBuf};
#[allow(unused_imports)]
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
#[allow(unused_imports)]
use std::sync::{Arc, LazyLock, Mutex};
#[allow(unused_imports)]
use toml::Value as Toml;

mod scanner;
mod text_edit;
mod validate;
mod changes;
mod file_io;
mod editor;
mod editor_ops;

#[allow(unused_imports)]
pub use scanner::*;
#[allow(unused_imports)]
pub use text_edit::*;
#[allow(unused_imports)]
pub use validate::*;
#[allow(unused_imports)]
pub use changes::*;
#[allow(unused_imports)]
pub use file_io::*;
#[allow(unused_imports)]
pub use editor::*;
#[allow(unused_imports)]
pub use editor_ops::*;

#[cfg(test)]
#[path = "../../test/test_config_edit.rs"]
mod tests;
