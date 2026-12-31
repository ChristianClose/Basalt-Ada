//! The `--config` file as text — a port of `serve/config_text.py`.

#[allow(unused_imports)]
use std::collections::{BTreeSet, HashMap, HashSet};
#[cfg(unix)]
#[allow(unused_imports)]
use std::os::unix::fs::MetadataExt;
#[allow(unused_imports)]
use std::path::Path;
#[allow(unused_imports)]
use std::sync::atomic::{AtomicU64, Ordering};
#[allow(unused_imports)]
use std::sync::{Arc, LazyLock, OnceLock};
#[allow(unused_imports)]
use std::time::UNIX_EPOCH;
#[allow(unused_imports)]
use hmac::{Hmac, Mac};
#[allow(unused_imports)]
use indexmap::IndexMap;
#[allow(unused_imports)]
use regex::Regex;
#[allow(unused_imports)]
use serde_json::{json, Value};
#[allow(unused_imports)]
use sha2::Sha256;
#[allow(unused_imports)]
use crate::config::{build_parser, config_name, engine_flags_of_bin, model_settings, problems, read_config, secret_name};
#[allow(unused_imports)]
use crate::config_edit::{block_of, BY_HAND, ConfigEditor, EditError, ENGINE_KEYS, ENTRY_KEYS, SERVER_KEYS};
#[allow(unused_imports)]
use crate::difflib::{get_close_matches, Op, SequenceMatcher};
#[allow(unused_imports)]
use crate::flag_table;
#[allow(unused_imports)]
use crate::start_checks::{check_start, model_file_problems};

mod redact;
mod merge;
mod diagnostics;
mod editor;

#[allow(unused_imports)]
pub use redact::*;
#[allow(unused_imports)]
pub use merge::*;
#[allow(unused_imports)]
pub use diagnostics::*;
#[allow(unused_imports)]
pub use editor::*;

#[cfg(test)]
#[path = "../../test/test_config_text.rs"]
mod tests;
