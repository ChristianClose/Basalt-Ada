//! Engine load progress parsing, terminal bars, and start narration (port of `serve/progress.py`).
#![allow(dead_code)]

#[allow(unused_imports)]
use std::cmp::Ordering;
#[allow(unused_imports)]
use std::collections::VecDeque;
#[allow(unused_imports)]
use std::fs::File;
#[allow(unused_imports)]
use std::io::{IsTerminal, Read, Seek, SeekFrom, Write};
#[allow(unused_imports)]
use std::os::raw::{c_int, c_ulong};
#[allow(unused_imports)]
use std::path::{Path, PathBuf};
#[allow(unused_imports)]
use std::sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard};
#[allow(unused_imports)]
use std::time::{Duration, Instant};
#[allow(unused_imports)]
use indexmap::IndexMap;
#[allow(unused_imports)]
use regex::Regex;
#[allow(unused_imports)]
use crate::console::tagged;
#[allow(unused_imports)]
use crate::loglevel::{engine_line, unstamp, ERR, WARN};

mod parse;
mod bars;
mod render;
mod narrator;

#[allow(unused_imports)]
pub use parse::*;
#[allow(unused_imports)]
pub use bars::*;
#[allow(unused_imports)]
pub use render::*;
#[allow(unused_imports)]
pub use narrator::*;

#[cfg(test)]
#[path = "../../test/test_progress.rs"]
mod tests;
