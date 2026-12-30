//! Mtime-cached BM25 Markdown documentation search index and section reader.


#[allow(unused_imports)]
use std::collections::{BTreeMap, HashMap, HashSet};
#[allow(unused_imports)]
use std::path::{Component, Path, PathBuf};
#[allow(unused_imports)]
use std::sync::{Arc, LazyLock, Mutex};
#[allow(unused_imports)]
use std::time::SystemTime;
#[allow(unused_imports)]
use regex::Regex;

mod sections;
mod index;

#[allow(unused_imports)]
pub use sections::*;
#[allow(unused_imports)]
pub use index::*;

#[cfg(test)]
#[path = "../../test/test_docs_api.rs"]
mod tests;
