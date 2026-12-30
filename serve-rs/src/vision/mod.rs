//! Vision encoder planning, media cache, sidecar pipe, and request image/video encoding.
#![allow(dead_code)]

#[allow(unused_imports)]
use serde_json::Value;
#[allow(unused_imports)]
use std::collections::{BTreeMap, HashMap, HashSet};
#[allow(unused_imports)]
use crate::media_file::{Media, MediaFile, MediaManifest, RawKeys, ReadMedia, Rows, VideoRows};
#[allow(unused_imports)]
use crate::image_source::ImageSources;
#[allow(unused_imports)]
use sha2::{Digest, Sha256};
#[allow(unused_imports)]
use std::io::Write;
#[allow(unused_imports)]
use std::path::{Path, PathBuf};
#[allow(unused_imports)]
use std::sync::{Arc, Mutex};
#[allow(unused_imports)]
use std::time::{Duration, Instant};

mod plan;
mod cache;
mod encode;
mod batch;
mod sidecar;

#[allow(unused_imports)]
pub use plan::*;
#[allow(unused_imports)]
pub use cache::*;
#[allow(unused_imports)]
pub use encode::*;
#[allow(unused_imports)]
pub use batch::*;
#[allow(unused_imports)]
pub use sidecar::*;


#[cfg(test)]
#[path = "../../test/test_vision.rs"]
mod tests;
