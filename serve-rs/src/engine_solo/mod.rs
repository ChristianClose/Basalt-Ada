//! Solo-mode generation state machine, IO/STOP-drain loop, and media re-read retry.
#![allow(dead_code)]

#[allow(unused_imports)]
use crate::engine_control::{
    attach_wake, monotonic_secs, ProgressDeadline, QueueEmpty, WakeEvent, WAIT_CAP_S,
};
#[allow(unused_imports)]
use crate::engine_lines::request_err;
#[allow(unused_imports)]
use crate::engine_run::{EngineRun, QueueItem};
#[allow(unused_imports)]
use crate::media_file::MEDIA_NEEDED;
#[allow(unused_imports)]
use crate::engine_slots::is_digit_word;
#[allow(unused_imports)]
use crate::engine_stats::{PromptProgress, RunState};
#[allow(unused_imports)]
use crate::engine::{build_gent_payload, build_ids_payload, Sampling};
#[allow(unused_imports)]
use crate::errors::RequestError;
#[allow(unused_imports)]
use crate::logprobs::{self, PickToken};
#[allow(unused_imports)]
use crate::prompt::PromptText;
#[allow(unused_imports)]
use std::collections::HashMap;
#[allow(unused_imports)]
use std::sync::Arc;
#[allow(unused_imports)]
use std::time::Duration;

mod run;
mod io;

#[allow(unused_imports)]
pub use run::*;
#[allow(unused_imports)]
pub use io::*;

#[cfg(test)]
#[path = "../../test/test_engine_solo.rs"]
mod tests;
