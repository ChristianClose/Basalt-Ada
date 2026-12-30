//! Resident `basalt --serve` child process lifecycle, control channel, and generation bridges.


#[allow(unused_imports)]
use std::collections::{BTreeMap, HashMap};
#[allow(unused_imports)]
use std::io::{self, Write};
#[allow(unused_imports)]
use std::path::{Path, PathBuf};
#[allow(unused_imports)]
use std::sync::{Arc, Condvar};
#[allow(unused_imports)]
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
#[allow(unused_imports)]
use std::time::Duration;
#[allow(unused_imports)]
use serde_json::{Map, Value};
#[allow(unused_imports)]
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
#[allow(unused_imports)]
use tokio::process::{Child, ChildStdin};
#[allow(unused_imports)]
use tokio::sync::{mpsc, Mutex};
#[allow(unused_imports)]
use crate::engine_control::{
    classify_encode_line, encode_images_command, encode_video_command, monotonic_secs, EncodeLine,
    EncodeOutcome, QueueEmpty, ENC_TIMEOUT_S, ENC_WAIT_FLOOR_S,
};
#[allow(unused_imports)]
use crate::engine_lines::engine_line;
#[allow(unused_imports)]
use crate::engine_run::{route, EngineProc, EngineRun, QueueItem, Route};
#[allow(unused_imports)]
use crate::engine_slots::SlotState;
#[allow(unused_imports)]
use crate::engine_solo::{
    generate_once, RequestEmbeddings, SoloEngine, SoloFailure, SoloFlow, SoloLine, SoloRequest,
    SoloYield,
};
#[allow(unused_imports)]
use crate::engine_batch::{generate_batched, BatchCtx, BatchRequest, Ctl};
#[allow(unused_imports)]
use crate::engine_console::ConsoleLines;
#[allow(unused_imports)]
use crate::engine_stats::{ProgressState, PromptProgress, RunState, SlotDrafts};
#[allow(unused_imports)]
use crate::errors::{ControlFailure, ServerFailure};
#[allow(unused_imports)]
use crate::grammar::{GPROMPT_KEY, REQUEST_KEY as GRAMMAR_KEY};
#[allow(unused_imports)]
use crate::logit_bias::REQUEST_KEY as BIAS_KEY;
#[allow(unused_imports)]
use crate::logprobs::REQUEST_KEY as LOGPROBS_KEY;
#[allow(unused_imports)]
use crate::service_core::{EngineFacts, EnginePass, PassPrompt};
#[allow(unused_imports)]
use crate::suspend;
#[allow(unused_imports)]
use crate::vision::VisionEngine;
#[allow(unused_imports)]
use crate::vram;

mod protocol;
mod process;
mod feed;
mod control;
mod facts;
mod restart;
mod bridge;
mod vision_bridge;

#[allow(unused_imports)]
pub use protocol::*;
#[allow(unused_imports)]
pub use process::*;
#[allow(unused_imports)]
pub use feed::*;
#[allow(unused_imports)]
pub use control::*;
#[allow(unused_imports)]
pub use facts::*;
#[allow(unused_imports)]
pub use restart::*;
#[allow(unused_imports)]
pub use bridge::*;
#[allow(unused_imports)]
pub use vision_bridge::*;

#[cfg(test)]
#[path = "../../test/test_engine.rs"]
mod tests;
