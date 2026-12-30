//! Thread-safe RouterUnit wrapper around Mutex<ServiceCore> with phased chat and raw execution.

#[allow(unused_imports)]
use serde_json::{Map, Value};
#[allow(unused_imports)]
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
#[allow(unused_imports)]
use std::sync::{Arc, Mutex};
#[allow(unused_imports)]
use std::time::Duration;
#[allow(unused_imports)]
use crate::anthropic::ServiceItem;
#[allow(unused_imports)]
use crate::dialect::Caps;
#[allow(unused_imports)]
use crate::engine_solo::SoloFailure;
#[allow(unused_imports)]
use crate::errors::{ControlFailure, ServerFailure, MODEL_BUSY_MESSAGE};
#[allow(unused_imports)]
use crate::monitor::{Monitor, MonitorHost};
#[allow(unused_imports)]
use crate::prompt::{PromptText, PromptTokenizer};
#[allow(unused_imports)]
use crate::router::{RouterUnit, TotalsResetError};
#[allow(unused_imports)]
use crate::service_core::{CoreTokenizer, EngineFacts, LoadKind, Outcome, PassPrompt, ServiceCore};
#[allow(unused_imports)]
use crate::service_load::{run_ensure_loaded_body, vision_down_of, LOAD_FIFO_TIMEOUT, TRIM_FIFO_WAIT_S};
#[allow(unused_imports)]
use crate::service_raw::{RawItem, RawRunArgs};
#[allow(unused_imports)]
use crate::service_run::{
    ChatPrepared, ChatPrepareArgs, ChatPrompt, ChatRunArgs, PrepareFailure, ReqPrompt, ServiceFlow,
};
#[allow(unused_imports)]
use crate::service_turn::TurnWait;
#[allow(unused_imports)]
use crate::service_status::{prompt_progress_view, KvCell, PromptProgressView, SlotStats};
#[allow(unused_imports)]
use crate::telemetry::Telemetry;
#[allow(unused_imports)]
use crate::text::{ControlSource, DetokSource};

mod unit;
mod ops;
mod seam;

#[allow(unused_imports)]
pub use unit::*;
#[allow(unused_imports)]
pub use ops::*;
#[allow(unused_imports)]
pub use seam::*;

#[cfg(test)]
#[path = "../../test/test_service_unit.rs"]
mod tests;
