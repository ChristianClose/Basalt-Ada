//! `service_run.rs` — the request/turn loop: a port of `serve/service.py`'s `Service.run`
//! (lines 50–666), the ~617-line generator that yields `("event", Event)` as text arrives,
//! `("ping", None)` heartbeats, `("logprobs", (channel, entry, index))` per generated token when
//! logprobs were requested, and finally `("done", {...})`.
//!
//! Python's `run` is a generator; its Rust counterpart is a callback-driven method:
//!
//! ```text
//! pub fn run(&mut self, req: RunRequest, emit: &mut dyn FnMut(ServiceItem) -> ServiceFlow)
//!     -> Result<(), SoloFailure>
//! ```
//!
//! `emit` carries each [`ServiceItem`] to the consumer and returns a [`ServiceFlow`]: `Stop` means
//! the consumer left early — Python's `GeneratorExit` / client disconnect. On `Stop` the run winds
//! down (finish `"disconnect"`, the `settle_request` finally) and returns **without** emitting
//! `Done`, exactly as Python re-raises `GeneratorExit` before `yield "done"` (service.py:617–619).
//! `Ok(())` means the stream completed (a `Done` was emitted); `Err(SoloFailure)` is the engine
//! failure family.
//!
//! # The engine seam
//!
//! Generation is driven through [`EngineFacts::generate`] (service_core.rs), which bundles a pass's
//! arguments in an [`EnginePass`] and pushes [`SoloYield`]s (a `Token` or a `Heartbeat`) into an
//! emit closure. The default impl generates nothing; the production impl lands with the engine
//! wiring (p4-engine-control), so `run` is staged against this seam and unit-tested with a scripted
//! fake.
//!
//! # Deviations from the Python
//!
//! - `print(..., flush=True)` → `println!`.
//! - `collections.deque(maxlen=N)` → the existing `rate: Arc<Mutex<VecDeque>>` type (trimmed by
//!   [`ServiceCore::note`]).
//! - `time.time()` / `time.monotonic()` → the codebase's `now()` / `monotonic_secs()` helpers.
//! - `threading.Event` → [`WakeEvent`] (an `AtomicBool`-backed wake).
//! - **In-loop text-prompt settle.** Python checks `ids.n` and runs `_settle_text_cap` /
//!   `answer_budget` on the first token *inside* the `for t in gen:` loop. The emit closure cannot
//!   borrow the `ids` [`PromptText`] that the in-flight [`EnginePass`] mutably holds (the engine
//!   sets `ids.n` through that borrow), so the staged port performs the settle *after* the pass
//!   returns. With the default seam (no tokens) and the scripted test engine (which sets no `n`)
//!   this is unobservable; the production engine wiring revisits it.
//! - **`len(ids)` inside the loop.** For the same borrow reason the prompt length used by the
//!   per-token reuse/`st` bookkeeping is captured once per pass (`len_ids`) instead of read live.
//! - **`takes_stamps` / `soft_stops`.** Python probes `inspect.signature(engine.generate)` for a
//!   `stamps` / `stop_soon` parameter. [`EngineFacts`] has no capability query, so the port assumes
//!   the engine takes both (as the production `generate_once` does): `soft` is always created and
//!   `stamps` always handed to the pass, and the engine sets `admitted` via `or_insert`
//!   (engine_solo.rs). A fake engine that ignores them leaves `admitted` unset.
//! - **`parser_for_prompt` for an ids prompt.** The [`Dialect`] seam's `parser_for_prompt` takes a
//!   `&PromptText`; an ids prompt therefore falls back to [`Dialect::parser`]. The default
//!   `parser_for_prompt` is `parser` anyway, so this only matters for the gemma4/museglimmer
//!   prompt-reading parsers.
//! - **Setup `ValueError`s.** `reasoning_budget` / `think_close_id` / `as_written` return
//!   `Result<_, String>`; the `Err` maps to `SoloFailure::Request(RequestError::Client(..))` and
//!   propagates before the `settle` finally, as Python's raise does.

#![allow(dead_code)]

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use serde_json::{json, Map, Value};

use crate::anthropic::{DoneFacts, ServiceItem};
use crate::engine_control::WakeEvent;
use crate::engine_solo::{SoloFailure, SoloFlow, SoloYield};
use crate::engine_stats::{ProgressState, RunState, RunStats};
use crate::errors::{RequestError, ServerFailure};
use crate::grammar::{GPROMPT_KEY, REQUEST_KEY as GRAMMAR_KEY};
use crate::live::{LiveRequest, LiveState};
use crate::logprobs::{self, Channels, PickToken, REQUEST_KEY as LOGPROBS_KEY};
use crate::markup::{
    dead_markup_tail, markup_names, tool_retry_note, ToolMarkupHold, TOOL_RETRY_MIN_ROOM,
};
use crate::output_parser::Parser;
use crate::prompt::{PromptText, CLIP_KEY, REPLY_KEY};
use crate::qwen4::{py_repr, IM_END};
use crate::deepseek41_encoding::py_truthy;
use crate::service_core::{
    pass_effective, AnswerRoom, CoreTokenizer, EngineFacts, EnginePass, PassPrompt, ServiceCore,
};
use crate::service_finish::{RequestStatus, WaitingRow};
use crate::service_think::{phase_sampling, ContinuationArgs, ThinkWatch};
use crate::service_turn::TurnWait;
use crate::text::{stop_strings, ControlSource, Detokenizer, DetokSource, StopMatcher};
use crate::tool_calls::{forced_call, Event, EventKind};

// ---------------------------------------------------------------------------
// Constants mirrored from the Python (semantic names, no magic numbers).
// ---------------------------------------------------------------------------

use crate::service_core::{KEEPALIVE_S, QUOTE_CONTINUE_MAX, WRAP_SOFT_MAX};

/// Python's `serve/service.py` module-level `UNOPENED`: the parser states where thinking has not
/// started and can still be opened.
const UNOPENED: &[&str] = &["between", "header"];

// The `run` body reaches these under short alias names.
type RequestStatusAlias = RequestStatus;
type WaitingRowAlias = WaitingRow;
type TurnWaitAlias = TurnWait;
type AnswerRoomAlias = AnswerRoom;

/// The consumer's verdict on a yielded [`ServiceItem`]. `Stop` is the consumer leaving early —
/// Python's `GeneratorExit`: the run winds down and returns without emitting `Done`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ServiceFlow {
    /// The consumer took the item; keep going.
    Continue,
    /// The consumer left; wind down (finish `"disconnect"`) and stop emitting.
    Stop,
}

/// `run`'s request bundle — Python's `run` signature arguments. `ids` is a prompt that is either
/// token ids or a text prompt (modelled on [`PassPrompt`]); `cancel` is the request's wake event;
/// `live` is the optional live-request handle the run updates.
pub struct RunRequest<'a> {
    /// The prompt: token ids or text (Python's `ids`).
    pub ids: PassPrompt<'a>,
    /// Whether the reply may think (Python's `thinking`).
    pub thinking: bool,
    /// The tool schemas (Python's `tools`); `None` sends none.
    pub tools: Option<&'a [Value]>,
    /// The answer cap (Python's `max_new`).
    pub max_new: i64,
    /// The sampling overrides (Python's `sampling`); `None` sends none.
    pub sampling: Option<&'a Map<String, Value>>,
    /// The request's cancel event (Python's `cancel`).
    pub cancel: &'a Arc<WakeEvent>,
    /// The opening of the call the reply must make (Python's `force`); `None` forces nothing.
    pub force: Option<String>,
    /// The session key (Python's `session`).
    pub session: Option<&'a str>,
    /// The live-request handle the run updates (Python's `live`).
    pub live: Option<Arc<LiveRequest>>,
    /// Whether tool calls stream as they are written (Python's `stream_tools`).
    pub stream_tools: bool,
    /// Pin the request to its session's slot (Python's `pin_session`).
    pub pin_session: bool,
}

/// The chat prompt the [`RouterUnit::run`](crate::router::RouterUnit::run) seam carries: the owned
/// form of [`PassPrompt`], so a handler holding an `Arc<dyn RouterUnit>` can hand the model's
/// service its prompt without borrowing the handler's own state across the run. Python's chat
/// handler owns its prompt the same way (`handler_chat.py` runs `svc.prepare(...)`'s result).
#[derive(Debug)]
pub enum ChatPrompt {
    /// A rendered text prompt (Python's `_prepare_text`'s `PromptText` inputs): the unit builds the
    /// [`PromptText`] from its core's tokenizer and the engine settles its count through it.
    Text {
        /// The rendered prompt with its tail (Python's `PromptText`'s `text`).
        text: String,
        /// Character spans of the body where special-token text stays text (Python's `plain`).
        plain: Vec<(i64, i64)>,
        /// Character offsets of the body where tokenizing starts afresh (Python's `cuts`).
        cuts: Vec<i64>,
        /// The forced opening, encoded on its own (Python's `tail`); empty when nothing is forced.
        tail: String,
        /// The answer cap is a cap: cut to the room the context leaves (Python's `clip`).
        clip: bool,
        /// The cap was asked and is eligible for fitting (Python's `prompt.asked_max_new = max_new`
        /// when `fit_max_tokens and not unset`): the engine logs the shortening when it cuts it.
        asked: bool,
    },
    /// Token ids (Python's `_prompt_ids`' result): the media path, encoded server-side already.
    Ids(Vec<u32>),
}

/// What [`ServiceCore::prepare`](crate::service_core::ServiceCore::prepare) settled: the owned
/// form of Python's `prepare`'s `(ids, thinking, max_new)` triple.
#[derive(Debug)]
pub struct ChatPrepared {
    /// The prompt to run (Python's `ids`).
    pub prompt: ChatPrompt,
    /// Whether the reply may think (Python's `thinking`).
    pub thinking: bool,
    /// The settled answer cap (Python's `max_new`).
    pub max_new: i64,
}

/// The borrowed inputs of a chat request's preparation (Python's `prepare`'s arguments, as
/// `handler_chat.py` passes them: the converted messages, the forced tools, the request's kwargs,
/// the asked cap and the forced opening).
pub struct ChatPrepareArgs<'a> {
    /// The template messages (Python's `messages`).
    pub messages: &'a [Value],
    /// The tool schemas as the template takes them (Python's `tools`); `None` sends none.
    pub tools: Option<&'a Value>,
    /// The request's template kwargs, before the service's `thinking_kwargs` pass (Python's `kw`).
    pub kwargs: &'a Map<String, Value>,
    /// The asked answer cap; `<= 0` is unset, the rest of the context (Python's `max_new`).
    pub max_new: i64,
    /// The opening of the call the reply must make (Python's `force`); `None` forces nothing.
    pub force: Option<&'a str>,
}

/// Why a chat request could not be prepared: Python's `prepare` raises `EngineStarting` — a 503
/// the client can retry — or the request's own refusals, which [`RequestError`] classifies (the
/// 400s and the engine's own 500).
#[derive(Debug)]
pub enum PrepareFailure {
    /// Python's `EngineStarting`: the engine has no context size to plan with yet.
    Starting(String),
    /// The request's refusal or the engine's, classified as [`RequestError`] is.
    Request(RequestError),
}

/// The owned chat-request bundle: [`RunRequest`]'s fields owned, so a handler holding an
/// `Arc<dyn RouterUnit>` can run one chat request through the model's service. Python's chat
/// handler owns these the same way (`handler_chat.py`: `req`, `tools`, `max_new`, `cancel`, …).
pub struct ChatRunArgs {
    /// The prompt to run (Python's `ids`).
    pub prompt: ChatPrompt,
    /// Whether the reply may think (Python's `thinking`).
    pub thinking: bool,
    /// The tool schemas (Python's `tools`); `None` sends none.
    pub tools: Option<Vec<Value>>,
    /// The answer cap (Python's `max_new`).
    pub max_new: i64,
    /// The sampling overrides, `stop` included (Python's `sampling`); `None` sends none.
    pub sampling: Option<Map<String, Value>>,
    /// The request's cancel event (Python's `cancel`).
    pub cancel: Arc<WakeEvent>,
    /// The opening of the call the reply must make (Python's `force`); `None` forces nothing.
    pub force: Option<String>,
    /// The session key (Python's `session`).
    pub session: Option<String>,
    /// The live-request handle the run updates (Python's `live`).
    pub live: Option<Arc<LiveRequest>>,
    /// Whether tool calls stream as they are written (Python's `stream_tools`).
    pub stream_tools: bool,
    /// Pin the request to its session's slot (Python's `pin_session`).
    pub pin_session: bool,
}

/// The original prompt (`ids`), owned so a continuation can turn it into a plain id list. The
/// text case keeps the caller's [`PromptText`] by mutable reference (the engine settles `n`
/// through it); the ids case is owned because the continuation appends to it.
pub(crate) enum ReqPrompt<'a> {
    Text(&'a mut PromptText),
    Ids(Vec<u32>),
}

impl<'a> ReqPrompt<'a> {
    /// True for a text prompt (Python's `isinstance(ids, PromptText)`).
    pub(crate) fn is_text(&self) -> bool {
        matches!(self, ReqPrompt::Text(_))
    }

    /// The prompt's token count (Python's `len(ids)`): a text prompt's engine-settled `n` once the
    /// engine has counted it, else its encoded length.
    pub(crate) fn len(&mut self) -> i64 {
        match self {
            ReqPrompt::Text(pt) => match pt.n {
                Some(n) => n,
                None => pt.ids().len() as i64,
            },
            ReqPrompt::Ids(ids) => ids.len() as i64,
        }
    }

    /// Borrow the text prompt, if this is one.
    pub(crate) fn as_text(&mut self) -> Option<&mut PromptText> {
        match self {
            ReqPrompt::Text(pt) => Some(pt),
            ReqPrompt::Ids(_) => None,
        }
    }
}

/// Map a Python `ValueError` message raised during setup onto the failure family. These are
/// request-validation faults (a bad budget, an unencodable control token), so they surface as a
/// client error — the handler port may refine the variant.
fn setup_failure(message: String) -> SoloFailure {
    SoloFailure::Request(RequestError::Client(message))
}

/// True when Python's truthy `force` is set (a non-empty string).
fn force_set(force: &Option<String>) -> bool {
    force.as_deref().is_some_and(|f| !f.is_empty())
}

// ---------------------------------------------------------------------------
// The `cut` closure, as a pure function (testable without the engine/GPU).
// ---------------------------------------------------------------------------

/// Python's `cut` closure (service.py:64–81): the events with the answer text cut at a stop
/// string, and the answer's own call markup held back by the [`ToolMarkupHold`].
///
/// `stops` is `None` when the request carries no stop strings; `hold` accumulates the trailing
/// tool-call markup. Returns the events to emit (possibly trimmed) with `hold` advanced.
pub fn cut_events(
    stops: Option<&mut StopMatcher>,
    hold: &mut ToolMarkupHold,
    evs: Vec<Event>,
) -> Vec<Event> {
    let Some(stops) = stops else {
        return hold.push(evs);
    };
    let mut out: Vec<Event> = Vec::new();
    for ev in evs {
        if stops.hit().is_some() {
            break; // nothing after the stop string
        }
        if ev.kind == EventKind::Content {
            let text = stops.push(&ev.text);
            if !text.is_empty() {
                out.push(Event::content(text));
            }
            continue;
        }
        // A stop string does not span a tool call or thinking: flush the held tail as content.
        let held = stops.flush();
        if !held.is_empty() {
            out.push(Event::content(held));
        }
        out.push(ev);
    }
    hold.push(out)
}

// ---------------------------------------------------------------------------
// Small helpers the `run` body reaches by name.
// ---------------------------------------------------------------------------

/// Python's `isinstance(parser, OutputParser)` — the [`Parser`] trait's [`is_base`](Parser::is_base).
fn parser_is_output(parser: &dyn Parser) -> bool {
    parser.is_base()
}

/// Python's `wait_key = object()`: a unique per-request key for the `self.waiting` map and the FIFO
/// turn. Python uses the object's identity (`id(wait_key)`); this is a process-wide counter, which is
/// unique for the same purpose.
#[derive(Debug)]
pub struct WaitKey(usize);

impl WaitKey {
    /// A fresh, unique key.
    pub fn new() -> Self {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        WaitKey(NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
    }
    /// The key as the `self.waiting` map's index (Python's `id(wait_key)`).
    pub fn id(&self) -> usize {
        self.0
    }
    /// The key the FIFO turn waits under (the same integer).
    pub fn key(&self) -> usize {
        self.0
    }
}

impl Default for WaitKey {
    fn default() -> Self {
        Self::new()
    }
}

/// Python's `self.answer_room` is the string `"auto"` or a token count; the Rust [`AnswerRoom`] is an
/// enum. The count when it is one.
fn answer_room_value(room: &AnswerRoom) -> Option<i64> {
    match room {
        AnswerRoom::Auto => None,
        AnswerRoom::Tokens(n) => Some(*n),
    }
}

/// Python's `self._progress(last_print, st=st)` (service.py:289/348): the progress print that also
/// updates the rate window, on its one-second cadence. `rate` is the request's window in Python but
/// [`ServiceCore::progress`] ignores it (it trims the window inside [`ServiceCore::note`]).
fn self_progress<T: ControlSource + DetokSource + CoreTokenizer>(
    core: &mut ServiceCore<T>,
    last_print: f64,
    st: &Arc<Mutex<RequestStatus>>,
) -> f64 {
    core.progress(last_print, 1.0, Some(st))
}

/// Python's `run_last is not last0` freshness check as a generation comparison: the engine's `last`
/// once a run rebound it this pass, else `None`. `pass_last0` is the generation snapshotted before the
/// pass; a differing generation means this pass rebound `last` (engine_stats.rs).
pub(crate) fn fresh_last_for(pass_last0: Option<&RunState>, run_last: Option<&RunState>) -> Option<RunStats> {
    let base_gen = pass_last0.map(|r| r.last_gen).unwrap_or(u64::MAX);
    run_last
        .filter(|rl| rl.last_gen != base_gen)
        .map(|rl| rl.last.clone())
}

/// The prompt the engine is reading right now: a continuation's id list once one has happened, else
/// the original prompt's ids (a text prompt's engine-settled count, else its encoding). Python reads
/// `prompt.ids()` / `len(prompt)` at the checkpoints that extend the prompt.
pub(crate) fn current_prompt_ids(ids: &mut ReqPrompt, cont: Option<&Vec<u32>>) -> Vec<u32> {
    if let Some(v) = cont {
        return v.clone();
    }
    match ids {
        ReqPrompt::Text(pt) => pt.ids(),
        ReqPrompt::Ids(v) => v.clone(),
    }
}

/// Python's `is_rest_of_ctx` (service.py:250–260): true when this pass's first token would land
/// exactly at the end of the context, so the engine's EOS is not counted against the reply. `ids_clip`
/// is the original prompt's clip flag; `prompt_n` the current prompt's length (a continuation's id
/// count, or the text prompt's engine-settled `n`, `None` when that is unset — Python returns false
/// there). The per-token call site reads these once per pass (the in-flight pass borrows the prompt),
/// mirroring the module docs' captured-`len` deviation.
fn is_rest_of_ctx(
    ids_clip: bool,
    prompt_n: Option<i64>,
    engine: &Arc<dyn EngineFacts>,
    max_new: i64,
    n_pass0: i64,
) -> bool {
    // `self.engine.max_context or getattr(self.engine, "known_ctx", 0)` — max_context when set.
    let max_ctx = engine.max_context() as i64;
    let ctx_now = if max_ctx != 0 { max_ctx } else { engine.known_ctx() as i64 };
    if !(ids_clip && ctx_now > 0) {
        return false;
    }
    let Some(prompt_n) = prompt_n else {
        return false; // Python: `if prompt.n is None: return False`
    };
    max_new - n_pass0 == ctx_now - crate::errors::CTX_SLACK - prompt_n
}

/// The `is_rest_of_ctx` inputs read off the live prompt: the original prompt's clip flag and the
/// current prompt's length (a continuation's, else the text prompt's settled `n`).
fn rest_of_ctx_inputs(ids: &ReqPrompt, cont: Option<&Vec<u32>>) -> (bool, Option<i64>) {
    let ids_clip = match ids {
        ReqPrompt::Text(pt) => pt.clip,
        ReqPrompt::Ids(_) => false,
    };
    let prompt_n = match cont {
        Some(v) => Some(v.len() as i64),
        None => match ids {
            ReqPrompt::Text(pt) => pt.n,
            ReqPrompt::Ids(v) => Some(v.len() as i64),
        },
    };
    (ids_clip, prompt_n)
}

/// Python's gprompt0 checkpoint (service.py:171–183): the token count the forced opening occupies, so
/// a grammar-backed forced call does not re-read the opening it already carries. A text prompt with a
/// `tail` settles its cap first (which also settles `max_new`); a plain id list measures the opening's
/// encoding. `None` for a text prompt without a tail (Python leaves `gprompt0` unset there).
fn compute_gprompt0<T: CoreTokenizer>(
    ids: &mut ReqPrompt,
    max_new: &mut i64,
    opening_text: &str,
    tok: &T,
    max_context: i64,
) -> Option<i64> {
    match ids {
        ReqPrompt::Text(pt) if !pt.tail.is_empty() => {
            let tail_n = tok.encode(&pt.tail, true, &[], &[]).len() as i64;
            match pt.resolve(*max_new, max_context) {
                // A `ContextOverflow` here would raise out of Python's `run`; the staged port drops
                // the checkpoint instead (the gprompt marker is an optimisation, not a correctness key).
                Ok((resolved, new_max)) => {
                    *max_new = new_max;
                    Some(resolved.len() as i64 - tail_n)
                }
                Err(_) => None,
            }
        }
        ReqPrompt::Text(_) => None,
        ReqPrompt::Ids(v) => {
            let tail_n = tok.encode(opening_text, true, &[], &[]).len() as i64;
            Some(v.len() as i64 - tail_n)
        }
    }
}

/// Map an [`ServerFailure`] from `ensure_loaded` onto the `run` failure family: the engine-death
/// variants keep their names, everything else is an engine error carrying its message.
fn server_to_solo(e: ServerFailure) -> SoloFailure {
    match e {
        ServerFailure::EngineDied(msg) => SoloFailure::Died(msg),
        ServerFailure::EngineSilent(msg) => SoloFailure::Silent(msg),
        other => SoloFailure::Request(RequestError::Engine(other.message().to_string())),
    }
}

/// The `done` line's `timings` as JSON (Python passes the engine's timings dict straight through);
/// the Rust [`Timings`] serialises under llama.cpp's own key names.
pub(crate) fn timings_value(t: &crate::service_core::Timings) -> Value {
    json!({
        "cache_n": t.cache_n,
        "prompt_n": t.prompt_n,
        "prompt_ms": t.prompt_ms,
        "prompt_per_token_ms": t.prompt_per_token_ms,
        "prompt_per_second": t.prompt_per_second,
        "predicted_n": t.predicted_n,
        "predicted_ms": t.predicted_ms,
        "predicted_per_token_ms": t.predicted_per_token_ms,
        "predicted_per_second": t.predicted_per_second,
        "read_ms": t.read_ms,
        "read_per_second": t.read_per_second,
        "decode_windows": t.decode_windows,
        "draft_n": t.draft_n,
        "draft_n_accepted": t.draft_n_accepted,
    })
}

// ---------------------------------------------------------------------------
// The per-pass mutable state the engine's emit closure drives.
// ---------------------------------------------------------------------------

/// The state one engine pass mutuates through its [`SoloYield`] callback: the per-pass counters and
/// flags, the reply objects the per-token loop drives (parser, detokenizer, stop matcher, held tool
/// markup, logprob channels, thinking watch), and the per-request references they hang off. Python
/// holds these as plain locals of `run`; the callback-driven port groups them so the closure can
/// borrow them mutably for the duration of the pass. [`ServiceCore::run`] snapshots the owned flags
/// out and drops the struct before the post-pass logic, which then uses the originals directly.
struct PassLoop<'a, T: DetokSource> {
    // per-pass snapshots (copies)
    n: i64,
    n_pass0: i64,
    last_print: f64,
    last_out: f64,
    len_ids: i64,
    /// The generation `engine.last` had before the request; a differing generation means a run
    /// rebound it (Python's `run_last is not engine_last0`).
    engine_last0_gen: u64,
    /// The generation `engine.last` had before THIS pass (Python's `pass_last0`), for the freshness
    /// check the budget block's `pass_effective` makes.
    pass_last0_gen: u64,
    /// Whether the thinking phase already stopped this pass (Python's `phase_stopped`).
    phase_stopped: bool,
    /// Whether this pass runs under an engine-imposed token cap (Python's `capped`).
    capped: bool,
    /// The `is_rest_of_ctx` inputs captured before the pass borrows the prompt (Python reads them
    /// live inside the loop; the in-flight pass holds the prompt, so they are snapshotted per pass).
    rest_ids_clip: bool,
    rest_prompt_n: Option<i64>,
    // per-pass flags (owned)
    wrap: bool,
    looped: bool,
    loop_reason: String,
    reopened: bool,
    asked: bool,
    drained: bool,
    resumed: bool,
    ended_thinking: bool,
    opens: bool,
    over: bool,
    broke: bool,
    disconnected: bool,
    /// The answer lead a reopened-then-closed thinking forces (Python's `forced_answer_lead`).
    forced_answer_lead: Option<String>,
    // per-pass constants (copies)
    one_call: bool,
    phase_thinking: bool,
    may_think: bool,
    thinking: bool,
    // per-request reply objects (references)
    parser: &'a mut Box<dyn Parser>,
    detok: &'a mut Detokenizer<T>,
    hold: &'a mut ToolMarkupHold,
    stops: &'a mut Option<StopMatcher>,
    lp_channels: &'a mut Option<Channels>,
    watch: &'a mut ThinkWatch,
    tail: &'a mut String,
    raw_ids: &'a mut Vec<u32>,
    // per-request mutable locals (references)
    seg: &'a mut Vec<u32>,
    thought: &'a mut i64,
    thinking_n: &'a mut i64,
    max_new: &'a mut i64,
    cap: &'a mut i64,
    budget: &'a mut Option<i64>,
    budget_ready: &'a mut bool,
    force: &'a mut Option<String>,
    reopen_force: &'a mut Option<String>,
    left_thinking: &'a mut bool,
    was_thinking: &'a mut bool,
    thinking_closed: &'a mut bool,
    reopen_closes: &'a mut u32,
    quoted: &'a mut bool,
    quoted_n: &'a mut u32,
    marker: &'a mut String,
    answered: &'a mut bool,
    pt_settled: &'a mut bool,
    finish: &'a mut String,
    closed_early: &'a mut bool,
    // per-request shared (references)
    tools: Option<&'a [Value]>,
    live: Option<&'a LiveRequest>,
}

/// Python's `for t in gen:` body for one generated token (service.py:293–437): the stop-token
/// handlings, detokenise + parse + cut, the logprob entry, the reuse/progress bookkeeping, the
/// keep-alive ping, and the stop-string / thinking-loop / reopen / answer-now / force state machines.
/// Returns [`SoloFlow::Stop`] for Python's `break` (with `pl.broke` set) or a consumer disconnect
/// (with `pl.disconnected` set); [`SoloFlow::Continue`] otherwise.
#[allow(clippy::too_many_arguments)]
fn token_step<T>(
    core: &mut ServiceCore<T>,
    engine: &Arc<dyn EngineFacts>,
    st: &Arc<Mutex<RequestStatus>>,
    rate: &Arc<Mutex<VecDeque<(f64, i64)>>>,
    soft: Option<&Arc<WakeEvent>>,
    pl: &mut PassLoop<'_, T>,
    emit: &mut dyn FnMut(ServiceItem) -> ServiceFlow,
    pick: PickToken,
) -> SoloFlow
where
    T: ControlSource + DetokSource + CoreTokenizer,
{
    let t = pick.id as u32;
    pl.n += 1;

    // ── The engine's end token (service.py:294–320) ──────────────────────────────────────
    if core.stop_ids().contains(&t) {
        let state = pl.parser.state();
        // It closes a thinking block at a clean point: the turn ended inside the thinking.
        if state == "reasoning" && !*pl.closed_early && pl.parser.buf().is_empty() && !pl.detok.pending()
        {
            pl.n -= 1;
            pl.ended_thinking = true;
            pl.broke = true;
            return SoloFlow::Stop;
        }
        // It ends a forced call's opening at a clean point: write the call.
        let forced = pl.force.as_deref().is_some_and(|f| !f.is_empty());
        let opens_at = (core.dialect.thinks_in_blocks()
            && pl.parser.buf().is_empty()
            && (state == "between" || state == "content"))
            || (core.dialect.closes_message_for_call()
                && ((state == "content" && pl.parser.buf().is_empty()) || state == "header"));
        if forced && !pl.detok.pending() && opens_at {
            pl.n -= 1;
            pl.opens = true;
            pl.broke = true;
            return SoloFlow::Stop;
        }
        // It is a quoted marker the answer ended on: the reply goes on with it as text.
        if state == "content"
            && *pl.quoted_n < QUOTE_CONTINUE_MAX as u32
            && !pl.detok.pending()
            && pl.parser.buf().trim_matches('\n').is_empty()
            && pl.parser.ends_in_quote()
        {
            pl.n -= 1;
            *pl.quoted = true;
            *pl.marker = core.tok.decode_all(&[t]);
            *pl.quoted_n += 1;
            pl.broke = true;
            return SoloFlow::Stop;
        }
        // A plain end token: the reply stopped on its own.
        *pl.finish = "stop".to_string();
        pl.raw_ids.push(t);
        pl.broke = true;
        return SoloFlow::Stop;
    }

    // ── Decode, parse, cut (service.py:321–330) ──────────────────────────────────────────
    pl.raw_ids.push(t);
    pl.seg.push(t);
    let reasoning = pl.parser.state() == "reasoning";
    pl.watch.token(t, reasoning);
    if reasoning {
        *pl.thinking_n += 1;
    }
    let piece = pl.detok.push(t);
    {
        // `tail = (tail + piece)[-2:]` — the last two characters written.
        let mut s = std::mem::take(pl.tail);
        s.push_str(&piece);
        let take: String = s.chars().rev().take(2).collect();
        *pl.tail = take.chars().rev().collect();
    }
    let state0 = pl.parser.state();
    let fed = pl.parser.feed(&piece);
    let evs = cut_events(pl.stops.as_mut(), &mut *pl.hold, fed);
    if !*pl.answered
        && evs
            .iter()
            .any(|ev| matches!(ev.kind, EventKind::Content | EventKind::ToolStart | EventKind::ToolCall))
    {
        *pl.answered = true;
    }
    // The state machines below read these events; Python iterates the list without consuming it, but
    // the emit loop moves `evs`, so their verdicts are computed here first.
    let evs_tool_or_answer = evs.iter().any(
        |ev| {
            matches!(ev.kind, EventKind::ToolStart | EventKind::ToolCall)
                || (ev.kind == EventKind::Content && !ev.text.trim().is_empty())
        },
    );
    let evs_has_tool_call = evs.iter().any(|ev| ev.kind == EventKind::ToolCall);
    let evs_has_tool = evs.iter().any(|ev| matches!(ev.kind, EventKind::ToolStart | EventKind::ToolCall));

    // ── Logprobs (service.py:331–340) ────────────────────────────────────────────────────
    if let Some(ch) = pl.lp_channels.as_mut() {
        let entry = if pick.lp.is_some() {
            let tok_ref = &core.tok;
            let bytes_of = |id: i64| -> Vec<u8> {
                let uid = id as u32;
                tok_ref
                    .token_bytes_at(uid)
                    .map(|b| b.to_vec())
                    .unwrap_or_else(|| tok_ref.decode_all(&[uid]).into_bytes())
            };
            Some(logprobs::entry(&bytes_of, &pick))
        } else {
            None
        };
        // Trailing chars a finished call left buffered belong to the next channel, not this one.
        let held = pl.hold.text().chars().count()
            + if state0 == "call"
                && pl.parser.state() == "content"
                && evs.iter().any(|ev| ev.kind == EventKind::ToolCall)
            {
                pl.parser.buf().chars().count()
            } else {
                0
            };
        let items = ch.token(entry, state0, pl.parser.state(), &evs, held);
        for item in items {
            if emit(ServiceItem::Logprobs(item.0, item.1, item.2)) == ServiceFlow::Stop {
                pl.disconnected = true;
                return SoloFlow::Stop;
            }
        }
    }
    core.note(pl.n, &evs, Some(st), Some(rate));

    // ── The prefix reuse, once the engine reports it (service.py:342–347) ────────────────
    if st.lock().unwrap().reused.is_none() {
        if let Some(rl) = engine.last() {
            if rl.last_gen != pl.engine_last0_gen && rl.last.reused.is_some() {
                let reused = rl.last.reused.unwrap().min(pl.len_ids);
                st.lock().unwrap().reused = Some(reused);
            }
        }
    }
    pl.last_print = self_progress(core, pl.last_print, st);

    // ── Emit the events (service.py:349–355) ─────────────────────────────────────────────
    let had_events = !evs.is_empty();
    for ev in evs {
        if emit(ServiceItem::Event(ev)) == ServiceFlow::Stop {
            pl.disconnected = true;
            return SoloFlow::Stop;
        }
    }
    if had_events {
        pl.last_out = crate::engine_control::monotonic_secs();
    } else if crate::engine_control::monotonic_secs() - pl.last_out >= KEEPALIVE_S {
        pl.last_out = crate::engine_control::monotonic_secs();
        if emit(ServiceItem::Ping) == ServiceFlow::Stop {
            pl.disconnected = true;
            return SoloFlow::Stop;
        }
    }

    // ── A stop string ended the answer (service.py:356–358) ──────────────────────────────
    if pl.stops.as_ref().is_some_and(|s| s.hit().is_some()) {
        *pl.finish = "stop".to_string();
        pl.broke = true;
        return SoloFlow::Stop;
    }

    // ── The thinking looped or stagnated (service.py:359–366) ────────────────────────────
    let think_stagnated = pl
        .watch
        .stagnated(&piece, pl.parser.state() == "reasoning", core.thinking_max_codeblocks as usize);
    let looped = (core.thinking_loop_tokens != 0 && pl.watch.run_n() as i64 >= core.thinking_loop_tokens)
        || !think_stagnated.is_empty();
    if looped
        && pl.parser.state() == "reasoning"
        && pl.parser.buf().is_empty()
        && !pl.detok.pending()
    {
        pl.wrap = true;
        pl.looped = true;
        pl.loop_reason = if !think_stagnated.is_empty() {
            think_stagnated
        } else {
            format!("repeated one token {} times", pl.watch.run_n())
        };
        pl.watch.reset_fences();
        pl.broke = true;
        return SoloFlow::Stop;
    }

    // ── A forced call the model may or may not make on its own (service.py:367–378) ──────
    if pl.reopen_force.is_some() {
        if evs_tool_or_answer {
            *pl.reopen_force = None; // the model answered or called on its own: leave it
        } else if pl.parser.state() != "reasoning" {
            // a block that thought, then closed with no answer or call after it
            *pl.left_thinking = *pl.left_thinking || *pl.was_thinking;
        } else if *pl.left_thinking && pl.parser.buf().is_empty() && !pl.detok.pending() {
            // a second thinking block with nothing said: close it and write the call
            *pl.force = pl.reopen_force.clone();
            *pl.reopen_force = None;
            pl.wrap = true;
            pl.reopened = true;
            pl.broke = true;
            return SoloFlow::Stop;
        } else {
            *pl.was_thinking = true;
        }
    }

    // ── The thinking reopened after an answer or call (service.py:379–386) ───────────────
    if *pl.thinking_closed
        && *pl.reopen_closes < 2
        && pl.parser.state() == "reasoning"
        && pl.parser.buf().is_empty()
        && !pl.detok.pending()
        && core.dialect.answer_lead_for(None) != core.dialect.answer_lead_for(pl.tools)
    {
        pl.wrap = true;
        pl.looped = true;
        pl.loop_reason = "reopened after closing".to_string();
        pl.forced_answer_lead = Some(core.dialect.answer_lead_for(None));
        *pl.reopen_closes += 1;
        pl.broke = true;
        return SoloFlow::Stop;
    }

    // ── No second call after a forced one (service.py:387–389) ───────────────────────────
    if pl.one_call && evs_has_tool_call {
        *pl.finish = "stop".to_string();
        pl.broke = true;
        return SoloFlow::Stop;
    }

    // ── The thinking phase stopped: let the next pass answer (service.py:390–398) ────────
    if pl.phase_thinking
        && !pl.phase_stopped
        && pl.parser.state() != "reasoning"
        && !(UNOPENED.contains(&pl.parser.state()) && *pl.thinking_n == 0 && !*pl.answered)
        && pl.parser.buf().is_empty()
        && !pl.detok.pending()
    {
        if let Some(s) = soft {
            s.set(); // the tag closed the thinking: the next pass answers
            pl.phase_stopped = true;
        } else if pl.n < *pl.max_new && !force_set(pl.force) {
            pl.resumed = true; // no soft stop: end this pass at the phase boundary
            pl.broke = true;
            return SoloFlow::Stop;
        }
    }

    // ── The thinking budget ran out (service.py:399–418) ─────────────────────────────────
    let budget_now = *pl.budget;
    if budget_now.is_some_and(|b| b != 0) && pl.parser.state() == "reasoning" {
        let budget = budget_now.unwrap();
        *pl.thought += 1;
        let capped = pl.capped;
        if *pl.thought >= budget
            && !pl.over
            && pl.parser.buf().is_empty()
            && !pl.detok.pending()
            && !(capped && pl.n - pl.n_pass0 >= *pl.cap)
        {
            // The live room a wrap-up would need; the engine's own cap and a missing soft stop
            // both mean the wrap-up does not fit, so close the thinking here instead.
            let run_last = engine.last();
            let fresh_last = run_last
                .filter(|rl| rl.last_gen != pl.pass_last0_gen)
                .map(|rl| rl.last.clone());
            let pp: ProgressState = engine.prompt_progress().unwrap_or_default();
            let ctx_now = (engine.max_context() as i64).max(engine.known_ctx() as i64);
            let rest_of_ctx =
                is_rest_of_ctx(pl.rest_ids_clip, pl.rest_prompt_n, engine, *pl.max_new, pl.n_pass0);
            let (_, live_room, _) = pass_effective(
                fresh_last.as_ref(),
                &pp,
                ctx_now,
                *pl.cap,
                *pl.max_new,
                pl.n,
                pl.seg.len() as i64,
                rest_of_ctx,
                false,
                true,
            );
            if capped || soft.is_none() || live_room - core.wrap_up_cost() < 2 * WRAP_SOFT_MAX {
                pl.wrap = true;
                pl.broke = true;
                return SoloFlow::Stop;
            }
            // the pass goes on past the budget: the engine stops at its own pace and the tokens it
            // still writes are kept, so the next pass extends what it holds
            if let Some(s) = soft {
                s.set();
            }
            pl.over = true;
        } else if pl.over
            && *pl.thought >= budget + WRAP_SOFT_MAX
            && pl.parser.buf().is_empty()
            && !pl.detok.pending()
        {
            // the engine did not stop soon enough: the answer keeps its room
            pl.wrap = true;
            pl.broke = true;
            return SoloFlow::Stop;
        }
    }

    // ── The live request's state (service.py:419–428) ────────────────────────────────────
    if let Some(live) = pl.live {
        let state = pl.parser.state();
        let thinking_state =
            state == "reasoning" || (pl.thinking && UNOPENED.contains(&state) && !*pl.answered);
        live.set_state(if thinking_state {
            LiveState::Thinking
        } else {
            LiveState::Answering
        });
        if live.answer_now_is_set() && state == "reasoning" {
            if let Some(s) = soft {
                s.set(); // the close follows the engine's last token
            } else if pl.parser.buf().is_empty() && !pl.detok.pending() {
                pl.wrap = true;
                pl.asked = true;
                pl.broke = true;
                return SoloFlow::Stop;
            }
        }
    }

    // ── A forced call the model has not made yet (service.py:429–437) ────────────────────
    if force_set(pl.force) {
        if evs_has_tool {
            *pl.force = None; // the model is writing a call of its own
        } else if (pl.parser.state() == "content"
            || (core.dialect.thinks_in_blocks()
                && state0 == "reasoning"
                && pl.parser.state() == "between"))
            && pl.parser.buf().is_empty()
            && !pl.detok.pending()
        {
            pl.opens = true; // at a clean point right after the thinking
            pl.broke = true;
            return SoloFlow::Stop;
        }
    }

    SoloFlow::Continue
}

// ---------------------------------------------------------------------------
// The ported `Service.run`.
// ---------------------------------------------------------------------------

impl<T: ControlSource + DetokSource + crate::service_core::CoreTokenizer> ServiceCore<T> {
    /// Run one request: drive the engine pass-by-pass, emit events/pings/logprobs through `emit`,
    /// and finish with a `Done`. A faithful callback-driven mirror of `serve/service.py`'s
    /// `Service.run` (lines 50–666); see the module docs for the deviations.
    pub fn run(
        &mut self,
        req: RunRequest,
        emit: &mut dyn FnMut(ServiceItem) -> ServiceFlow,
    ) -> Result<(), SoloFailure> {
        // `live.thinking = bool(thinking)`.
        if let Some(live) = &req.live {
            live.set_thinking(req.thinking);
        }

        let mut ids: ReqPrompt = match req.ids {
            PassPrompt::Text(pt) => ReqPrompt::Text(pt),
            PassPrompt::Ids(slice) => ReqPrompt::Ids(slice.to_vec()),
        };
        let tools: Option<Vec<Value>> = req.tools.map(<[_]>::to_vec);
        let tools_ref: Option<&[Value]> = tools.as_deref();
        let mut max_new: i64 = req.max_new;
        let thinking = req.thinking;
        let stream_tools = req.stream_tools;
        let pin_session = req.pin_session;
        let session: Option<String> = req.session.map(str::to_string);
        let cancel: Arc<WakeEvent> = Arc::clone(req.cancel);
        let live: Option<Arc<LiveRequest>> = req.live.clone();
        let mut force: Option<String> = req.force.clone();

        // `spec = (sampling or {}).get(GRAMMAR_KEY)`.
        let mut sampling: Value = req
            .sampling
            .map(|m| Value::Object(m.clone()))
            .unwrap_or(Value::Null);
        let spec: Option<Value> = sampling.get(GRAMMAR_KEY).cloned();

        // The grammar guard (service.py:24–31): a grammar-backed reply thinks only when the request
        // does, so hold it from its first token with a thinking-forbidding grammar.
        let spec_is_dict = spec.as_ref().is_some_and(Value::is_object);
        if !thinking
            && self.grammar_engine
            && (self.dialect.thinks_in_blocks()
                || ((self.dialect.grammar_bans_thinking() || (force_set(&force) && self.dialect.closes_message_for_call()))
                    && spec_is_dict))
        {
            let base = spec
                .clone()
                .filter(Value::is_object)
                .unwrap_or_else(|| {
                    json!({ "kind": "text", "calls": tools_ref.is_some_and(|t| !t.is_empty()) })
                });
            let mut merged = base.as_object().cloned().unwrap_or_default();
            merged.insert("think".to_string(), json!(false));
            let mut map = sampling.as_object().cloned().unwrap_or_default();
            map.insert(GRAMMAR_KEY.to_string(), Value::Object(merged));
            sampling = Value::Object(map);
        }

        // `budget = self.reasoning_budget(sampling) if thinking else None`.
        let mut budget: Option<i64> = if thinking {
            self.reasoning_budget(&sampling, true).map_err(setup_failure)?
        } else {
            None
        };
        // Python feeds `budget_asked` / `budget_req` (the budget and the sampling before the answer
        // room / defaults) to `_settle_text_cap` / `answer_budget` *inside* the token loop. The
        // deferred settle (see the module's "In-loop text-prompt settle" deviation) re-derives both
        // after the pass, so these staged captures are deliberately unused for now.
        let _budget_asked = budget;
        let _budget_req: Value = sampling.clone();
        let mut budget_ready = false;

        // `sampling = self.with_defaults(sampling)`.
        let sampling_opt = if sampling.is_null() { None } else { Some(&sampling) };
        sampling = self.with_defaults(sampling_opt);

        // A request that runs its thinking at its own temperature needs the tag that ends it.
        if thinking && !sampling.is_null() && sampling.get("thinking_temperature").is_some() {
            let mut map = sampling.as_object().cloned().unwrap_or_default();
            if map.get("think_close").is_none() {
                let close = self.think_close_id().map_err(setup_failure)?;
                map.insert("think_close".to_string(), json!(close));
            }
            if map.get("think_close_seq").is_none() {
                let seq = self.think_close_seq();
                if seq.len() > 1 && seq.len() <= 4 {
                    let joined: Vec<String> = seq.iter().map(u32::to_string).collect();
                    map.insert("think_close_seq".to_string(), json!(joined.join(",")));
                }
            }
            sampling = Value::Object(map);
        }

        // The reply parser. An ids prompt falls back to `parser` (see the module docs).
        let mut parser: Box<dyn Parser> = match &mut ids {
            ReqPrompt::Text(pt) => self
                .dialect
                .parser_for_prompt(pt, thinking, tools_ref, stream_tools, spec.as_ref()),
            ReqPrompt::Ids(_) => self.dialect.parser(thinking, tools_ref, stream_tools),
        };

        // `declared = [t.get("name") for t in tools or [] if t.get("name")]`.
        let declared: Vec<String> = tools_ref
            .unwrap_or(&[])
            .iter()
            .filter_map(|t| t.get("name").and_then(Value::as_str))
            .map(str::to_string)
            .collect();

        // The held-back tool markup (armed only for a real OutputParser with declared tools).
        let mut hold = ToolMarkupHold::new(
            !declared.is_empty() && parser_is_output(&*parser) && !force_set(&force),
        );
        let mut markup_retried: Option<Value> = None; // the retry's report for the done line
        let mut parser_done = false; // the retry finished the parser early
        let mut deferred_evs: Vec<Event> = Vec::new(); // final parser events held until logprobs flush

        let marks = self.marks().map_err(setup_failure)?;
        let mut detok = Detokenizer::new(self.tok.clone(), marks);
        let mut n: i64 = 0;
        let mut finish = "length".to_string();

        let mut lp_channels: Option<Channels> = if sampling.get(LOGPROBS_KEY).is_some() {
            Some(Channels::new(thinking))
        } else {
            None
        };
        let mut thinking_n: i64 = 0; // tokens written while thinking
        let mut wrap_up: Option<String> = None; // why the server closed the thinking itself
        let mut answered = false; // any content or tool event emitted

        // The stop strings + matcher.
        let stop_list = stop_strings(if sampling.is_null() { None } else { Some(&sampling) })
            .map_err(setup_failure)?;
        let mut stops: Option<StopMatcher> = if stop_list.is_empty() {
            None
        } else {
            Some(StopMatcher::new(&stop_list))
        };

        let has_grammar = sampling.get(GRAMMAR_KEY).is_some_and(Value::is_object);
        let one_call = self.dialect.forced_call_ends_reply()
            && force_set(&force)
            && force.as_deref().unwrap_or("").trim_end().ends_with('>');

        // `opening` / `forced_now` / `opening_text`; the parser reads the forced opening as if the
        // model had written it.
        let mut opening: Vec<Event> = Vec::new();
        let forced_now = force_set(&force) && !thinking;
        let opening_text = if forced_now {
            format!("{}{}", self.dialect.nothink_lead(), force.clone().unwrap_or_default())
        } else {
            String::new()
        };
        if forced_now {
            let written = self.as_written(&opening_text).map_err(setup_failure)?;
            opening = parser.feed(&written);
            force = None;
        }

        let mut reopen_force: Option<String> = None; // force a call when thinking reopens
        let mut left_thinking = false; // a thinking block closed with no answer or call after it
        let mut was_thinking = false; // the model has thought in this reply
        if self.force_call_on_reopen && thinking && tools_ref.is_some() && force.is_none() && self.dialect.thinks_in_blocks() {
            let opening = |name: &str| self.dialect.forced_opening(Some(name));
            reopen_force = forced_call(&json!("required"), tools.as_ref(), Some(&opening))
                .map(|(_, o)| o)
                .unwrap_or(None);
        }

        let mut tail = String::new(); // the last characters written (the newlines before a call)
        let mut reused0: Option<i64> = None; // reused prefix of the request's first engine run
        let mut prompt_ms0: Option<f64> = None; // the first engine run's prompt read time
        let mut timings: Option<crate::service_core::Timings> = None;
        let mut raw_ids: Vec<u32> = Vec::new(); // every generated id (--debug)
        let emb: Option<String> = self.embeddings.borrow().clone();
        let emb_ref: Option<&str> = emb.as_deref();

        // identity token: only a DONE line replaces engine.last.
        let engine: Arc<dyn EngineFacts> = Arc::clone(&self.engine);
        let engine_last0: Option<RunState> = engine.last();

        let path: Option<String> = self.request_ctx.path.clone();
        let path_ref: &str = path.as_deref().unwrap_or("");
        let par = engine.batch() != 0;
        let st: Arc<Mutex<RequestStatusAlias>> = if par {
            Arc::new(Mutex::new(RequestStatusAlias::default()))
        } else {
            Arc::clone(&self.status)
        };
        let rate: Arc<Mutex<VecDeque<(f64, i64)>>> = if par {
            Arc::new(Mutex::new(VecDeque::new()))
        } else {
            Arc::clone(&self.rate)
        };
        let wait_key = WaitKey::new();
        let arrived: f64 = self.request_ctx.arrived.unwrap_or_else(crate::service_core::now);
        let mut stamps: HashMap<String, f64> = HashMap::new();
        let mut kv_refused: Option<&'static str> = None; // "admit" or "grow"

        // Queue bookkeeping: `self.status["queued"] += 1` + the `waiting` entry.
        {
            let mut status = self.status.lock().unwrap();
            status.queued += 1;
        }
        self.waiting.insert(
            wait_key.id(),
            WaitingRowAlias {
                api: if path_ref == "/v1/messages" { "anthropic".to_string() } else { "openai".to_string() },
                model: self
                    .request_ctx
                    .model
                    .clone()
                    .unwrap_or_else(|| self.model.clone()),
                prompt_tokens: ids.len(),
                started: crate::service_core::now(),
                live: live.clone(),
            },
        );

        // ── The turn wait (service.py:121–126) ────────────────────────────────────────────────
        let cancel_check = {
            let cancel = Arc::clone(&cancel);
            move || cancel.is_set()
        };
        // Python's queue-wait keep-alive yields pings; the staged port's never disconnects (the turn
        // wait's `cancel` covers cancellation; a consumer that leaves during the queue wait is
        // noticed at the first emit instead).
        let mut keepalive = || true;
        let turn = match self.wait_turn(&cancel_check, wait_key.key(), &mut keepalive) {
            TurnWaitAlias::Acquired(guard) => Some(guard),
            TurnWaitAlias::Cancelled => {
                // Cancelled while queued: a minimal cancel-done, no settle (service.py:124–126).
                let _ = emit(ServiceItem::Done(DoneFacts {
                    finish: "cancel".to_string(),
                    completion_tokens: 0,
                    reasoning_tokens: 0,
                    reused: Some(0),
                    prompt_tokens: 0,
                    timings: None,
                    stop_sequence: None,
                    reasoning_wrap_up: None,
                    tool_markup_retry: None,
                    unread_tool_markup: None,
                }));
                self.waiting.remove(&wait_key.id());
                return Ok(());
            }
            TurnWaitAlias::Closed => {
                // The consumer closed us at a ping: unqueued, the request ends (GeneratorExit).
                self.waiting.remove(&wait_key.id());
                return Ok(());
            }
        };

        // ── The request body (the `with turn:` / `try:` block) ─────────────────────────────────
        let mut body_err: Option<SoloFailure> = None;
        let mut disconnected = false;

        // `start_request` reads the prompt's length for its initial `prompt_tokens`; a text prompt's
        // ids are encoded here (and cached) so the length is real.
        let ids_for_start: Vec<u32> = current_prompt_ids(&mut ids, None);
        self.start_request(
            &st,
            &rate,
            par,
            wait_key.key(),
            path_ref,
            &ids_for_start,
            max_new,
            live.as_ref().map(|l| Arc::clone(l)),
        );

        // `ensure_loaded` + the `forced_now` grammar checkpoint (service.py:131–150). On failure:
        // `st["busy"] = False` and the error propagates after the settle finally.
        let mut gprompt0: Option<i64> = None;
        match self.ensure_loaded() {
            Ok(()) => {
                if forced_now && has_grammar {
                    gprompt0 = compute_gprompt0(
                        &mut ids,
                        &mut max_new,
                        &opening_text,
                        &self.tok,
                        engine.max_context() as i64,
                    );
                }
            }
            Err(e) => {
                st.lock().unwrap().busy = false;
                body_err = Some(server_to_solo(e));
            }
        }
        if let Some(g) = gprompt0 {
            if g > 0 && (g as i64) < ids.len() {
                let mut map = sampling.as_object().cloned().unwrap_or_default();
                map.insert(GPROMPT_KEY.to_string(), json!(g));
                sampling = Value::Object(map);
            } else {
                gprompt0 = None;
            }
        }

        if body_err.is_none() {
            // `st.update(prompt_tokens=len(ids), max_tokens=max_new, started=started)`.
            let started = crate::service_core::now();
            {
                let mut s = st.lock().unwrap();
                s.prompt_tokens = ids.len() as i64;
                s.max_tokens = max_new;
                s.started = started;
            }
            if stamps.is_empty() {
                // `if not takes_stamps: stamps["admitted"] = started` — the staged port always hands
                // `stamps` to the engine, which sets `admitted` itself; this is the fallback for an
                // engine that does not (a fake), so `settle_request` still sees an admission time.
                stamps.insert("admitted".to_string(), started);
            }
            let before: Option<RunState> = engine.last();
            let mut last_print = crate::service_core::now();
            if let Some(l) = &live {
                l.set_state(LiveState::Prompt);
            }

            // `prompt, thought = ids, 0`. Before a continuation the engine's prompt IS `ids`; after
            // one it is a plain id list (`cont_prompt`).
            let mut cont_prompt: Option<Vec<u32>> = None;
            let mut thought: i64 = 0; // reasoning tokens so far

            // The pass-loop prelude (service.py:200–213).
            let soft_stops = true; // see the module docs: the staged port assumes the engine takes `stop_soon`
            let mut closed_early = false; // the thinking was already closed once
            let mut thinking_closed = false;
            let mut reopen_closes = 0u32;
            let mut quoted = false; // the answer ended inside a quote: its marker is text
            let mut quoted_n = 0u32;
            let mut marker = String::new();
            let mut pt_settled = false; // the engine's PT line was applied to the total cap
            let mut watch = crate::service_think::ThinkWatch::new();
            let mut reply_at: Option<i64> = None;
            let mut room_exhausted = false;
            let mut pass_hit_cap = false;

            // `for ev in opening: yield "event", ev`.
            for ev in opening.drain(..) {
                if emit(ServiceItem::Event(ev)) == ServiceFlow::Stop {
                    disconnected = true;
                    break;
                }
            }

            // ── The `while True:` pass loop (service.py:214–616) ───────────────────────────────
            'passes: while !disconnected && body_err.is_none() {
                // `soft = threading.Event() if soft_stops else None`.
                let soft: Option<Arc<WakeEvent>> = if soft_stops {
                    Some(Arc::new(WakeEvent::new()))
                } else {
                    None
                };

                // The thinking-budget cap (service.py:25–34).
                let fixed = max_new > 1
                    && !matches!(self.answer_room, AnswerRoomAlias::Auto)
                    && answer_room_value(&self.answer_room).is_some_and(|r| r >= max_new - 1);
                let ids_clip_text = ids.is_text() && ids.as_text().map(|pt| pt.clip).unwrap_or(false);
                if thinking && !budget_ready && (fixed || !ids_clip_text) {
                    let sampling_for_budget = if sampling.is_null() {
                        Value::Object(Map::new())
                    } else {
                        sampling.clone()
                    };
                    match self.answer_budget(&sampling_for_budget, max_new, budget) {
                        Ok(b) => {
                            budget = b;
                            budget_ready = true;
                        }
                        Err(e) => {
                            body_err = Some(setup_failure(e));
                            break 'passes;
                        }
                    }
                }
                let mut cap: i64 = max_new - n;
                let parser_state = parser.state();
                let may_think = parser_state == "reasoning"
                    || (thinking
                        && UNOPENED.contains(&parser_state)
                        && thinking_n == 0
                        && !answered);
                let capped = budget.is_some() && may_think && budget.unwrap() - thought < cap;
                if capped {
                    cap = (budget.unwrap() - thought).max(1);
                }

                // `pass_sampling, phase_thinking = phase_sampling(sampling, thinking, may_think)`.
                let sampling_map: Option<Map<String, Value>> =
                    if sampling.is_null() { None } else { sampling.as_object().cloned() };
                let (mut pass_sampling, phase_thinking) =
                    phase_sampling(sampling_map.as_ref(), thinking, may_think);

                // The CLIP_KEY checkpoint (service.py:41–42).
                if ids.is_text() && ids_clip_text && cont_prompt.is_none() {
                    let map = pass_sampling.get_or_insert_with(Map::new);
                    map.insert(CLIP_KEY.to_string(), json!(true));
                }

                let pass_last0: Option<RunState> = engine.last();
                let n_pass0 = n;
                let mut seg: Vec<u32> = Vec::new(); // this pass's tokens

                // The per-pass mutable state the emit closure drives.
                let (rest_ids_clip, rest_prompt_n) = rest_of_ctx_inputs(&ids, cont_prompt.as_ref());
                // `cap` is read by the engine pass below while `pl` holds `&mut cap`; snapshot it.
                let cap_for_pass = cap;
                let mut pl = PassLoop {
                    n,
                    n_pass0,
                    last_print,
                    last_out: crate::engine_control::monotonic_secs(),
                    len_ids: ids.len(),
                    engine_last0_gen: engine_last0.as_ref().map(|r| r.last_gen).unwrap_or(u64::MAX),
                    pass_last0_gen: pass_last0.as_ref().map(|r| r.last_gen).unwrap_or(u64::MAX),
                    phase_stopped: false,
                    capped,
                    rest_ids_clip,
                    rest_prompt_n,
                    wrap: false,
                    looped: false,
                    loop_reason: String::new(),
                    reopened: false,
                    asked: false,
                    drained: false,
                    resumed: false,
                    ended_thinking: false,
                    opens: false,
                    over: false,
                    broke: false,
                    disconnected: false,
                    forced_answer_lead: None,
                    one_call,
                    phase_thinking,
                    may_think,
                    thinking,
                    parser: &mut parser,
                    detok: &mut detok,
                    hold: &mut hold,
                    stops: &mut stops,
                    lp_channels: &mut lp_channels,
                    watch: &mut watch,
                    tail: &mut tail,
                    raw_ids: &mut raw_ids,
                    seg: &mut seg,
                    thought: &mut thought,
                    thinking_n: &mut thinking_n,
                    max_new: &mut max_new,
                    cap: &mut cap,
                    budget: &mut budget,
                    budget_ready: &mut budget_ready,
                    force: &mut force,
                    reopen_force: &mut reopen_force,
                    left_thinking: &mut left_thinking,
                    was_thinking: &mut was_thinking,
                    thinking_closed: &mut thinking_closed,
                    reopen_closes: &mut reopen_closes,
                    quoted: &mut quoted,
                    quoted_n: &mut quoted_n,
                    marker: &mut marker,
                    answered: &mut answered,
                    pt_settled: &mut pt_settled,
                    finish: &mut finish,
                    closed_early: &mut closed_early,
                    tools: tools_ref,
                    live: live.as_ref().map(|l| &**l),
                };

                let pass_prompt: PassPrompt = match &cont_prompt {
                    Some(v) => PassPrompt::Ids(v),
                    None => match &mut ids {
                        ReqPrompt::Text(pt) => PassPrompt::Text(pt),
                        ReqPrompt::Ids(v) => PassPrompt::Ids(v),
                    },
                };
                let mut pass = EnginePass {
                    prompt: pass_prompt,
                    cap: cap_for_pass,
                    sampling: pass_sampling.as_ref(),
                    cancel: &cancel,
                    stop_soon: soft.as_ref().map(|s| s),
                    embeddings: emb_ref,
                    session: session.as_deref(),
                    stamps: Some(&mut stamps),
                    pin_session,
                };

                let soft_for_closure = soft.clone();
                let gen_result = engine.generate(&mut pass, &mut |yield_: SoloYield| -> SoloFlow {
                    match yield_ {
                        SoloYield::Heartbeat => {
                            // `yield "ping", None` + the `_progress` bookkeeping.
                            pl.last_print = self_progress(self, pl.last_print, &st);
                            if emit(ServiceItem::Ping) == ServiceFlow::Stop {
                                pl.disconnected = true;
                                return SoloFlow::Stop;
                            }
                            SoloFlow::Continue
                        }
                        SoloYield::Token(tok) => token_step(
                            self,
                            &engine,
                            &st,
                            &rate,
                            soft_for_closure.as_ref(),
                            &mut pl,
                            emit,
                            tok,
                        ),
                    }
                });

                // The pass is done with the prompt; release the borrow so the post-pass logic can
                // read `ids` (Python rebinds `prompt` here).
                drop(pass);

                // Read back the pass's counters through `pl`'s borrows, and its verdicts, before
                // releasing them.
                let pl_n = pl.n;
                let pl_last_print = pl.last_print;
                let pl_thought = *pl.thought;
                let pl_thinking_n = *pl.thinking_n;
                let pl_max_new = *pl.max_new;
                let pl_cap = *pl.cap;
                let pl_budget = *pl.budget;
                let pl_budget_ready = *pl.budget_ready;
                let (
                    wrap,
                    looped,
                    loop_reason,
                    reopened,
                    asked,
                    resumed,
                    ended_thinking,
                    opens,
                    over,
                    broke,
                    pl_disconnected,
                    forced_answer_lead,
                ) = (
                    pl.wrap,
                    pl.looped,
                    pl.loop_reason.clone(),
                    pl.reopened,
                    pl.asked,
                    pl.resumed,
                    pl.ended_thinking,
                    pl.opens,
                    pl.over,
                    pl.broke,
                    pl.disconnected,
                    pl.forced_answer_lead.clone(),
                );
                let pl_drained = pl.drained;
                // The pass's objects are released; the post-pass logic uses the originals directly.
                drop(pl);

                n = pl_n;
                last_print = pl_last_print;
                thought = pl_thought;
                thinking_n = pl_thinking_n;
                max_new = pl_max_new;
                cap = pl_cap;
                budget = pl_budget;
                budget_ready = pl_budget_ready;
                disconnected = pl_disconnected;
                let drained = pl_drained;

                // The `finally:` — `count_pass` (service.py:466–467). The engine's `gen.close()`
                // (STOP + drain) is the `generate` impl's job.
                let run_last: Option<RunState> = engine.last();
                self.count_pass(
                    &st,
                    run_last.as_ref(),
                    pass_last0.as_ref().map(|r| r.last_gen),
                    n - n_pass0,
                );

                if disconnected {
                    break 'passes;
                }

                // The engine failure family (service.py:440–465).
                if let Err(e) = gen_result {
                    finish = "error".to_string();
                    match e {
                        SoloFailure::Died(msg) => {
                            self.say_died(&ServerFailure::EngineDied(msg.clone()));
                            body_err = Some(SoloFailure::Died(msg));
                        }
                        SoloFailure::Silent(msg) => {
                            self.say_died(&ServerFailure::EngineSilent(msg.clone()));
                            body_err = Some(SoloFailure::Silent(msg));
                        }
                        SoloFailure::Request(req_err) => {
                            if let RequestError::KvRoom(_) = &req_err {
                                kv_refused = Some("admit");
                            }
                            println!("[server] error: engine reported {}", req_err.message());
                            body_err = Some(SoloFailure::Request(req_err));
                        }
                    }
                    break 'passes;
                }
                // A clean return with no break means the pass ran to the engine's DONE.
                let drained = drained || (!broke && gen_result.is_ok());

                // ── The post-pass logic (service.py:468–616) ───────────────────────────────────
                let (rest_ids_clip, rest_prompt_n) = rest_of_ctx_inputs(&ids, cont_prompt.as_ref());
                let rest_of_ctx = is_rest_of_ctx(rest_ids_clip, rest_prompt_n, &engine, max_new, n_pass0);
                let fresh_last = fresh_last_for(pass_last0.as_ref(), run_last.as_ref());
                let pp: ProgressState = engine.prompt_progress().unwrap_or_default();
                let ctx_now = (engine.max_context() as i64).max(engine.known_ctx() as i64);
                let (pass_cap, room_left, hit_cap) = pass_effective(
                    fresh_last.as_ref(),
                    &pp,
                    ctx_now,
                    cap,
                    max_new,
                    n,
                    seg.len() as i64,
                    rest_of_ctx,
                    drained,
                    live.is_some(),
                );
                if hit_cap {
                    pass_hit_cap = true;
                }

                // The engine ended the request itself (service.py:473–480).
                if let Some(rl) = run_last.as_ref() {
                    if rl.last_gen != pass_last0.as_ref().map(|r| r.last_gen).unwrap_or(u64::MAX) {
                        let fin = rl.last.finish.as_deref().unwrap_or("");
                        if fin == "error" || fin == "room" {
                            finish = "error".to_string();
                            if fin == "room" {
                                kv_refused = Some("grow");
                            }
                            let err = if fin == "room" {
                                crate::service_core::KV_GROW_ERR.to_string()
                            } else {
                                "the grammar allowed no token to continue the reply; the engine log has the state".to_string()
                            };
                            println!("[server] error: engine reported {err}");
                            body_err = Some(SoloFailure::Request(RequestError::Engine(err)));
                            break 'passes;
                        }
                    }
                }

                // The prefix reuse, once the engine reports it (service.py:481–487).
                if reused0.is_none() {
                    if let Some(rl) = run_last.as_ref() {
                        if rl.last_gen != pass_last0.as_ref().map(|r| r.last_gen).unwrap_or(u64::MAX) {
                            if let Some(reused) = rl.last.reused {
                                reused0 = Some(reused.min(ids.len()));
                                prompt_ms0 = rl.last.prompt_ms;
                                if prompt_ms0.is_some() {
                                    let ms = prompt_ms0.unwrap();
                                    st.lock().unwrap().prompt_ms = Some(ms);
                                }
                            }
                        }
                    }
                }

                // The drained/capped/soft continuations (service.py:488–79).
                let parser_state = parser.state();
                let buf_empty = parser.buf().is_empty();
                let mut wrap = wrap;
                let mut resumed = resumed;
                let mut asked = asked;
                if drained
                    && capped
                    && !wrap
                    && n - n_pass0 >= pass_cap
                    && room_left >= 1
                    && !cancel.is_set()
                {
                    if parser_state == "reasoning"
                        && budget.is_some_and(|b| thought >= b)
                        && buf_empty
                        && !detok.pending()
                    {
                        wrap = true;
                    } else {
                        resumed = true;
                    }
                }
                if drained
                    && soft.as_ref().is_some_and(|s| s.is_set())
                    && room_left >= 1
                    && !cancel.is_set()
                {
                    if parser_state == "reasoning" && buf_empty && !detok.pending() {
                        wrap = true;
                        asked = !over;
                    } else {
                        resumed = true;
                    }
                }

                // The tool-markup retry (service.py:80–125).
                if hold.armed
                    && !cancel.is_set()
                    && !(wrap || opens || ended_thinking || resumed || quoted)
                    && parser_state == "content"
                    && stops.as_ref().map(|s| s.hit().is_none()).unwrap_or(true)
                {
                    let deferred = cut_events(stops.as_mut(), &mut hold, parser.finish(false));
                    parser_done = true;
                    deferred_evs = deferred.clone();
                    let dead = if !hold.held.is_empty() && !hold.calls {
                        dead_markup_tail(&hold.text())
                    } else {
                        None
                    };
                    let mut retried = false;
                    if let Some(dead) = dead {
                        let names: Vec<String> = markup_names(&hold.text())
                            .into_iter()
                            .filter(|x| !declared.contains(x))
                            .collect();
                        let kind = if !names.is_empty() { "rejected" } else { dead.1 };
                        let note = tool_retry_note(kind, &names.iter().take(3).cloned().collect::<Vec<_>>(), &declared);
                        let extra_text = format!(
                            "{IM_END}\n<|im_start|>user\n{note}{IM_END}\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                        );
                        let extra = self.tok.encode(&extra_text, true, &[], &[]);
                        if room_left - extra.len() as i64 >= TOOL_RETRY_MIN_ROOM as i64 {
                            let mut retry_evs = deferred.clone();
                            retry_evs.extend(hold.split(dead.0));
                            let dropped = hold.drop();
                            if let Some(ch) = lp_channels.as_mut() {
                                if !retry_evs.is_empty() {
                                    ch.drop_tail(dropped.len());
                                    let items = ch.finish(&retry_evs, false);
                                    for item in items {
                                        if emit(ServiceItem::Logprobs(item.0, item.1, item.2))
                                            == ServiceFlow::Stop
                                        {
                                            disconnected = true;
                                            break;
                                        }
                                    }
                                }
                                ch.clear_pending();
                                ch.clear_frame();
                            }
                            for ev in retry_evs {
                                if emit(ServiceItem::Event(ev)) == ServiceFlow::Stop {
                                    disconnected = true;
                                    break;
                                }
                            }
                            deferred_evs = Vec::new();
                            hold.armed = false; // one retry
                            markup_retried = Some(json!({
                                "reason": kind,
                                "chars": dropped.len(),
                                "names": names.iter().take(3).cloned().collect::<Vec<_>>(),
                            }));
                            println!(
                                "[server] the reply ended in tool-call markup that is no call ({kind}{}; {} characters held back): writing the reply's end again once",
                                if names.is_empty() { String::new() } else { format!(": {}", names.iter().take(3).cloned().collect::<Vec<_>>().join(", ")) },
                                dropped.len()
                            );
                            let eos_dropped = ((n - n_pass0) - seg.len() as i64).max(0);
                            max_new -= extra.len() as i64
                                - if rest_of_ctx { eos_dropped } else { 0 };
                            // `prompt = prompt + seg + extra`.
                            let base_ids = current_prompt_ids(&mut ids, cont_prompt.as_ref());
                            let base_len_retry = base_ids.len();
                            let mut new_ids = base_ids;
                            new_ids.extend_from_slice(&seg);
                            new_ids.extend_from_slice(&extra);
                            cont_prompt = Some(new_ids);
                            reply_at = Some(base_len_retry as i64);
                            parser = self.dialect.parser(false, tools_ref, stream_tools);
                            // A `?` here would skip the `finally` below (`settle_request`) and leave the
                            // slot busy; end the passes through `body_err` instead, as the budget does.
                            let marks = match self.marks() {
                                Ok(marks) => marks,
                                Err(e) => {
                                    body_err = Some(setup_failure(e));
                                    break 'passes;
                                }
                            };
                            detok = Detokenizer::new(self.tok.clone(), marks);
                            tail = String::new();
                            closed_early = true;
                            force = None;
                            budget = None;
                            parser_done = false;
                            finish = "length".to_string();
                            retried = true;
                        }
                    }
                    if disconnected {
                        break 'passes;
                    }
                    if retried {
                        continue 'passes;
                    }
                    // No retry room: fall through to the normal end (the `break` at service.py:125).
                }

                if !(wrap || opens || ended_thinking || resumed || quoted) || cancel.is_set() {
                    break 'passes;
                }

                // The continuation (service.py:128–192): close the thinking and extend the prompt.
                let forced_here = force_set(&force) && (ended_thinking || wrap);
                if ended_thinking {
                    closed_early = true;
                    thinking_closed = true;
                } else if wrap {
                    budget = None;
                    thinking_closed = true;
                }
                // Python 556: `lead = forced_answer_lead if forced_answer_lead is not None
                // else answer_lead_for(tools)`.
                let lead = forced_answer_lead.unwrap_or_else(|| self.dialect.answer_lead_for(tools_ref));
                let cont = self.continuation(ContinuationArgs {
                    ended_thinking,
                    wrap,
                    resumed,
                    quoted,
                    force: force.clone(),
                    room_left,
                    parser: parser.as_ref(),
                    tail: &tail,
                    n,
                    thought,
                    thinking_n,
                    looped,
                    asked,
                    reopened,
                    loop_reason: if loop_reason.is_empty() {
                        None
                    } else {
                        Some(loop_reason)
                    },
                    run_n: watch.run_n() as i64,
                    marker: &marker,
                    answer_lead: Some(lead.as_str()),
                });
                if cont.stop.as_deref() == Some("stop") {
                    finish = "stop".to_string();
                    break 'passes;
                }
                if cont.stop.as_deref() == Some("room") {
                    room_exhausted = true;
                    break 'passes;
                }
                if wrap && !(ended_thinking || asked || reopened) {
                    let why = if looped { "loop" } else { "budget" };
                    wrap_up = Some(why.to_string());
                }
                let extra = cont.extra.clone();
                let close_n = cont.close_n;
                force = cont.force.clone();
                // Feed the continuation's tokens through the parser + emit.
                for t in &extra {
                    n += 1;
                    raw_ids.push(*t);
                    if parser.state() == "reasoning" {
                        thinking_n += 1;
                    }
                    let state0 = parser.state();
                    let piece = detok.push(*t);
                    let evs = cut_events(stops.as_mut(), &mut hold, parser.feed(&piece));
                    if !answered
                        && evs.iter().any(|ev| {
                            matches!(ev.kind, EventKind::Content | EventKind::ToolStart | EventKind::ToolCall)
                        })
                    {
                        answered = true;
                    }
                    if let Some(ch) = lp_channels.as_mut() {
                        let items = ch.token(None, state0, parser.state(), &evs, hold.text().chars().count());
                        for item in items {
                            if emit(ServiceItem::Logprobs(item.0, item.1, item.2)) == ServiceFlow::Stop {
                                disconnected = true;
                                break;
                            }
                        }
                    }
                    self.note(n, &evs, Some(&st), Some(&rate));
                    for ev in evs {
                        if emit(ServiceItem::Event(ev)) == ServiceFlow::Stop {
                            disconnected = true;
                            break;
                        }
                    }
                    if disconnected {
                        break;
                    }
                }
                if ended_thinking || wrap {
                    if let Some(banned) = self.ban_reasoning(
                        if sampling.is_null() { None } else { sampling.as_object() },
                    ) {
                        sampling = Value::Object(banned);
                    }
                }
                if let Some(l) = &live {
                    let state = if parser.state() == "reasoning"
                        || (thinking && UNOPENED.contains(&parser.state()) && !answered)
                    {
                        LiveState::Thinking
                    } else {
                        LiveState::Answering
                    };
                    l.set_state(state);
                }
                if stops.as_ref().map(|s| s.hit().is_some()).unwrap_or(false) {
                    finish = "stop".to_string();
                    break 'passes;
                }

                // `prompt = prompt + seg + extra` + the grammar/reply checkpoints.
                let base_ids = current_prompt_ids(&mut ids, cont_prompt.as_ref());
                let base_len = base_ids.len() as i64;
                let mut new_ids = base_ids;
                new_ids.extend_from_slice(&seg);
                new_ids.extend_from_slice(&extra);
                let new_len = new_ids.len() as i64;
                cont_prompt = Some(new_ids);
                reply_at = Some(if reply_at.is_none() { base_len } else { reply_at.unwrap() });
                {
                    let mut map = sampling.as_object().cloned().unwrap_or_default();
                    map.insert(REPLY_KEY.to_string(), json!(reply_at.unwrap()));
                    sampling = Value::Object(map);
                }
                if has_grammar {
                    if resumed || quoted {
                        if gprompt0.is_none() {
                            gprompt0 = Some(base_len);
                        }
                    } else if opens || forced_here {
                        gprompt0 = Some(base_len + seg.len() as i64 + close_n as i64);
                        if self.dialect.closes_message_for_call()
                            && sampling.get(GRAMMAR_KEY).is_some_and(Value::is_object)
                        {
                            let mut grammar = sampling.get(GRAMMAR_KEY).cloned().unwrap_or_default();
                            if let Value::Object(ref mut g) = grammar {
                                g.insert("think".to_string(), json!(false));
                            }
                            let mut map = sampling.as_object().cloned().unwrap_or_default();
                            map.insert(GRAMMAR_KEY.to_string(), grammar);
                            sampling = Value::Object(map);
                        }
                    } else {
                        gprompt0 = None;
                    }
                    if let Some(g) = gprompt0 {
                        if g > 0 && (g as i64) < new_len {
                            let mut map = sampling.as_object().cloned().unwrap_or_default();
                            map.insert(GPROMPT_KEY.to_string(), json!(g));
                            sampling = Value::Object(map);
                        } else if let Some(map) = sampling.as_object() {
                            if map.contains_key(GPROMPT_KEY) {
                                let mut new_map = map.clone();
                                new_map.remove(GPROMPT_KEY);
                                sampling = Value::Object(new_map);
                            }
                        }
                    }
                }
                quoted = false; // one continuation per marker, not one per pass

            }

            // The post-loop cancel/stopping check (service.py:612–616): the engine's QUIT ended the
            // reply short of its cap while the server is stopping. Python runs this *after* the pass
            // loop, so a `room`/`stop` break's `room_exhausted` / `pass_hit_cap` is honored here
            // rather than tripping the check on the pass that set it.
            if cancel.is_set() {
                finish = "cancel".to_string();
            } else if finish == "length"
                && !(pass_hit_cap || room_exhausted)
                && self.stopping.load(std::sync::atomic::Ordering::Relaxed)
            {
                finish = "error".to_string();
                body_err = Some(SoloFailure::Died("the server is stopping".to_string()));
            }

            // ── The `finally:` (service.py:620–628): `live.state = "finished"` + settle. ───────
            if let Some(l) = &live {
                l.set_state(LiveState::Finished);
            }
            let ids_for_settle: Vec<u32> = current_prompt_ids(&mut ids, cont_prompt.as_ref());
            timings = self.settle_request(
                &st,
                par,
                path_ref,
                &ids_for_settle,
                n,
                &finish,
                cancel.is_set(),
                before.map(|b| b.last_gen),
                reused0,
                prompt_ms0,
                arrived,
                stamps.get("admitted").copied(),
                kv_refused,
                finish == "length" && parser.state() == "reasoning",
                if crate::service_core::DEBUG.load(std::sync::atomic::Ordering::Relaxed) {
                    Some(raw_ids.as_slice())
                } else {
                    None
                },
            );
        }

        // ── The outer `finally:` (service.py:629–631): unlink the embeddings file. ─────────────
        if let Some(emb_path) = &emb {
            let _ = std::fs::remove_file(emb_path);
        }
        self.waiting.remove(&wait_key.id());
        drop(turn);

        // The consumer left: wind down without emitting Done (service.py:617–619).
        if disconnected {
            return Ok(());
        }
        if let Some(e) = body_err {
            return Err(e);
        }

        // ── The tail (service.py:213–247) ──────────────────────────────────────────────────────
        let in_call = !parser_done && parser.state() == "call";
        let mut last_evs: Vec<Event> = if parser_done {
            std::mem::take(&mut deferred_evs)
        } else if finish == "length" && (parser_is_output(&*parser) || self.dialect.capped_finish())
        {
            // A call the cap cut is dropped, not sent as text.
            cut_events(stops.as_mut(), &mut hold, parser.finish(true))
        } else {
            cut_events(stops.as_mut(), &mut hold, parser.finish(false))
        };
        // `last_evs = last_evs + hold.release()` (service.py:639): the held markup goes out as it is,
        // and its text joins the reply the done line reports on. Unconditional — including the
        // deferred path, where the retry block held the markup before its room check failed.
        last_evs.extend(hold.release());

        if stops.as_ref().map(|s| s.hit().is_some()).unwrap_or(false) && finish == "length" {
            finish = "stop".to_string();
        }
        if let Some(ch) = lp_channels.as_mut() {
            if stops.as_ref().map(|s| s.hit().is_some()).unwrap_or(false) {
                ch.clear_pending(); // the stop string's tokens: not in the answer
            }
            let items = ch.finish(&last_evs, in_call);
            for item in items {
                if emit(ServiceItem::Logprobs(item.0, item.1, item.2)) == ServiceFlow::Stop {
                    return Ok(());
                }
            }
        }
        for ev in last_evs {
            if emit(ServiceItem::Event(ev)) == ServiceFlow::Stop {
                return Ok(());
            }
        }
        if let Some(s) = stops.as_ref() {
            if s.hit().is_none() && !s.held().is_empty() {
                // The held tail was not a stop string.
                let flushed = {
                    let s = stops.as_mut().unwrap();
                    s.flush()
                };
                if emit(ServiceItem::Event(Event::content(flushed))) == ServiceFlow::Stop {
                    return Ok(());
                }
            }
        }

        // prompt_tokens: the engine's count, now known; a text prompt's length before the engine
        // reads it is an estimate.
        let prompt_tokens = ids.len() as u64;
        let reused = timings.as_ref().map(|t| t.cache_n).unwrap_or(0) as u64;
        let mut done = DoneFacts {
            finish: finish.clone(),
            completion_tokens: n as u64,
            reasoning_tokens: thinking_n as u64,
            reused: Some(reused),
            prompt_tokens,
            timings: timings.as_ref().map(timings_value),
            stop_sequence: stops.as_ref().and_then(|s| s.hit()).map(str::to_string),
            reasoning_wrap_up: wrap_up.clone().map(Value::String),
            tool_markup_retry: markup_retried.clone(),
            unread_tool_markup: None,
        };
        if hold.armed && !declared.is_empty() {
            // The reply the client got ends in markup that is no call.
            let reply_text = hold.reply_text();
            if let Some(tail_markup) = dead_markup_tail(&reply_text) {
                let names: Vec<String> = markup_names(&reply_text[tail_markup.0..])
                    .into_iter()
                    .take(3)
                    .collect();
                done.unread_tool_markup = Some(json!({
                    "reason": tail_markup.1,
                    "chars": reply_text.chars().count() - tail_markup.0,
                    "names": names,
                }));
            }
        }

        if emit(ServiceItem::Done(done)) == ServiceFlow::Stop {
            return Ok(());
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// The --debug request line
// ---------------------------------------------------------------------------

/// `--debug`: one compact line per request. Mirrors `_debug_req` in `serve/service.py`. The DEBUG gate
/// is `crate::service_core::DEBUG`; the line itself is [`debug_req_line`], pure so its format is
/// testable while the gate is off. `max_new` and `prompt_tokens` stand in for Python's ints (the
/// callers cast their counts).
#[allow(dead_code)] // staged: the chat handlers' orchestration (p4-handler) calls it, as handler_chat.py does.
pub(crate) fn debug_req(
    api: &str,
    req: &Value,
    messages: &[Value],
    tools: Option<&[Value]>,
    max_new: i64,
    thinking: bool,
    prompt_tokens: i64,
) {
    if !crate::service_core::DEBUG.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    println!(
        "{}",
        debug_req_line(api, req, messages, tools, max_new, thinking, prompt_tokens)
    );
}

/// The one compact line, as `_debug_req` prints it: the request's shape, its raw token caps, and a
/// preview of the last message's content. Deviations from Python, both on paths the handlers do not
/// reach today: a non-string `content` reads as its JSON form where `str(body)` would render Python's
/// own spelling (a bool body would read `true`, not `True`), and a part's non-string `text` reads as
/// its JSON form where Python's `" ".join` would raise.
fn debug_req_line(
    api: &str,
    req: &Value,
    messages: &[Value],
    tools: Option<&[Value]>,
    max_new: i64,
    thinking: bool,
    prompt_tokens: i64,
) -> String {
    // `last = messages[-1] if messages else {}`; a null stands in for the empty dict, whose `.get`
    // reads None exactly as `{}`'s does.
    let last = messages.last().unwrap_or(&Value::Null);
    let body_text = match last.get("content") {
        // `" ".join(p.get("text", "") for p in body if isinstance(p, dict))`
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|part| match part {
                Value::Object(_) => Some(match part.get("text") {
                    Some(Value::String(text)) => text.clone(),
                    Some(other) => other.to_string(),
                    None => String::new(),
                }),
                _ => None,
            })
            .collect::<Vec<String>>()
            .join(" "),
        // `str(body or "")`: an empty string, an empty list and None all preview as nothing.
        Some(Value::String(text)) if !text.is_empty() => text.clone(),
        Some(other) if !other.is_null() => other.to_string(),
        _ => String::new(),
    };
    // `preview = (str(body or "")[:80]).replace("\n", " ")` — the slice is by characters, as Python's is.
    let preview: String = body_text
        .chars()
        .take(DEBUG_PREVIEW_CHARS)
        .collect::<String>()
        .replace('\n', " ");

    let field = |key: &str| py_repr(req.get(key).unwrap_or(&Value::Null));
    let py_bool = |value: bool| if value { "True" } else { "False" };
    format!(
        "[server] req {api}: msgs={} tools={} max_tokens_raw={}/{} max_new={max_new} \
         thinking={} stream={} prompt_tokens={prompt_tokens} last={}:{}",
        messages.len(),
        tools.map_or(0, <[Value]>::len),
        field("max_tokens"),
        field("max_completion_tokens"),
        py_bool(thinking),
        py_bool(py_truthy(req.get("stream").unwrap_or(&Value::Null))),
        py_repr(last.get("role").unwrap_or(&Value::Null)),
        py_repr(&Value::String(preview)),
    )
}

/// How many characters of the last message's content the debug line previews, matching `[:80]` in
/// `_debug_req`.
const DEBUG_PREVIEW_CHARS: usize = 80;

#[cfg(test)]
mod debug_req_tests {
    use super::*;

    #[test]
    fn the_debug_line_names_the_request_and_the_last_message() {
        let req = json!({"max_tokens": 100, "stream": true});
        let messages = vec![json!({"role": "user", "content": "hello\nworld"})];
        let line = debug_req_line("openai", &req, &messages, Some(&[]), 50, true, 7);
        assert_eq!(
            line,
            "[server] req openai: msgs=1 tools=0 max_tokens_raw=100/None max_new=50 \
             thinking=True stream=True prompt_tokens=7 last='user':'hello world'"
        );
    }

    #[test]
    fn the_debug_line_survives_an_empty_message_list() {
        let req = json!({"max_completion_tokens": 5, "stream": false});
        let line = debug_req_line("openai", &req, &[], None, 1, true, 2);
        assert_eq!(
            line,
            "[server] req openai: msgs=0 tools=0 max_tokens_raw=None/5 max_new=1 \
             thinking=True stream=False prompt_tokens=2 last=None:''"
        );
    }

    #[test]
    fn the_debug_line_previews_multimodal_content_and_truncates() {
        // A list content joins the parts' text; parts that are not dicts are skipped and a part
        // without text reads as nothing, as the generator's `p.get("text", "")` does.
        let messages = vec![json!({"role": "user", "content": [
            {"type": "text", "text": "aa"},
            {"type": "image_url"},
            "not-a-dict",
            {"type": "text"},
            {"type": "text", "text": "bb"},
        ]})];
        let req = json!({});
        let line = debug_req_line("responses", &req, &messages, None, 0, false, 0);
        assert!(line.contains("msgs=1 tools=0"), "{line}");
        // The empty texts of the two text-less parts still take their join separators, as
        // `" ".join` gives them: "aa", "", "", "bb" join to "aa   bb".
        assert!(line.contains("last='user':'aa   bb'"), "{line}");

        // The preview is cut at 80 characters, as `[:80]` does.
        let long = "x".repeat(200);
        let messages = vec![json!({"role": "user", "content": long})];
        let line = debug_req_line("anthropic", &req, &messages, None, 0, false, 0);
        assert!(line.contains(&format!(":'{}'", "x".repeat(80))), "{line}");
        assert!(!line.contains(&"x".repeat(81)), "{line}");
    }

    #[test]
    fn the_debug_line_quotes_the_raw_caps_python_style() {
        // The raw caps print as Python reprs: an absent key reads None, a string keeps its quotes.
        // A null content previews as the empty string — `str(body or "")` — not as None.
        let req = json!({"max_tokens": "many", "max_completion_tokens": 7, "stream": "yes"});
        let messages = vec![json!({"role": "assistant", "content": null})];
        let line = debug_req_line("openai", &req, &messages, Some(&[json!({}), json!({})]), 3, false, 4);
        // Python renders the empty preview as `''` — `str(body or "")` is the empty string.
        let want = "[server] req openai: msgs=1 tools=2 max_tokens_raw='many'/7 max_new=3 \
                    thinking=False stream=True prompt_tokens=4 last='assistant':''";
        assert_eq!(line, want);
    }
}

// ---------------------------------------------------------------------------
// Tests — a mirror of serve/tests/test_tool_markup_retry.py's `Retry` class.
//
// These drive `ServiceCore::run` end to end (no other test does): a scripted
// `ReplayEngine` — mirroring serve/engine/mock.py's `MockEngine` — replays the
// scripted replies through the `EngineFacts::generate` seam, and the tool-markup
// retry in `run` holds back markup the parser read as no call, reports it, and
// writes the reply's end once more.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod retry_tests {
    use super::*;
    use crate::qwen::Qwen;
    use crate::text::ByteTokenizer;

    /// Python's `TOOLS`: the one declared tool (bash).
    fn default_tools() -> Vec<Value> {
        vec![json!({"name": "bash", "parameters": {"properties": {"command": {"type": "string"}}}})]
    }

    /// Python's `CALL`: a complete, well-formed tool call.
    const CALL: &str = "<tool_call>\n<function=bash>\n<parameter=command>\ncd /tmp && ls -la\n</parameter>\n</function>\n</tool_call>";

    /// Python's `STRAY`: prose, a code fence left open, a dead `<tool_call>...`, then a real call.
    /// Four fence marks (an even count), so its tail is "unreadable", not "fence".
    const STRAY: &str = "the reply text is:\n```\n```python\ncode\n```\n<tool_call>...\n```\nso the call is read.\n\n<tool_call>\n<function=bash>\n<parameter=command>\ncd /tmp && ls -la\n</parameter>\n</function>\n</tool_call>";

    /// A scripted engine mirroring serve/engine/mock.py's `MockEngine`: it replays each script
    /// (the tokenised reply plus `IM_END`) as the token stream and records every prompt it is
    /// handed. A list of scripts gives one per pass, the last repeating (Python's turn counter).
    struct ReplayEngine {
        max_context: u64,
        scripts: Vec<Vec<u32>>,
        turns: Mutex<usize>,
        prompts: Mutex<Vec<Vec<u32>>>,
    }

    impl ReplayEngine {
        fn new(tok: &ByteTokenizer, scripts: &[&str], max_context: u64) -> Arc<Self> {
            let end = tok.encode_simple(IM_END, true);
            let encoded: Vec<Vec<u32>> = scripts
                .iter()
                .map(|s| {
                    let mut v = tok.encode_simple(s, true);
                    v.extend_from_slice(&end);
                    v
                })
                .collect();
            Arc::new(Self {
                max_context,
                scripts: encoded,
                turns: Mutex::new(0),
                prompts: Mutex::new(Vec::new()),
            })
        }

        fn prompts(&self) -> Vec<Vec<u32>> {
            self.prompts.lock().unwrap().clone()
        }
    }

    impl EngineFacts for ReplayEngine {
        fn max_context(&self) -> u64 {
            self.max_context
        }

        fn generate(
            &self,
            pass: &mut EnginePass<'_>,
            emit: &mut dyn FnMut(SoloYield) -> SoloFlow,
        ) -> Result<(), SoloFailure> {
            // Record the prompt (Python's `Rec.generate` appends `list(ids)`).
            let ids: Vec<u32> = match &mut pass.prompt {
                PassPrompt::Ids(v) => v.to_vec(),
                PassPrompt::Text(pt) => pt.ids(),
            };
            self.prompts.lock().unwrap().push(ids);
            let cap = pass.cap.max(0) as usize;
            let cancel = pass.cancel;
            // Python's turn counter: `scripts[min(turns, len - 1)]`, the last repeating.
            let script: Vec<u32> = {
                let mut turns = self.turns.lock().unwrap();
                let idx = (*turns).min(self.scripts.len().saturating_sub(1));
                *turns += 1;
                self.scripts[idx].clone()
            };
            for &tok in script.iter().take(cap) {
                if cancel.is_set() {
                    return Ok(());
                }
                if emit(SoloYield::Token(PickToken { id: tok as i64, lp: None })) == SoloFlow::Stop {
                    return Ok(());
                }
            }
            Ok(())
        }
    }

    /// Python's `Retry.run_reply`: run one request against a scripted engine and collect its
    /// events, tool calls and done line. Returns the engine's prompts, the answer text, the
    /// tool-call names and the done facts.
    fn run_reply(
        scripts: &[&str],
        max_tokens: i64,
        tools: Option<&[Value]>,
        stream_tools: bool,
    ) -> (Vec<Vec<u32>>, String, Vec<String>, DoneFacts) {
        let tok = ByteTokenizer;
        let prompt_ids = tok.encode_simple("hi", false);
        let engine = ReplayEngine::new(&tok, scripts, 200000);
        let facts: Arc<dyn EngineFacts> = engine.clone();
        let mut svc = ServiceCore::new(facts, tok, Box::new(Qwen::new()), "basalt", None);
        let cancel = Arc::new(WakeEvent::new());
        let tool_list: Vec<Value> = match tools {
            Some(t) => t.to_vec(),
            None => default_tools(),
        };
        let sampling = Map::new();
        let req = RunRequest {
            ids: PassPrompt::Ids(&prompt_ids),
            thinking: false,
            tools: Some(&tool_list),
            max_new: max_tokens,
            sampling: Some(&sampling),
            cancel: &cancel,
            force: None,
            session: None,
            live: None,
            stream_tools,
            pin_session: false,
        };
        let mut evs: Vec<Event> = Vec::new();
        let mut done: Option<DoneFacts> = None;
        let _ = svc.run(req, &mut |item| match item {
            ServiceItem::Event(ev) => {
                evs.push(ev);
                ServiceFlow::Continue
            }
            ServiceItem::Done(d) => {
                done = Some(d);
                ServiceFlow::Continue
            }
            ServiceItem::Ping => ServiceFlow::Continue,
            ServiceItem::Logprobs(..) => ServiceFlow::Continue,
        });
        let text: String = evs
            .iter()
            .filter(|e| e.kind == EventKind::Content)
            .map(|e| e.text.clone())
            .collect();
        let calls: Vec<String> = evs
            .iter()
            .filter(|e| e.kind == EventKind::ToolCall)
            .filter_map(|e| e.call.as_ref().map(|c| c.name.clone()))
            .collect();
        (engine.prompts(), text, calls, done.expect("the run emits a done line"))
    }

    #[test]
    fn a_reply_that_ends_in_stray_markup_is_written_again_once() {
        let (prompts, text, calls, done) = run_reply(&[STRAY, CALL], 2000, None, true);
        assert_eq!(prompts.len(), 2, "one retry, no more");
        assert_eq!(calls, vec!["bash".to_string()], "the rewritten call came through");
        assert!(!text.contains("<function="), "the dead markup was held back");
        let reason = done
            .tool_markup_retry
            .as_ref()
            .expect("tool_markup_retry is reported")
            .get("reason")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        assert!(reason == "fence" || reason == "unreadable", "reason={reason}");
        let tok = ByteTokenizer;
        let second = tok.decode(&prompts[1]);
        assert!(
            second.contains("Your last reply ended with a tool call that was not run"),
            "the retry read the note: {second}"
        );
    }

    #[test]
    fn the_prose_before_the_dead_markup_goes_out() {
        // The hold keeps everything from the first opener, so the retry gives back the answer's
        // own prose and drops only the block that is no call.
        let reply = format!(
            "first part of the answer.\nthe reply text is:\n```\n```python\ncode\n```\n<tool_call>...\n```\nsecond part of the answer.\n\n{CALL}"
        );
        let (_prompts, text, calls, done) = run_reply(&[&reply, CALL], 2000, None, true);
        assert_eq!(calls, vec!["bash".to_string()], "calls={calls:?}");
        assert!(text.contains("first part of the answer."), "text={text}");
        assert!(text.contains("second part of the answer."), "text={text}");
        let report = done.tool_markup_retry.expect("tool_markup_retry is reported");
        let reason = report.get("reason").and_then(Value::as_str).unwrap_or("");
        assert!(reason == "fence" || reason == "unreadable", "reason={reason}");
        let chars = report.get("chars").and_then(Value::as_u64).unwrap_or(u64::MAX);
        assert!(chars < (CALL.chars().count() + 40) as u64, "chars={chars}");
        assert!(
            text.trim_end().ends_with("second part of the answer."),
            "the dead block is gone: text={text}"
        );
    }

    #[test]
    fn an_ordinary_call_is_untouched() {
        let (prompts, _text, calls, done) = run_reply(&[CALL], 2000, None, true);
        assert_eq!(prompts.len(), 1);
        assert_eq!(calls, vec!["bash".to_string()], "calls={calls:?}");
        assert!(done.tool_markup_retry.is_none(), "no retry was forced");
        assert!(done.unread_tool_markup.is_none(), "nothing ends in dead markup");
    }

    #[test]
    fn a_fenced_example_is_not_retried() {
        let example = format!("the format is:\n```xml\n{CALL}\n```\nDone.");
        let (prompts, text, calls, done) = run_reply(&[&example], 2000, None, true);
        assert_eq!(prompts.len(), 1);
        assert!(calls.is_empty(), "the fenced example is text, not a call: {calls:?}");
        assert!(text.contains("<tool_call>"), "text={text}");
        assert!(done.tool_markup_retry.is_none(), "no retry");
    }

    #[test]
    fn a_call_cut_at_max_tokens_is_no_answer_text() {
        // The token cap ends the reply inside a call: no room to write it again, and its markup
        // is no answer. Mirrors the Python `itertools.product` over (earlier call, streaming).
        let head = "answer text.\n\n";
        let earlier = format!("second call:\n{CALL}\n");
        for earlier_call in [false, true] {
            for stream in [false, true] {
                let reply = if earlier_call {
                    format!("{CALL}\n{earlier}{CALL}")
                } else {
                    format!("{head}{CALL}")
                };
                let (prompts, text, calls, done) =
                    run_reply(&[&reply], reply.chars().count() as i64 - 40, None, stream);
                assert_eq!(done.finish, "length", "earlier_call={earlier_call} stream={stream}");
                assert_eq!(prompts.len(), 1, "no retry: no room");
                assert!(!text.contains("<function="), "text={text}");
                if earlier_call {
                    assert_eq!(
                        calls,
                        vec!["bash".to_string(), "bash".to_string()],
                        "calls={calls:?}"
                    );
                } else {
                    assert!(calls.is_empty(), "calls={calls:?}");
                    assert_eq!(text.trim(), "answer text.", "text={text}");
                }
            }
        }
    }

    #[test]
    fn the_report_names_what_the_retry_could_not_fix() {
        // No room for the note: the reply goes out as it is, and the done line says what it ends in.
        let (prompts, _text, _calls, done) = run_reply(&[STRAY], 300, None, true);
        assert_eq!(prompts.len(), 1);
        let report = done.unread_tool_markup.expect("unread_tool_markup is reported");
        let reason = report.get("reason").and_then(Value::as_str).unwrap_or("");
        assert!(reason == "fence" || reason == "unreadable", "reason={reason}");
    }
}