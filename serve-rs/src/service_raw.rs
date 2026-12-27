//! The raw-completion path: a prompt run as given, without the chat template or the output parser.
//!
//! Port of `serve/service_raw.py`'s `ServiceRaw` mixin — `run_raw` plus its `_note_text`. `run_raw`
//! is the single-pass sibling of [`crate::service_run`]'s `run`: no template, no thinking, no tools,
//! no parser. What the model writes is what the client gets, as `("piece", str)` / `("ping", None)`
//! / `("done", {...})`. The `while True` of the Python breaks unconditionally after one pass, so
//! there is no pass loop here.
//!
//! Deviations from the Python, all mirroring what `run`'s staged port already documents:
//! - **In-loop `PromptText` reads.** The heartbeat's `st.update(prompt_tokens=ids.n, ...)` and the
//!   per-token `max_new` re-sync read the `PromptText`, but the in-flight [`EnginePass`] holds it by
//!   mutable reference (the engine settles `n` through that borrow), so the emit closure cannot read
//!   it. `max_new` is synced once before the pass; the `st` settle is deferred to after the pass.
//! - **`len(ids)`** is captured once before the pass as `len_ids` (for the reused clamp inside the
//!   loop); the settled `ids.len()` is used afterwards for the done line and the settle. For a text
//!   prompt the estimate equals the settled count (both are the encoding's length).
//! - **`takes_stamps`** is not probed: the port always hands `stamps` to the pass and self-heals
//!   `admitted` when the engine leaves it empty, exactly as `run` does.
//! - **The queue-wait keep-alive** is a `|| true` closure (no ping is emitted while queue-waiting);
//!   the turn wait's `cancel` covers cancellation.
//! - **The raw `Detokenizer` carries no marks** (Python's `Detokenizer(self.tok)`): there is no
//!   parser to tell a control token from ordinary text that spells it.

#![allow(dead_code)]

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex};

use serde_json::Value;

use crate::engine_control::WakeEvent;
use crate::engine_solo::{SoloFailure, SoloFlow, SoloYield};
use crate::engine_stats::ProgressState;
use crate::errors::{RequestError, ServerFailure};
use crate::live::{LiveRequest, LiveState};
use crate::logprobs::PickToken;
use crate::service_core::{
    pass_effective, CoreTokenizer, EngineFacts, EnginePass, PassPrompt, ServiceCore, Timings,
    KEEPALIVE_S, RATE_SAMPLES,
};
use crate::service_finish::{LiveEntry, RequestStatus, WaitingRow};
use crate::service_run::{current_prompt_ids, fresh_last_for, timings_value, ReqPrompt, ServiceFlow, WaitKey};
use crate::service_turn::TurnWait;
use crate::text::{stop_strings, ControlSource, Detokenizer, DetokSource, StopMatcher};

// ---------------------------------------------------------------------------
// The raw path's stream items (Python's `("piece", str)` / `("ping", None)` / `("done", {...})`).
// ---------------------------------------------------------------------------

/// One item the raw path yields — Python's `("piece", str)` / `("ping", None)` / `("done", {...})`.
#[derive(Debug, Clone)]
pub enum RawItem {
    /// A decoded piece of the reply (Python's `("piece", str)`).
    Piece(String),
    /// A keep-alive (Python's `("ping", None)`).
    Ping,
    /// The final report (Python's `("done", {...})`).
    Done(RawDone),
}

/// The raw path's done line — Python's `done` dict.
#[derive(Debug, Clone)]
pub struct RawDone {
    /// How the reply ended: `"length"`, `"stop"`, `"cancel"`, `"error"`, or `"disconnect"`.
    pub finish: String,
    /// The tokens generated.
    pub completion_tokens: i64,
    /// The cached prefix of the prompt the engine reused (Python's `(timings or {}).get("cache_n", 0)`).
    pub reused: i64,
    /// The request's timings as JSON, once the engine reported them.
    pub timings: Option<Value>,
    /// The prompt's token count.
    pub prompt_tokens: i64,
    /// The stop string that ended the reply, when one did.
    pub stop_sequence: Option<String>,
}

/// `run_raw`'s request bundle — Python's `run_raw` signature arguments.
pub struct RawRequest<'a> {
    /// The prompt: token ids or text (Python's `text` / `ids`).
    pub ids: ReqPrompt<'a>,
    /// The answer cap (Python's `max_new`).
    pub max_new: i64,
    /// The sampling overrides (Python's `sampling`); `None` sends none.
    pub sampling: Option<&'a Value>,
    /// The request's cancel event (Python's `cancel`).
    pub cancel: &'a Arc<WakeEvent>,
    /// The session key (Python's `session`).
    pub session: Option<&'a str>,
    /// The live-request handle the run updates (Python's `live`).
    pub live: Option<Arc<LiveRequest>>,
    /// Pin the request to its session's slot (Python's `pin_session`).
    pub pin_session: bool,
}

/// The raw generate routes' request bundle — what the HTTP handler hands the model's service to run a
/// raw completion. Python's `RawRoutes._completions` / `_kobold_generate` build their `PromptText`,
/// answer cap, `sampling`, `cancel`, `session` and `pin_session`, then call `Service.run_raw`. Here the
/// service computes the answer cap and the clip flag from its own context facts — the Python handler
/// reads the same facts off `svc.engine.max_context` / `svc.fit_max_tokens` — and builds the raw
/// prompt's `PromptText`, so the handler never touches a tokenizer.
pub struct RawRunArgs {
    /// The raw prompt the model continues (Python's `prompt`).
    pub prompt: String,
    /// The text that follows the completion (Python's `suffix`): the model reads it after the prompt,
    /// and the reply holds the completion alone. (`echo` — whether the reply also carries the prompt —
    /// is the handler's response business, not the run's.)
    pub suffix: String,
    /// The request's answer cap as asked (Python's `_checked_max_tokens` result); `<= 0` is unset and
    /// the service fills the rest of the context.
    pub max_tokens: i64,
    /// The sampling overrides the handler built, grammar and logit bias included (Python's
    /// `sampling`). The run sends none when it is null, so the handler supplies the map it built.
    pub sampling: Value,
    /// The session key (Python's `session`).
    pub session: Option<String>,
    /// Pin the request to its session's slot (Python's `pin_session`).
    pub pin_session: bool,
    /// The request's cancel event (Python's `cancel`).
    pub cancel: Arc<WakeEvent>,
    /// The live-request handle the handler registered (Python's `live=self.live`): the run updates
    /// its state and answer-now signal through it. A run without one still runs; it updates no live
    /// entry.
    pub live: Option<Arc<LiveRequest>>,
}

// ---------------------------------------------------------------------------
// The per-piece status note (Python's `_note_text`).
// ---------------------------------------------------------------------------

/// The raw path's per-piece status note — Python's `_note_text`: `run()` notes parsed events, there
/// are none here, so the note is the raw status bookkeeping. `rate` is the token-rate window; it
/// evicts the oldest sample where Python's `deque(maxlen=RATE_SAMPLES)` would.
fn note_text(
    n: i64,
    piece: &str,
    st: &Arc<Mutex<RequestStatus>>,
    rate: &Arc<Mutex<VecDeque<(f64, i64)>>>,
    par: bool,
) {
    let now = crate::service_core::now();
    {
        let mut s = st.lock().unwrap();
        s.generated = n;
        s.phase = "answering".to_string();
        // `tail = (tail + piece)[-40:]` — the last forty characters written.
        let mut combined = std::mem::take(&mut s.tail);
        combined.push_str(piece);
        let take: String = combined.chars().rev().take(40).collect();
        s.tail = take.chars().rev().collect();
        if s.first_token.is_none() {
            s.first_token = Some(now);
        }
    }
    if par {
        let mut r = rate.lock().unwrap();
        if r.len() >= RATE_SAMPLES {
            r.pop_front();
        }
        r.push_back((now, n));
    }
}

// ---------------------------------------------------------------------------
// The token step (the body of the Python `for t in gen:` loop).
// ---------------------------------------------------------------------------

/// The raw path's per-pass mutable state. Mirrors `run`'s [`PassLoop`](crate::service_run), minus
/// the parser/hold/thinking channels the raw path has none of. The owned fields are per-pass
/// snapshots or counters; the `&mut` fields borrow the request's `n`, `detok`, `stops`, `finish`.
struct RawPassLoop<'a, T: DetokSource> {
    /// The tokens generated (Python's `n`).
    n: &'a mut i64,
    /// The prompt's length snapshot for the in-loop reused clamp (Python's `len(ids)`).
    len_ids: i64,
    /// When the last piece or ping went out, for the keep-alive beat (Python's `last_out`).
    last_out: f64,
    /// The generation `engine.last` had before the request (Python's `engine_last0`).
    engine_last0_gen: u64,
    /// The generated tokens' count (Python's `len(seg)`).
    seg_len: i64,
    /// The pass drained without a break (Python's `drained`).
    drained: bool,
    /// The consumer left mid-stream (Python's `GeneratorExit`).
    disconnected: bool,
    /// The loop broke on a stop token or a stop string (Python's `break`).
    broke: bool,
    /// The incremental decoder (Python's `detok`).
    detok: &'a mut Detokenizer<T>,
    /// The stop-string matcher, when the request named stop strings (Python's `stops`).
    stops: &'a mut Option<StopMatcher>,
    /// How the reply ends (Python's `finish`).
    finish: &'a mut String,
}

/// One generated token's worth of the raw path — Python's `for t in gen:` body. Returns
/// [`SoloFlow::Stop`] to break the engine's stream (an end token, a stop string, or the consumer
/// leaving); [`SoloFlow::Continue`] otherwise.
fn raw_token_step<T>(
    engine: &Arc<dyn EngineFacts>,
    st: &Arc<Mutex<RequestStatus>>,
    rate: &Arc<Mutex<VecDeque<(f64, i64)>>>,
    live: Option<&Arc<LiveRequest>>,
    stop_ids: &HashSet<u32>,
    par: bool,
    pl: &mut RawPassLoop<'_, T>,
    emit: &mut dyn FnMut(RawItem) -> ServiceFlow,
    pick: PickToken,
) -> SoloFlow
where
    T: DetokSource,
{
    let t = pick.id as u32;
    // The engine's end token is not part of the reply (service_raw.py:142-144).
    if stop_ids.contains(&t) {
        *pl.finish = "stop".to_string();
        pl.broke = true;
        return SoloFlow::Stop;
    }
    *pl.n += 1;
    if let Some(l) = live {
        if *pl.n == 1 {
            l.set_state(LiveState::Answering);
        }
    }
    pl.seg_len += 1;
    let mut piece = pl.detok.push(t);
    if let Some(stops) = pl.stops.as_mut() {
        piece = stops.push(&piece);
    }
    if !piece.is_empty() {
        note_text(*pl.n, &piece, st, rate, par);
        if emit(RawItem::Piece(piece)) == ServiceFlow::Stop {
            pl.disconnected = true;
            return SoloFlow::Stop;
        }
        pl.last_out = crate::engine_control::monotonic_secs();
    } else if crate::engine_control::monotonic_secs() - pl.last_out >= KEEPALIVE_S {
        pl.last_out = crate::engine_control::monotonic_secs();
        if emit(RawItem::Ping) == ServiceFlow::Stop {
            pl.disconnected = true;
            return SoloFlow::Stop;
        }
    }
    // The prefix reuse, once the engine reports it (service_raw.py:161-166).
    if st.lock().unwrap().reused.is_none() {
        if let Some(run_last) = engine.last() {
            if run_last.last_gen != pl.engine_last0_gen {
                if let Some(reused) = run_last.last.reused {
                    st.lock().unwrap().reused = Some(reused.min(pl.len_ids));
                }
            }
        }
    }
    // A stop string ended the reply; the engine is STOPped when the pass closes (service_raw.py:167-169).
    if pl.stops.as_ref().is_some_and(|s| s.hit().is_some()) {
        *pl.finish = "stop".to_string();
        pl.broke = true;
        return SoloFlow::Stop;
    }
    SoloFlow::Continue
}

// ---------------------------------------------------------------------------
// run_raw
// ---------------------------------------------------------------------------

impl<T: ControlSource + DetokSource + CoreTokenizer> ServiceCore<T> {
    /// The raw-completion path (`/v1/completions`, `/api/v1/generate`): `text` is the model's prompt
    /// as sent — no template, no thinking, no tool parsing; what the model writes is what the client
    /// gets. Emits [`RawItem::Piece`] per decoded piece, [`RawItem::Ping`] as heartbeat, and
    /// [`RawItem::Done`] last. `ids` may be a [`PromptText`](crate::prompt::PromptText) (the engine
    /// tokenizes) or token ids. The server's sampling defaults fill the fields the request leaves
    /// out, as on the chat path.
    #[allow(clippy::too_many_arguments)]
    pub fn run_raw(
        &mut self,
        req: RawRequest,
        emit: &mut dyn FnMut(RawItem) -> ServiceFlow,
    ) -> Result<(), SoloFailure> {
        let RawRequest {
            mut ids,
            mut max_new,
            sampling,
            cancel,
            session,
            live,
            pin_session,
        } = req;

        // `sampling = self.with_defaults(sampling)` (service_raw.py:30).
        let sampling = self.with_defaults(sampling);
        let par = self.engine.batch() != 0;

        // `st = {} if par else self.status` + `rate = deque(...) if par else self.rate` (31-33).
        let engine: Arc<dyn EngineFacts> = Arc::clone(&self.engine);
        let st: Arc<Mutex<RequestStatus>> = if par {
            Arc::new(Mutex::new(RequestStatus::default()))
        } else {
            Arc::clone(&self.status)
        };
        let rate: Arc<Mutex<VecDeque<(f64, i64)>>> = if par {
            Arc::new(Mutex::new(VecDeque::new()))
        } else {
            Arc::clone(&self.rate)
        };
        let wait_key = WaitKey::new();

        // `detok, n, finish = Detokenizer(self.tok), 0, "length"` (36) — the raw path's Detokenizer
        // carries no marks.
        let mut detok = Detokenizer::new(self.tok.clone(), HashMap::new());
        let mut n: i64 = 0;
        let mut finish = "length".to_string();

        // `stop_list = stop_strings(sampling)` + `stops = StopMatcher(stop_list) if stop_list` (37-38).
        let stop_list = stop_strings(if sampling.is_null() { None } else { Some(&sampling) })
            .map_err(|e| SoloFailure::Request(RequestError::Client(e)))?;
        let mut stops = if stop_list.is_empty() {
            None
        } else {
            Some(StopMatcher::new(&stop_list))
        };

        // `timings, before, reused0, prompt_ms0 = None, None, None, None` (39).
        let mut timings: Option<Timings> = None;
        let mut reused0: Option<i64> = None;
        let mut prompt_ms0: Option<f64> = None;

        // `engine_last0 = getattr(self.engine, "last", None)` + `counted_last = engine_last0` (40-41).
        // The raw path is single-pass, so Python's `counted_last` is only ever compared against
        // `engine_last0` here — its per-pass rebind never happens.
        let engine_last0 = engine.last();
        let engine_last0_gen = engine_last0.as_ref().map(|r| r.last_gen).unwrap_or(u64::MAX);

        // `path = ... or "/v1/completions"` + `arrived = ... or time.time()` (42-43).
        let path = self
            .request_ctx
            .path
            .clone()
            .unwrap_or_else(|| "/v1/completions".to_string());
        let path_ref: &str = &path;
        let arrived = self.request_ctx.arrived.unwrap_or_else(crate::service_core::now);

        // `stamps, takes_stamps = {}, "stamps" in params` (45) — the port always hands stamps over.
        let mut stamps: HashMap<String, f64> = HashMap::new();
        let mut kv_refused: Option<&'static str> = None;

        // `emb = getattr(self.embeddings, "path", None)` (47).
        let emb: Option<String> = self.embeddings.borrow().clone();
        let emb_ref: Option<&str> = emb.as_deref();

        // Queue bookkeeping: `self.status["queued"] += 1` + the `waiting` entry (48-51).
        let len_ids = ids.len();
        {
            let mut status = self.status.lock().unwrap();
            status.queued += 1;
        }
        self.waiting.insert(
            wait_key.id(),
            WaitingRow {
                api: "completions".to_string(),
                model: self.model.clone(),
                prompt_tokens: len_ids,
                started: crate::service_core::now(),
                live: live.clone(),
            },
        );

        // ── The turn wait (service_raw.py:53-91): the VRAM gate then the FIFO. `wait_turn` unqueues
        // on the Cancelled/Closed paths. ─────────────────────────────────────────────────────────
        let cancel_check = {
            let cancel = Arc::clone(cancel);
            move || cancel.is_set()
        };
        let mut keepalive = || true;
        let turn = match self.wait_turn(&cancel_check, wait_key.key(), &mut keepalive) {
            TurnWait::Acquired(guard) => guard,
            TurnWait::Cancelled => {
                // Cancelled while queued: a minimal cancel-done, no settle (service_raw.py:60-66).
                let _ = emit(RawItem::Done(RawDone {
                    finish: "cancel".to_string(),
                    completion_tokens: 0,
                    reused: 0,
                    timings: None,
                    prompt_tokens: len_ids,
                    stop_sequence: None,
                }));
                // The outer `finally` (service_raw.py:251-253) unlinks on every exit path.
                if let Some(emb_path) = &emb {
                    let _ = std::fs::remove_file(emb_path);
                }
                return Ok(());
            }
            TurnWait::Closed => {
                // The consumer closed us at a ping: unqueued, the request ends (GeneratorExit).
                // The outer `finally` (service_raw.py:251-253) still unlinks the embeddings file.
                if let Some(emb_path) = &emb {
                    let _ = std::fs::remove_file(emb_path);
                }
                return Ok(());
            }
        };

        // ── The request body (the `with turn:` / `try:` block, service_raw.py:92-250) ────────────
        let mut body_err: Option<SoloFailure> = None;

        // The dequeue + `ensure_loaded` + the status registration (service_raw.py:94-109). `run_raw`
        // registers inline — not through `start_request` — because its `api` is `"completions"` and
        // its `model` is the service's own, neither of which `start_request` derives.
        self.unqueue(wait_key.key());
        match self.ensure_loaded() {
            Ok(()) => {}
            Err(e) => {
                body_err = Some(server_to_solo(e));
            }
        }
        if body_err.is_none() {
            let key = Arc::as_ptr(&st) as usize;
            let started = crate::service_core::now();
            {
                let lock = self.status_lock.lock().unwrap();
                let _guard = &lock;
                self.slot_requests.push((key, live.clone()));
                {
                    let mut s = st.lock().unwrap();
                    s.busy = true;
                    s.phase = "reading the prompt".to_string();
                    s.prompt_tokens = len_ids;
                    s.generated = 0;
                    s.started = started;
                    s.first_token = None;
                    s.tool = None;
                    s.tail.clear();
                    s.path = path_ref.to_string();
                    s.max_tokens = max_new;
                    s.slot = None;
                    s.reused = None;
                    s.thread = crate::service_finish::thread_id();
                    s.api = "completions".to_string();
                    s.model = self.model.clone();
                }
                if par {
                    self.live_reqs.push(LiveEntry {
                        status: Arc::clone(&st),
                        rate: Arc::clone(&rate),
                    });
                    let queued = {
                        let src = st.lock().unwrap();
                        let mut dst = self.status.lock().unwrap();
                        let queued = dst.queued;
                        *dst = src.clone();
                        // The request's status carries no `queued`; the service's counter survives.
                        dst.queued = queued;
                        queued
                    };
                    let _ = queued;
                }
                self.last_request_at = Some(started);
                rate.lock().unwrap().clear();
            }
        }

        // `if not takes_stamps: stamps["admitted"] = st["started"]` (110-111) — the staged port
        // always hands `stamps` over; self-heal `admitted` for an engine that leaves it empty.
        if stamps.is_empty() {
            if let Some(started) = st.lock().unwrap().first_token {
                let _ = started;
            }
            stamps.insert("admitted".to_string(), st.lock().unwrap().started);
        }

        // `before = getattr(self.engine, "last", None)` (115) + `live.state = "prompt"` (116-117).
        let before = engine.last();
        if let Some(l) = &live {
            l.set_state(LiveState::Prompt);
        }

        // Sync `max_new` from the text prompt (service_raw.py:120-121); the in-loop re-sync is
        // deferred (the pass holds the PromptText).
        if let Some(pt) = ids.as_text() {
            if pt.max_new.unwrap_or(0) != 0 {
                max_new = pt.max_new.unwrap();
            }
        }
        let cap = max_new - n;
        let pass_last0 = engine.last();

        // The stop-id set, captured once (Python reads `self.stop_ids` per token).
        let stop_ids = self.stop_ids();

        // Build the pass prompt (borrowing `ids`) + the EnginePass.
        let pass_prompt: PassPrompt = match &mut ids {
            ReqPrompt::Text(pt) => PassPrompt::Text(pt),
            ReqPrompt::Ids(v) => PassPrompt::Ids(v),
        };
        let sampling_map = sampling.as_object();
        let mut pass = EnginePass {
            prompt: pass_prompt,
            cap,
            sampling: sampling_map,
            cancel,
            stop_soon: None,
            embeddings: emb_ref,
            session,
            stamps: Some(&mut stamps),
            pin_session,
        };

        let mut pl = RawPassLoop {
            n: &mut n,
            len_ids,
            last_out: crate::engine_control::monotonic_secs(),
            engine_last0_gen,
            seg_len: 0,
            drained: false,
            disconnected: false,
            broke: false,
            detok: &mut detok,
            stops: &mut stops,
            finish: &mut finish,
        };

        let gen_result = engine.generate(&mut pass, &mut |yield_: SoloYield| -> SoloFlow {
            match yield_ {
                SoloYield::Heartbeat => {
                    // `yield "ping", None` (service_raw.py:139-141); the in-loop `ids.n` settle is
                    // deferred to after the pass.
                    pl.last_out = crate::engine_control::monotonic_secs();
                    if emit(RawItem::Ping) == ServiceFlow::Stop {
                        pl.disconnected = true;
                        return SoloFlow::Stop;
                    }
                    SoloFlow::Continue
                }
                SoloYield::Token(tok) => raw_token_step(
                    &engine,
                    &st,
                    &rate,
                    live.as_ref(),
                    &stop_ids,
                    par,
                    &mut pl,
                    emit,
                    tok,
                ),
            }
        });

        // The pass is done with the prompt; release the borrow so the post-pass logic can read `ids`.
        drop(pass);

        // Read back the pass's state before releasing the borrows of `n`/`detok`/`stops`/`finish`.
        let pl_drained = pl.drained;
        let pl_disconnected = pl.disconnected;
        let pl_broke = pl.broke;
        let pl_seg_len = pl.seg_len;
        drop(pl);
        let disconnected = pl_disconnected;

        // ── The engine failure family + the post-pass (service_raw.py:172-224) ──────────────────
        if disconnected {
            // GeneratorExit out of a yield: the reply ended mid-stream (service_raw.py:182-184).
            finish = "disconnect".to_string();
        } else if let Err(e) = gen_result {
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
        } else {
            let drained = pl_drained || (!pl_broke && gen_result.is_ok());
            let run_last = engine.last();

            // `_, _, hit_cap = pass_effective(...)` (service_raw.py:199-201). `rest_of_ctx` and
            // `live` take Python's defaults (`False`); the raw path passes neither.
            let fresh_last = fresh_last_for(pass_last0.as_ref(), run_last.as_ref());
            let pp: ProgressState = engine.prompt_progress().unwrap_or_default();
            let ctx_now = (engine.max_context() as i64).max(engine.known_ctx() as i64);
            let (_, _, hit_cap) = pass_effective(
                fresh_last.as_ref(),
                &pp,
                ctx_now,
                cap,
                max_new,
                n,
                pl_seg_len,
                false,
                drained,
                false,
            );

            // The window bookkeeping (service_raw.py:202-207).
            {
                let mut s = st.lock().unwrap();
                s.run_windows = 0;
                s.run_tokens = 0;
                if let Some(rl) = run_last.as_ref() {
                    if rl.last_gen != engine_last0_gen {
                        if let Some(w) = rl.last.windows {
                            s.windows = Some(s.windows.unwrap_or(0) + w);
                            s.window_tokens = Some(s.window_tokens.unwrap_or(0) + n);
                        }
                    }
                }
            }

            // The engine ended the request itself (service_raw.py:208-215).
            let mut engine_end = false;
            if let Some(rl) = run_last.as_ref() {
                if rl.last_gen != engine_last0_gen {
                    let fin = rl.last.finish.as_deref().unwrap_or("");
                    if fin == "error" || fin == "room" {
                        finish = "error".to_string();
                        if fin == "room" {
                            kv_refused = Some("grow");
                        }
                        let err = if fin == "room" {
                            crate::service_core::KV_GROW_ERR.to_string()
                        } else {
                            "the engine ended the request itself (the grammar allowed no token?)"
                                .to_string()
                        };
                        println!("[server] error: engine reported {err}");
                        body_err = Some(SoloFailure::Request(RequestError::Engine(err)));
                        engine_end = true;
                    }
                }
            }

            if !engine_end {
                // The prefix reuse, once the engine reports it (service_raw.py:216-219).
                if reused0.is_none() {
                    if let Some(rl) = run_last.as_ref() {
                        if rl.last_gen != engine_last0_gen {
                            if let Some(reused) = rl.last.reused {
                                reused0 = Some(reused.min(len_ids));
                                prompt_ms0 = rl.last.prompt_ms;
                            }
                        }
                    }
                }
                // The cancel / stopping check (service_raw.py:220-224).
                if cancel.is_set() {
                    finish = "cancel".to_string();
                } else if finish == "length" && !hit_cap && self.stopping.load(
                    std::sync::atomic::Ordering::Relaxed,
                ) {
                    finish = "error".to_string();
                    body_err = Some(SoloFailure::Died("the server is stopping".to_string()));
                }
            }
        }

        // ── The `finally:` (service_raw.py:229-250): `live.state = "finished"` + the settle. ─────
        if let Some(l) = &live {
            l.set_state(LiveState::Finished);
        }
        if body_err.is_none() {
            let ids_for_settle = current_prompt_ids(&mut ids, None);
            timings = self.settle_request(
                &st,
                par,
                path_ref,
                &ids_for_settle,
                n,
                &finish,
                cancel.is_set(),
                before.as_ref().map(|b| b.last_gen),
                reused0,
                prompt_ms0,
                arrived,
                stamps.get("admitted").copied(),
                kv_refused,
                false,
                None,
            );
        }

        // ── The outer `finally:` (service_raw.py:251-253): unlink the embeddings file. ───────────
        if let Some(emb_path) = &emb {
            let _ = std::fs::remove_file(emb_path);
        }
        self.waiting.remove(&wait_key.id());
        drop(turn);

        // The consumer left: wind down without emitting Done (service_raw.py:226-228).
        if disconnected {
            return Ok(());
        }
        if let Some(e) = body_err {
            return Err(e);
        }

        // ── The tail (service_raw.py:254-260) ───────────────────────────────────────────────────
        if let Some(s) = stops.as_ref() {
            if s.hit().is_none() && !s.held().is_empty() {
                // The held tail was not a stop string.
                let flushed = {
                    let s = stops.as_mut().unwrap();
                    s.flush()
                };
                if emit(RawItem::Piece(flushed)) == ServiceFlow::Stop {
                    return Ok(());
                }
            }
        }
        let reused = timings.as_ref().map(|t| t.cache_n).unwrap_or(0);
        let prompt_tokens = ids.len();
        let stop_sequence = stops
            .as_ref()
            .and_then(|s| s.hit().map(|h| h.to_string()));
        let done = RawDone {
            finish,
            completion_tokens: n,
            reused,
            timings: timings.as_ref().map(timings_value),
            prompt_tokens,
            stop_sequence,
        };
        let _ = emit(RawItem::Done(done));
        Ok(())
    }
}

/// Map an [`ServerFailure`] from `ensure_loaded` onto the `run` failure family: the engine-death
/// family stays, anything else is a request error. Mirrors `run`'s `server_to_solo`.
fn server_to_solo(e: ServerFailure) -> SoloFailure {
    match e {
        ServerFailure::EngineDied(msg) => SoloFailure::Died(msg),
        ServerFailure::EngineSilent(msg) => SoloFailure::Silent(msg),
        other => SoloFailure::Request(RequestError::Engine(other.message().to_string())),
    }
}
// ---------------------------------------------------------------------------
// Tests — the run-level mirror of serve/tests/test_raw_api.py's behavioural core. The two raw
// test files drive the HTTP handler, so their status-code/sampler-mapping assertions land with
// p4-handler; what `run_raw` itself owes is mirrored here over a scripted engine, exactly as
// serve/tests/test_tool_markup_retry.py's `Retry` is mirrored in service_run.rs.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod raw_tests {
    use super::*;
    use crate::prompt::{PromptText, PromptTokenizer};
    use crate::qwen::Qwen;
    use crate::qwen4::IM_END;
    use crate::text::ByteTokenizer;
    use serde_json::json;

    /// serve/tests/test_raw_api.py's SCRIPT / STOP / BEFORE.
    const SCRIPT: &str = "Once upon a time, in a village STOP BY THE WELL, there lived a cat.";
    const STOP: &str = "STOP BY THE WELL";
    const BEFORE: &str = "Once upon a time, in a village ";

    /// A scripted engine mirroring serve/engine/mock.py's `MockEngine` under test_raw_api.py's
    /// `ResidentEngine`: it replays the script (the tokenised reply plus the end token) as the
    /// token stream and records every prompt and sampling dict it is handed (Python's `asked()`).
    struct RawReplayEngine {
        max_context: u64,
        script: Vec<u32>,
        prompts: Mutex<Vec<Vec<u32>>>,
        samplings: Mutex<Vec<Option<Value>>>,
    }

    impl EngineFacts for RawReplayEngine {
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
            // Record the sampling the request carried (Python's `asked()`).
            self.samplings
                .lock()
                .unwrap()
                .push(pass.sampling.map(|m| Value::Object(m.clone())));
            let cap = pass.cap.max(0) as usize;
            let cancel = pass.cancel;
            for &tok in self.script.iter().take(cap) {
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

    /// What one raw run produced: the engine's prompts, the samplings it saw, and every item in
    /// emission order.
    struct RunLog {
        prompts: Vec<Vec<u32>>,
        samplings: Vec<Option<Value>>,
        items: Vec<RawItem>,
    }

    impl RunLog {
        /// The streamed text (Python's `"".join(chunk["choices"][0]["text"] for chunk in events)`).
        fn text(&self) -> String {
            self.items
                .iter()
                .filter_map(|i| match i {
                    RawItem::Piece(p) => Some(p.as_str()),
                    _ => None,
                })
                .collect()
        }

        /// The done line (Python's `events[-1]`).
        fn done(&self) -> &RawDone {
            self.items
                .iter()
                .rev()
                .find_map(|i| match i {
                    RawItem::Done(d) => Some(d),
                    _ => None,
                })
                .expect("the run emits a done line")
        }
    }

    /// Python's `RawApi.completion` at the run level: run one raw request against the scripted
    /// engine and collect everything it produced.
    fn run(script: &str, max_new: i64, sampling: Option<Value>) -> RunLog {
        let tok = ByteTokenizer;
        let prompt = tok.encode_simple("Tell me a story.", true);
        let mut script_ids = tok.encode_simple(script, true);
        script_ids.extend_from_slice(&tok.encode_simple(IM_END, true));
        let engine = Arc::new(RawReplayEngine {
            max_context: 200000,
            script: script_ids,
            prompts: Mutex::new(Vec::new()),
            samplings: Mutex::new(Vec::new()),
        });
        let facts: Arc<dyn EngineFacts> = engine.clone();
        let mut svc = ServiceCore::new(facts, tok, Box::new(Qwen::new()), "basalt", None);
        let cancel = Arc::new(WakeEvent::new());
        let req = RawRequest {
            ids: ReqPrompt::Ids(prompt),
            max_new,
            sampling: sampling.as_ref(),
            cancel: &cancel,
            session: None,
            live: None,
            pin_session: false,
        };
        let mut items: Vec<RawItem> = Vec::new();
        let _ = svc.run_raw(req, &mut |item| {
            items.push(item);
            ServiceFlow::Continue
        });
        let prompts = engine.prompts.lock().unwrap().clone();
        let samplings = engine.samplings.lock().unwrap().clone();
        RunLog {
            prompts,
            samplings,
            items,
        }
    }

    /// Mirrors test_raw_api.py::Completions::test_the_text_the_finish_and_the_usage: the whole
    /// script comes out — the raw path applies no template — the end token ends it with "stop",
    /// and the usage counts.
    #[test]
    fn the_text_the_finish_and_the_usage() {
        let tok = ByteTokenizer;
        let log = run(SCRIPT, 256, None);
        assert_eq!(log.prompts.len(), 1, "the raw path is single-pass");
        assert_eq!(
            tok.decode(&log.prompts[0]),
            "Tell me a story.",
            "the prompt reaches the engine as sent — no template"
        );
        assert_eq!(log.text(), SCRIPT, "the model's words are the client's words");
        let done = log.done();
        assert_eq!(done.finish, "stop", "the end token ends the reply");
        assert_eq!(
            done.completion_tokens,
            tok.encode_simple(SCRIPT, true).len() as i64,
            "the end token is not counted"
        );
        assert!(done.prompt_tokens > 0);
        assert_eq!(done.prompt_tokens, log.prompts[0].len() as i64);
        assert_eq!(done.stop_sequence, None, "no stop string was asked");
        assert_eq!(done.reused, 0, "the scripted engine reports no reuse");
    }

    /// Mirrors test_raw_api.py::Completions::test_max_tokens_cuts_the_completion.
    #[test]
    fn max_tokens_cuts_the_completion() {
        let log = run(SCRIPT, 3, None);
        assert_eq!(log.text(), &SCRIPT[..3], "the cap cuts the reply");
        let done = log.done();
        assert_eq!(done.finish, "length", "the cap ends the reply, not a stop");
        assert_eq!(done.completion_tokens, 3);
    }

    /// Mirrors test_raw_api.py::Completions::test_a_stop_string_ends_the_completion_and_is_left_out:
    /// a bare string, a one-element list and a list with a dead entry all behave the same.
    #[test]
    fn a_stop_string_ends_the_completion_and_is_left_out() {
        for stop in vec![json!(STOP), json!([STOP]), json!(["nothing here", STOP])] {
            let log = run(SCRIPT, 256, Some(json!({"stop": stop})));
            let text = log.text();
            assert_eq!(text, BEFORE, "the stop string is cut from the text");
            assert!(!text.contains(STOP), "the stop string is left out");
            let done = log.done();
            assert_eq!(done.finish, "stop");
            assert_eq!(done.stop_sequence.as_deref(), Some(STOP));
        }
    }

    /// Mirrors test_raw_api.py::Completions::test_a_stop_the_completion_never_reaches_leaves_it_whole.
    #[test]
    fn a_stop_the_completion_never_reaches_leaves_it_whole() {
        let log = run(SCRIPT, 256, Some(json!({"stop": "NO SUCH STRING"})));
        assert_eq!(log.text(), SCRIPT, "the whole script comes through");
        let done = log.done();
        assert_eq!(done.finish, "stop", "the end token still ends it");
        assert_eq!(done.stop_sequence, None, "the stop string never arrived");
    }

    /// Mirrors test_raw_api.py::Completions::test_a_completion_that_ends_on_the_start_of_a_stop_string_keeps_that_text:
    /// text that could still begin the stop string is kept, held tail flushed, never reported as a stop.
    #[test]
    fn a_completion_that_ends_on_the_start_of_a_stop_string_keeps_that_text() {
        // The reply ends on "cat." — the start of the stop string "cat. The end" never completes.
        let log = run(SCRIPT, 256, Some(json!({"stop": "cat. The end"})));
        assert_eq!(log.text(), SCRIPT, "the held tail is flushed, not lost");
        assert_eq!(log.done().stop_sequence, None);
        // The cap cuts the reply inside the stop string's start: the held text is kept too.
        let log = run(SCRIPT, 4, Some(json!({"stop": "Once more"})));
        assert_eq!(log.text(), &SCRIPT[..4]);
        assert_eq!(log.done().stop_sequence, None);
        assert_eq!(log.done().finish, "length");
    }

    /// Mirrors test_raw_api.py::Completions::test_the_stream_is_the_completion_in_chunks_then_done:
    /// the reply streams as pieces and the done line comes last.
    #[test]
    fn the_stream_is_the_completion_in_chunks_then_done() {
        let log = run(SCRIPT, 256, None);
        assert!(!log.items.is_empty(), "the reply streams");
        assert!(
            matches!(log.items.last(), Some(RawItem::Done(_))),
            "the done line is last"
        );
        assert_eq!(log.text(), SCRIPT, "the chunks are the completion");
        assert_eq!(log.done().finish, "stop");
    }

    /// Mirrors test_raw_api.py::Completions::test_logit_bias_reaches_the_engine: the request's
    /// sampling rides to the engine (the server defaults fill the gaps, as on the chat path).
    #[test]
    fn the_request_sampling_reaches_the_engine() {
        let log = run(
            SCRIPT,
            1,
            Some(json!({"logit_bias": {"7": -100}, "temperature": 0.4})),
        );
        let sampled = log
            .samplings
            .last()
            .cloned()
            .flatten()
            .expect("the engine saw a sampling");
        assert_eq!(
            sampled
                .get("logit_bias")
                .and_then(|v| v.get("7"))
                .and_then(Value::as_i64),
            Some(-100),
            "the logit bias reached the engine"
        );
        assert_eq!(
            sampled.get("temperature").and_then(Value::as_f64),
            Some(0.4),
            "the temperature reached the engine"
        );
    }

    /// Mirrors test_raw_gates.py's cancel-done at the run level: a request cancelled before its
    /// turn reports cancel with no tokens, and the engine is never asked.
    #[test]
    fn a_cancelled_request_reports_cancel_with_no_tokens() {
        let tok = ByteTokenizer;
        let prompt = tok.encode_simple("Tell me a story.", true);
        let mut script_ids = tok.encode_simple(SCRIPT, true);
        script_ids.extend_from_slice(&tok.encode_simple(IM_END, true));
        let engine = Arc::new(RawReplayEngine {
            max_context: 200000,
            script: script_ids,
            prompts: Mutex::new(Vec::new()),
            samplings: Mutex::new(Vec::new()),
        });
        let facts: Arc<dyn EngineFacts> = engine.clone();
        let mut svc = ServiceCore::new(facts, tok, Box::new(Qwen::new()), "basalt", None);
        let cancel = Arc::new(WakeEvent::new());
        cancel.set();
        let req = RawRequest {
            ids: ReqPrompt::Ids(prompt),
            max_new: 256,
            sampling: None,
            cancel: &cancel,
            session: None,
            live: None,
            pin_session: false,
        };
        let mut items: Vec<RawItem> = Vec::new();
        let _ = svc.run_raw(req, &mut |item| {
            items.push(item);
            ServiceFlow::Continue
        });
        let dones: Vec<&RawDone> = items
            .iter()
            .filter_map(|i| match i {
                RawItem::Done(d) => Some(d),
                _ => None,
            })
            .collect();
        assert_eq!(dones.len(), 1, "exactly one done line");
        assert_eq!(dones[0].finish, "cancel");
        assert_eq!(dones[0].completion_tokens, 0);
        assert!(
            items.iter().all(|i| !matches!(i, RawItem::Piece(_))),
            "no reply was streamed"
        );
        assert_eq!(
            engine.prompts.lock().unwrap().len(),
            0,
            "the engine was never asked"
        );
    }

    /// A byte tokenizer for the PromptText test: one id per byte, no specials.
    struct PlainTok;

    impl PromptTokenizer for PlainTok {
        fn encode(&self, text: &str, _parse_special: bool, _plain: &[(i64, i64)], _cuts: &[i64]) -> Vec<u32> {
            text.bytes().map(|b| b as u32).collect()
        }
    }

    /// The raw path's text prompt: the PromptText rides to the engine, and the max_new the engine
    /// settled on caps the answer (service_raw.py:120-121) — here the cap cuts the reply that the
    /// 256-token default would have run to its end.
    #[test]
    fn a_text_prompt_caps_the_answer_from_the_settled_max_new() {
        let tok = ByteTokenizer;
        let mut script_ids = tok.encode_simple(SCRIPT, true);
        script_ids.extend_from_slice(&tok.encode_simple(IM_END, true));
        let engine = Arc::new(RawReplayEngine {
            max_context: 200000,
            script: script_ids,
            prompts: Mutex::new(Vec::new()),
            samplings: Mutex::new(Vec::new()),
        });
        let facts: Arc<dyn EngineFacts> = engine.clone();
        let mut svc = ServiceCore::new(facts, tok, Box::new(Qwen::new()), "basalt", None);
        let cancel = Arc::new(WakeEvent::new());
        let mut pt = PromptText::new(
            Box::new(PlainTok),
            "Tell me a story.".to_string(),
            vec![],
            String::new(),
            false,
            vec![],
        );
        pt.max_new = Some(3); // what the engine settles on the room the prompt leaves
        let req = RawRequest {
            ids: ReqPrompt::Text(&mut pt),
            max_new: 256,
            sampling: None,
            cancel: &cancel,
            session: None,
            live: None,
            pin_session: false,
        };
        let mut items: Vec<RawItem> = Vec::new();
        let _ = svc.run_raw(req, &mut |item| {
            items.push(item);
            ServiceFlow::Continue
        });
        let text: String = items
            .iter()
            .filter_map(|i| match i {
                RawItem::Piece(p) => Some(p.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(text, &SCRIPT[..3], "the settled max_new capped the answer");
        let done = items
            .iter()
            .rev()
            .find_map(|i| match i {
                RawItem::Done(d) => Some(d),
                _ => None,
            })
            .expect("the run emits a done line");
        assert_eq!(done.finish, "length");
        // The prompt reached the engine as the text it encodes.
        let prompts = engine.prompts.lock().unwrap();
        assert_eq!(tok.decode(&prompts[0]), "Tell me a story.");
    }
}
