//! A request's bookkeeping on the status page: its start, the engine passes it counts and the
//! settling at its end — the faithful Rust port of `serve/service_finish.py` (`ServiceFinish`), the
//! stateful half that lands on the [`ServiceCore`] state.
//!
//! The four request-accounting methods and the slot lookup:
//! * [`ServiceCore::start_request`] (`_start_request`) — the request leaves the queue and the engine
//!   starts reading its prompt;
//! * [`ServiceCore::count_pass`] (`_count_pass`) — count one engine pass once after draining it,
//!   including a soft stop or disconnect;
//! * [`ServiceCore::settle_request`] (`_settle_request`) — settle status and history under the fifo,
//!   before the next request sets its own;
//! * [`ServiceCore::finish_request`] (`_finish_request`) — settle a finished request: the history row,
//!   the totals, the Prometheus record, the best-request book and the closing log line;
//! * [`ServiceCore::slot_of`] (`_slot_of`) — the slot a running request holds, as the slot table shows.
//!
//! Python's tests are the authority; the mirrors:
//! - `test_pass_counts.py::PassCounts` -> [`ServiceCore::count_pass`] + [`ServiceCore::settle_request`]
//!   (the counter groups, the unknown-counter propagation, the transfer shares and the history row,
//!   exercised without the `Service.run` generator the Python test drives).
//!
//! Deviations from Python, all documented at the site:
//! - Python's `st` is a dict shared by identity (`id(st)` keys the live/slot maps); here it is an
//!   [`Arc<Mutex<RequestStatus>>`] keyed by its address, and `run_last is pass_last0` becomes a
//!   `RunState::last_gen` comparison (the generation counter the engine-stats port already uses).
//! - Python's `self.accounting` (a replica shares the primary's counters) is deferred to the router
//!   port: a service accounts against itself until then.
//! - `cancel` is Python's `threading.Event`; the methods take its `is_set()` answer as a `bool`, read
//!   by the caller at the same moment.
//! - `self.request_ctx` is a `threading.local`; here it is a per-request field the handler sets (the
//!   per-thread scoping lands with the handler/router port).
//! - A slot index is a `usize` here (matching `done_line`/`slot_tag`) where Python's is an `int`.
#![allow(dead_code)] // staged module: the Service that consumes these is not ported yet.

use std::collections::{HashSet, VecDeque};
use std::sync::{Arc, Mutex};

use serde_json::{json, Map, Value};

use crate::engine_stats::{RunState, RunStats};
use crate::live::LiveRequest;
use crate::prometheus::Record;
use crate::service_core::{
    done_line, prompt_tokens_seen, py_round, request_timings, CoreTokenizer, ServiceCore, Timings,
};
use crate::service_status::BestRow;
use crate::text::{ControlSource, DetokSource};

/// The history keeps the newest 500 finished requests (Python's `deque(maxlen=500)`).
pub const HISTORY_MAX: usize = 500;

/// `time.time()`: seconds since the Unix epoch.
pub(crate) fn now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// `threading.get_ident()`: a stable per-thread integer. Rust's `ThreadId` is opaque, so its debug
/// value is hashed to a `u64` for the status's thread tag.
pub(crate) fn thread_id() -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    std::thread::current().id().hash(&mut hasher);
    hasher.finish()
}

// ─── The request's status (Python's `st` dict) ────────────────────────────────

/// A request's status as the status page shows it — Python's `st` dict (`{"busy": False, "queued": 0}`
/// before a request, every field set by [`ServiceCore::start_request`]). The single request in the
/// serial case is the service's own `status`; in the parallel case each running request has one and
/// the service's `status` mirrors the newest.
#[derive(Debug, Clone)]
pub struct RequestStatus {
    /// Whether a request is running.
    pub busy: bool,
    /// The requests queued (the server's; one per request waiting for the engine).
    pub queued: i64,
    /// What the model is doing now ("reading the prompt", "answering", ...).
    pub phase: String,
    /// The prompt's token count.
    pub prompt_tokens: i64,
    /// The tokens generated.
    pub generated: i64,
    /// When the request started.
    pub started: f64,
    /// When the first token arrived, when it did.
    pub first_token: Option<f64>,
    /// The tool call being written, when one is.
    pub tool: Option<String>,
    /// The last characters written (the newlines before a call).
    pub tail: String,
    /// The API path serving this request.
    pub path: String,
    /// The prompt's read time in ms, when the engine gave one.
    pub prompt_ms: Option<f64>,
    /// The decode time in ms summed over every pass that decoded.
    pub decode_ms: Option<f64>,
    /// The tokens decoded in every pass that decoded.
    pub decoded: Option<i64>,
    /// How many passes decoded.
    pub passes: Option<i64>,
    /// The windows the engine counted over all the request's runs.
    pub windows: Option<i64>,
    /// The tokens those windows held.
    pub window_tokens: Option<i64>,
    /// The engine counters summed over the completed passes (unknown once any pass omits one).
    pub pass_counts: PassCounts,
    /// The output cap the request was given.
    pub max_tokens: i64,
    /// The slot the request holds, as the slot table shows it.
    pub slot: Option<usize>,
    /// The cached prefix of the prompt, once the engine reports it.
    pub reused: Option<i64>,
    /// The thread running the request (`threading.get_ident()`).
    pub thread: u64,
    /// The API the request came in on ("anthropic" or "openai").
    pub api: String,
    /// The model the request names.
    pub model: String,
    /// This pass's token count (reset to 0 at the start of [`ServiceCore::count_pass`]).
    pub run_tokens: i64,
    /// This pass's window count (reset to 0 at the start of [`ServiceCore::count_pass`]).
    pub run_windows: i64,
}

impl Default for RequestStatus {
    /// Python's `self.status = {"busy": False, "queued": 0}`: not busy, nothing queued, every other
    /// field absent (read as `None`/`0`/empty until [`ServiceCore::start_request`] sets it).
    fn default() -> Self {
        Self {
            busy: false,
            queued: 0,
            phase: String::new(),
            prompt_tokens: 0,
            generated: 0,
            started: 0.0,
            first_token: None,
            tool: None,
            tail: String::new(),
            path: String::new(),
            prompt_ms: None,
            decode_ms: None,
            decoded: None,
            passes: None,
            windows: None,
            window_tokens: None,
            pass_counts: PassCounts::default(),
            max_tokens: 0,
            slot: None,
            reused: None,
            thread: 0,
            api: String::new(),
            model: String::new(),
            run_tokens: 0,
            run_windows: 0,
        }
    }
}

/// The engine counters a request sums over its passes — Python's `st["pass_counts"]` dict, keyed by
/// the four groups below. A counter is `None` once any completed pass omitted it (a partial numerator
/// or denominator would give a misleading rate); `counted` records whether any pass has written the
/// book at all (Python's `if totals`: the empty dict is falsy, so the cross-check and the
/// `totals.get(key, 0)` default only differ once a pass has run).
#[derive(Debug, Clone, Default)]
pub struct PassCounts {
    /// Draft tokens the engine offered.
    pub drafts_offered: Option<i64>,
    /// Draft tokens accepted.
    pub drafts_accepted: Option<i64>,
    /// Expert-cache hits.
    pub hits: Option<i64>,
    /// Expert-cache lookups.
    pub lookups: Option<i64>,
    /// Experts read over PCIe.
    pub offloaded: Option<i64>,
    /// Experts read from file.
    pub file_reads: Option<i64>,
    /// Whether any pass has written this book (Python's non-empty `totals` dict).
    counted: bool,
}

impl PassCounts {
    /// Whether any pass has written this book (Python's non-empty `totals` dict): the status
    /// serialisation states an empty `pass_counts` before the first pass and the counters after.
    pub fn is_counted(&self) -> bool {
        self.counted
    }

    /// `totals.get(key, 0) is not None` for one counter: a counter no pass has written yet is absent,
    /// which Python reads as `0` (not `None`, so known); an explicit `None` (a completed pass omitted
    /// it) is unknown.
    fn known(&self, value: Option<i64>) -> bool {
        if self.counted {
            value.is_some()
        } else {
            true
        }
    }

    /// `totals.get(key, 0)`: absent (before the first pass) reads as `0`; a written counter is its
    /// value (which `known` has just established is not `None` when the group is complete).
    fn current(&self, value: Option<i64>) -> i64 {
        if self.counted {
            value.unwrap_or(0)
        } else {
            0
        }
    }
}

/// A running request's own status and rate window — Python's `live_reqs[id(st)] = (st, rate)` entry.
#[derive(Debug, Clone)]
pub struct LiveEntry {
    /// The request's status (shared with the request's own flow).
    pub status: Arc<Mutex<RequestStatus>>,
    /// The request's rate samples (`(time, generated)`), a window of the last `RATE_SAMPLES`.
    pub rate: Arc<Mutex<VecDeque<(f64, i64)>>>,
}

/// One slot's last request — Python's `slot_last[slot]`: the context held and the draft counts.
#[derive(Debug, Clone, Copy)]
pub struct SlotLast {
    /// The context the slot holds (the prompt tokens seen plus the output).
    pub ctx: i64,
    /// Draft tokens the slot's last request offered.
    pub offered: Option<i64>,
    /// Draft tokens it accepted.
    pub accepted: Option<i64>,
    /// When it settled.
    pub at: f64,
}

/// A request waiting for the VRAM gate or the FIFO — Python's `waiting[id(wait_key)]` row.
#[derive(Clone)]
pub struct WaitingRow {
    /// The API the request came in on.
    pub api: String,
    /// The model it names.
    pub model: String,
    /// Its prompt's token count.
    pub prompt_tokens: i64,
    /// When it started waiting.
    pub started: f64,
    /// Its answer-now state, when it registered one.
    pub live: Option<Arc<LiveRequest>>,
}

/// The API path, model and arrival of the request being served — Python's `request_ctx`
/// (`threading.local`). A per-request field the handler sets; the per-thread scoping lands with the
/// handler/router port.
#[derive(Debug, Clone, Default)]
pub struct RequestCtx {
    /// The API path serving this request.
    pub path: Option<String>,
    /// The model the request names (`None`: the service's own model).
    pub model: Option<String>,
    /// When the request arrived.
    pub arrived: Option<f64>,
}

/// A finished request's row in the history — Python's `history.append({...})`.
#[derive(Debug, Clone, Default)]
pub struct HistoryRow {
    /// The pool's GPU index (present only when the service shares a pool's GPU).
    pub gpu: Option<i64>,
    /// The request's id (`r_0001` and so on).
    pub id: String,
    /// The API path serving it.
    pub path: String,
    /// The slot it held.
    pub slot: Option<usize>,
    /// When it started.
    pub time: f64,
    /// How long it took, in seconds.
    pub duration_s: f64,
    /// How it ended ("stop", "length", "cancel", "disconnect", "error").
    pub finish: String,
    /// The prompt tokens it got through.
    pub prompt_tokens: i64,
    /// The cached prefix of them.
    pub reused: Option<i64>,
    /// Its output tokens.
    pub output_tokens: i64,
    /// The prompt's read time in ms.
    pub prompt_ms: Option<f64>,
    /// Its decode rate, tok/s, when the engine gave one.
    pub decode_tok_s: Option<f64>,
    /// The expert-cache hit rate.
    pub hit_rate: Option<f64>,
    /// The share of expert reads over PCIe.
    pub pcie_share: Option<f64>,
    /// The share of expert reads from file.
    pub ssd_share: Option<f64>,
    /// Draft tokens offered.
    pub drafts_offered: Option<i64>,
    /// Draft tokens accepted.
    pub drafts_accepted: Option<i64>,
    /// Time to the first token, in seconds.
    pub ttft_s: Option<f64>,
    /// Tokens per decode window.
    pub draft_len: Option<f64>,
}

impl HistoryRow {
    /// The row as [`BestBook::note_best`](crate::service_status::BestBook::note_best) reads it.
    fn to_best_row(&self) -> BestRow {
        BestRow {
            id: self.id.clone(),
            time: self.time,
            output_tokens: self.output_tokens,
            decode_tok_s: self.decode_tok_s,
            prompt_tokens: self.prompt_tokens,
            reused: self.reused,
            prompt_ms: self.prompt_ms,
        }
    }

    /// The row as the `/metrics` `requests` list and the router's history report it: Python's
    /// `history.append({...})` dict (`service_finish.py`). The pool's GPU index rides only when the
    /// service shares a pool's GPU (Python's `**({"gpu": self.pool_gpu} if self.pool_gpu is not
    /// None else {})`); every figure Python rounds at the append the row already carries rounded,
    /// so this only serialises.
    pub fn to_json(&self) -> Value {
        let mut row = Map::new();
        if let Some(gpu) = self.gpu {
            row.insert("gpu".to_string(), json!(gpu));
        }
        row.insert("id".to_string(), json!(self.id));
        row.insert("path".to_string(), json!(self.path));
        row.insert("slot".to_string(), self.slot.map_or(Value::Null, |s| json!(s)));
        row.insert("time".to_string(), json!(self.time));
        row.insert("duration_s".to_string(), json!(self.duration_s));
        row.insert("finish".to_string(), json!(self.finish));
        row.insert("prompt_tokens".to_string(), json!(self.prompt_tokens));
        row.insert("reused".to_string(), self.reused.map_or(Value::Null, |v| json!(v)));
        row.insert("output_tokens".to_string(), json!(self.output_tokens));
        row.insert("prompt_ms".to_string(), self.prompt_ms.map_or(Value::Null, |v| json!(v)));
        row.insert("decode_tok_s".to_string(), self.decode_tok_s.map_or(Value::Null, |v| json!(v)));
        row.insert("hit_rate".to_string(), self.hit_rate.map_or(Value::Null, |v| json!(v)));
        row.insert("pcie_share".to_string(), self.pcie_share.map_or(Value::Null, |v| json!(v)));
        row.insert("ssd_share".to_string(), self.ssd_share.map_or(Value::Null, |v| json!(v)));
        row.insert("drafts_offered".to_string(), self.drafts_offered.map_or(Value::Null, |v| json!(v)));
        row.insert("drafts_accepted".to_string(), self.drafts_accepted.map_or(Value::Null, |v| json!(v)));
        row.insert("ttft_s".to_string(), self.ttft_s.map_or(Value::Null, |v| json!(v)));
        row.insert("draft_len".to_string(), self.draft_len.map_or(Value::Null, |v| json!(v)));
        Value::Object(row)
    }
}

/// `totals[key] += add` for a whole-number counter.
fn add_total_int(totals: &mut Map<String, Value>, key: &str, add: i64) {
    let cur = totals.get(key).and_then(|v| v.as_i64()).unwrap_or(0);
    totals.insert(key.to_string(), json!(cur + add));
}

/// `totals[key] += add` for a millisecond counter.
fn add_total_f64(totals: &mut Map<String, Value>, key: &str, add: f64) {
    let cur = totals.get(key).and_then(|v| v.as_f64()).unwrap_or(0.0);
    totals.insert(key.to_string(), json!(cur + add));
}

// ─── The request accounting (Python's `ServiceFinish`) ────────────────────────

impl<T: CoreTokenizer + ControlSource + DetokSource> ServiceCore<T> {
    /// Python's `_start_request`: the request leaves the queue and the engine starts reading its
    /// prompt. `par`: the request keeps its own status and rate window (the parallel case); otherwise
    /// `st`/`rate` are the service's own (Python's `st = self.status`, `rate = self.rate`). `wait_key`:
    /// this request's entry in `waiting`. `live`: its answer-now state, when it registered one.
    #[allow(clippy::too_many_arguments)]
    pub fn start_request(
        &mut self,
        st: &Arc<Mutex<RequestStatus>>,
        rate: &Arc<Mutex<VecDeque<(f64, i64)>>>,
        par: bool,
        wait_key: usize,
        path: &str,
        ids: &[u32],
        max_new: i64,
        live: Option<Arc<LiveRequest>>,
    ) {
        let lock = self.status_lock.clone();
        let _guard = lock.lock().unwrap();
        let key = Arc::as_ptr(st) as usize;
        // The server's queue loses one (Python's `self.status["queued"] -= 1`, always the service's).
        {
            let mut server = self.status.lock().unwrap();
            server.queued -= 1;
        }
        self.waiting.remove(&wait_key);
        self.slot_requests.push((key, live));
        let started = now();
        // Python's `getattr(self.request_ctx, "model", None) or self.model`.
        let model = match &self.request_ctx.model {
            Some(m) if !m.is_empty() => m.clone(),
            _ => self.model.clone(),
        };
        let api = if path == "/v1/messages" { "anthropic" } else { "openai" };
        {
            let mut s = st.lock().unwrap();
            s.busy = true;
            s.phase = "reading the prompt".to_string();
            s.prompt_tokens = ids.len() as i64;
            s.generated = 0;
            s.started = started;
            s.first_token = None;
            s.tool = None;
            s.tail.clear();
            s.path = path.to_string();
            s.prompt_ms = None;
            s.decode_ms = None;
            s.decoded = None;
            s.passes = None;
            s.windows = None;
            s.window_tokens = None;
            s.pass_counts = PassCounts::default();
            s.max_tokens = max_new;
            s.slot = None;
            s.reused = None;
            s.thread = thread_id();
            s.api = api.to_string();
            s.model = model;
        }
        if par {
            // The request keeps its own status and rate window; the service's status mirrors it.
            self.live_reqs.push(LiveEntry { status: st.clone(), rate: rate.clone() });
            let queued = {
                let src = st.lock().unwrap();
                let mut dst = self.status.lock().unwrap();
                let queued = dst.queued;
                *dst = src.clone();
                // Python's `self.status.update(st)` copies the request's keys; the request's status
                // carries no `queued`, so the service's own counter survives the update.
                dst.queued = queued;
                queued
            };
            let _ = queued;
        }
        self.last_request_at = Some(now());
        rate.lock().unwrap().clear(); // drop the previous request's samples
    }

    /// Python's `_count_pass`: count this pass once after draining its generator, including a soft
    /// stop or disconnect. `run_last` is the engine's `last` after the pass; `pass_last0_gen` the
    /// generation it had before (Python's `run_last is pass_last0`: a differing generation means a
    /// fresh DONE line, the same one means the engine did not rebind `last`). `pass_tokens` is the
    /// tokens this pass wrote.
    pub fn count_pass(
        &mut self,
        st: &Arc<Mutex<RequestStatus>>,
        run_last: Option<&RunState>,
        pass_last0_gen: Option<u64>,
        pass_tokens: i64,
    ) {
        let lock = self.status_lock.clone();
        let _guard = lock.lock().unwrap();
        {
            let mut s = st.lock().unwrap();
            s.run_tokens = 0;
            s.run_windows = 0;
        }
        // `not isinstance(run_last, dict)`: no engine `last` at all.
        let run = match run_last {
            Some(rs) => rs,
            None => return,
        };
        // `run_last is pass_last0`: no new DONE line.
        if pass_last0_gen == Some(run.last_gen) {
            return;
        }
        let mut s = st.lock().unwrap();
        let run = &run.last;
        // A partial numerator or denominator would give a misleading rate. Keep a group unknown once
        // any completed pass omits one of its counters. Older engines report file reads against
        // lookups alone: don't mix the two denominators.
        if s.pass_counts.counted && (s.pass_counts.offloaded.is_none() != run.offloaded.is_none()) {
            s.pass_counts.file_reads = None;
        }
        // (drafts_offered, drafts_accepted)
        let complete = s.pass_counts.known(s.pass_counts.drafts_offered)
            && s.pass_counts.known(s.pass_counts.drafts_accepted)
            && run.drafts_offered.is_some()
            && run.drafts_accepted.is_some();
        if complete {
            let offered = s.pass_counts.current(s.pass_counts.drafts_offered) + run.drafts_offered.unwrap();
            let accepted = s.pass_counts.current(s.pass_counts.drafts_accepted) + run.drafts_accepted.unwrap();
            s.pass_counts.drafts_offered = Some(offered);
            s.pass_counts.drafts_accepted = Some(accepted);
        } else {
            s.pass_counts.drafts_offered = None;
            s.pass_counts.drafts_accepted = None;
        }
        // (hits, lookups)
        let complete =
            s.pass_counts.known(s.pass_counts.hits) && s.pass_counts.known(s.pass_counts.lookups) && run.hits.is_some() && run.lookups.is_some();
        if complete {
            let hits = s.pass_counts.current(s.pass_counts.hits) + run.hits.unwrap();
            let lookups = s.pass_counts.current(s.pass_counts.lookups) + run.lookups.unwrap();
            s.pass_counts.hits = Some(hits);
            s.pass_counts.lookups = Some(lookups);
        } else {
            s.pass_counts.hits = None;
            s.pass_counts.lookups = None;
        }
        // (offloaded,)
        let complete = s.pass_counts.known(s.pass_counts.offloaded) && run.offloaded.is_some();
        s.pass_counts.offloaded = if complete {
            Some(s.pass_counts.current(s.pass_counts.offloaded) + run.offloaded.unwrap())
        } else {
            None
        };
        // (file_reads,)
        let complete = s.pass_counts.known(s.pass_counts.file_reads) && run.file_reads.is_some();
        s.pass_counts.file_reads = if complete {
            Some(s.pass_counts.current(s.pass_counts.file_reads) + run.file_reads.unwrap())
        } else {
            None
        };
        s.pass_counts.counted = true;
        // The pass's windows as the engine counted them over all its runs (solo and slot).
        if run.windows.unwrap_or(0) != 0 {
            s.windows = Some(s.windows.unwrap_or(0) + run.windows.unwrap());
            s.window_tokens = Some(s.window_tokens.unwrap_or(0) + pass_tokens);
        }
        // A request that took several passes decoded in all of them: its rate is every pass's tokens
        // over every pass's time, not the last pass's.
        if run.decode_ms.is_some() {
            s.decode_ms = Some(s.decode_ms.unwrap_or(0.0) + run.decode_ms.unwrap());
            s.decoded = Some(s.decoded.unwrap_or(0) + run.generated.unwrap_or(0));
            s.passes = Some(s.passes.unwrap_or(0) + 1);
        }
    }

    /// Python's `_settle_request`: settle status and history under the fifo, before the next request
    /// sets its own; the request's timings (`None` when no DONE line arrived). `cut_thinking`: the cap
    /// ended the reply inside the thinking. `raw_ids`: the generated ids to print (`--debug`).
    #[allow(clippy::too_many_arguments)]
    pub fn settle_request(
        &mut self,
        st: &Arc<Mutex<RequestStatus>>,
        par: bool,
        path: &str,
        ids: &[u32],
        n: i64,
        finish: &str,
        cancel_set: bool,
        before_gen: Option<u64>,
        reused0: Option<i64>,
        prompt_ms0: Option<f64>,
        arrived: f64,
        admitted: Option<f64>,
        kv_refused: Option<&str>,
        cut_thinking: bool,
        raw_ids: Option<&[u32]>,
    ) -> Option<Timings> {
        let lock = self.status_lock.clone();
        let _guard = lock.lock().unwrap();
        let key = Arc::as_ptr(st) as usize;
        self.slot_requests.retain(|(k, _)| *k != key);
        let mut timings = None;
        let busy = {
            let s = st.lock().unwrap();
            s.busy
        };
        if busy {
            // Only a new DONE populates pass_counts. Leave the engine's own last pass intact.
            let mut last = RunStats::default();
            let (counted, passes, st_decode_ms, st_decoded) = {
                let s = st.lock().unwrap();
                (s.pass_counts.counted, s.passes.unwrap_or(0), s.decode_ms, s.decoded)
            };
            if counted {
                if let Some(fresh) = self.engine.last() {
                    last = fresh.last;
                }
                let s = st.lock().unwrap();
                last.drafts_offered = s.pass_counts.drafts_offered;
                last.drafts_accepted = s.pass_counts.drafts_accepted;
                last.hits = s.pass_counts.hits;
                last.lookups = s.pass_counts.lookups;
                last.offloaded = s.pass_counts.offloaded;
                last.file_reads = s.pass_counts.file_reads;
            }
            // A request that took several passes decoded in all of them.
            if passes > 1 && last.decode_ms.is_some() {
                last.decode_ms = st_decode_ms;
                last.generated = st_decoded;
            }
            timings = self.finish_request(
                st,
                path,
                ids,
                n,
                finish,
                cancel_set,
                last,
                before_gen,
                reused0,
                prompt_ms0,
                arrived,
                admitted,
                kv_refused,
            );
            if cut_thinking {
                println!(
                    "[server] warning: max tokens reached while thinking, no answer \
                     (set reasoning_budget_tokens, or start with --reasoning-budget-tokens)"
                );
            }
            if let Some(raw) = raw_ids {
                if !raw.is_empty() {
                    let decoded = self.tok.decode_all(raw);
                    println!("[server] raw: {decoded:?}");
                }
            }
        }
        {
            let mut s = st.lock().unwrap();
            s.busy = false;
            s.tail.clear(); // drop the tail once done
            s.tool = None;
        }
        if par {
            self.live_reqs.retain(|e| !Arc::ptr_eq(&e.status, st));
            match self.live_reqs.last() {
                // The newest request still running: the service's status mirrors it.
                Some(newest) => {
                    let queued = {
                        let src = newest.status.lock().unwrap();
                        let mut dst = self.status.lock().unwrap();
                        let queued = dst.queued;
                        *dst = src.clone();
                        dst.queued = queued;
                        queued
                    };
                    let _ = queued;
                }
                None => {
                    let mut dst = self.status.lock().unwrap();
                    dst.busy = false;
                    dst.tail.clear();
                    dst.tool = None;
                }
            }
        }
        timings
    }

    /// Python's `_finish_request`: settle a finished request before the next one sets its status.
    /// Call with `status_lock` held (the caller holds it). `admitted`: when the engine began reading
    /// its prompt (`None`: it never did); `kv_refused`: "admit" or "grow" when the KV pool had no
    /// room. An "admit" refusal never read its prompt, so it has no queue time. `before_gen`: the
    /// engine `last`'s generation before the request (Python's `before`; a differing generation means
    /// a DONE line arrived for this request).
    #[allow(clippy::too_many_arguments)]
    fn finish_request(
        &mut self,
        st: &Arc<Mutex<RequestStatus>>,
        path: &str,
        ids: &[u32],
        n: i64,
        finish: &str,
        cancel_set: bool,
        mut last: RunStats,
        before_gen: Option<u64>,
        reused0: Option<i64>,
        prompt_ms0: Option<f64>,
        arrived: f64,
        admitted: Option<f64>,
        kv_refused: Option<&str>,
    ) -> Option<Timings> {
        // The first run's reuse and read time, when the engine reported them.
        if reused0.is_some() && last.reused.is_some() {
            last.reused = reused0;
            if let Some(p) = prompt_ms0 {
                last.prompt_ms = Some(p);
            }
        }
        let (started, first_token, slot_before) = {
            let s = st.lock().unwrap();
            (s.started, s.first_token, s.slot)
        };
        let hit_rate = match last.lookups {
            Some(l) if l != 0 => Some(py_round(last.hits.unwrap_or(0) as f64 / l as f64, 3)),
            _ => None,
        };
        // experts read over PCIe or computed elsewhere are not in the hit rate's lookups
        let routed = match last.lookups {
            Some(l) => l + last.offloaded.unwrap_or(0),
            None => 0,
        };
        let pcie_share = match (last.offloaded, routed) {
            (Some(off), r) if r != 0 => Some(py_round(off as f64 / r as f64, 3)),
            _ => None,
        };
        let ssd_share = match (last.file_reads, routed) {
            (Some(fr), r) if fr != 0 && r != 0 => Some(py_round(fr as f64 / r as f64, 3)),
            _ => None,
        };
        let seen = prompt_tokens_seen(ids.len() as i64, &last);
        // The request's accounting. Python accounts against `self.accounting` (a replica shares the
        // primary's counters); that indirection lands with the router port, so a service accounts
        // against itself until then.
        self.requests_done += 1;
        add_total_int(&mut self.totals, "prompt", seen);
        add_total_int(&mut self.totals, "reused", last.reused.unwrap_or(0));
        add_total_int(&mut self.totals, "written", n);
        add_total_f64(&mut self.totals, "prompt_ms", last.prompt_ms.unwrap_or(0.0));
        add_total_f64(&mut self.totals, "decode_ms", last.decode_ms.unwrap_or(0.0));
        self.save_totals();
        if let Some(slot) = slot_before {
            self.slot_last.insert(
                slot,
                SlotLast { ctx: seen + n, offered: last.drafts_offered, accepted: last.drafts_accepted, at: now() },
            );
        }
        // Python's `ft - st["started"] if ft and st.get("started")`: a zero first-token time or a zero
        // start reads as absent.
        let ttft = match (first_token, started) {
            (Some(ft), s) if ft != 0.0 && s != 0.0 => Some(ft - s),
            _ => None,
        };
        let now_done = now();
        let queue_s = match admitted {
            Some(adm) if kv_refused != Some("admit") => Some(adm - arrived),
            _ => None,
        };
        self.prom.record(Record {
            finish: Some(finish),
            ttft_s: first_token.filter(|ft| *ft != 0.0).map(|ft| ft - arrived),
            duration_s: Some(now_done - arrived),
            decode_ms: last.decode_ms,
            output_tokens: n,
            drafts_offered: last.drafts_offered,
            drafts_accepted: last.drafts_accepted,
            queue_s,
            kv_refused,
        });
        let (windows, window_tokens) = {
            let s = st.lock().unwrap();
            (s.windows.unwrap_or(0), s.window_tokens.unwrap_or(0))
        };
        let dl = if windows != 0 { Some(window_tokens as f64 / windows as f64) } else { None };
        let slot = self.slot_of(st);
        let decode_tok_s = match (n, last.generated, last.decode_ms) {
            (nn, Some(g), Some(d)) if nn != 0 && g != 0 && d != 0.0 => Some(py_round(g as f64 / (d / 1000.0), 1)),
            _ => None,
        };
        let row = HistoryRow {
            gpu: self.pool_gpu,
            id: format!("r_{:04}", self.requests_done),
            path: path.to_string(),
            slot,
            time: started,
            duration_s: py_round(now_done - started, 1),
            finish: finish.to_string(),
            prompt_tokens: seen,
            reused: last.reused,
            output_tokens: n,
            prompt_ms: last.prompt_ms,
            decode_tok_s,
            hit_rate,
            pcie_share,
            ssd_share,
            drafts_offered: last.drafts_offered,
            drafts_accepted: last.drafts_accepted,
            ttft_s: ttft.map(|t| py_round(t, 2)),
            draft_len: dl.map(|d| py_round(d, 2)),
        };
        self.history.push_back(row.clone());
        if self.history.len() > HISTORY_MAX {
            self.history.pop_front();
        }
        // A best belongs to the engine that made it: a restarted engine starts its own.
        let gen = self.engine.gen().unwrap_or(self.best.best_gen);
        self.best.note_best(gen, &row.to_best_row());
        let mut timings = None;
        // A DONE line arrived for this request: a fresh `last` the request's own generation replaced.
        if let Some(fresh) = self.engine.last() {
            if before_gen != Some(fresh.last_gen) {
                timings = request_timings(seen, n, &last, windows, window_tokens);
                self.last_timings = match &timings {
                    Some(t) => Some((t.clone(), now() as i64)),
                    None => None,
                };
            }
        }
        self.last_request_at = Some(now());
        let rate = match first_token {
            Some(ft) if ft != 0.0 => n as f64 / (now() - ft).max(1e-6),
            _ => 0.0,
        };
        println!(
            "{}",
            done_line(
                slot,
                seen,
                n,
                finish,
                cancel_set,
                timings.as_ref(),
                ttft,
                rate,
                dl,
                hit_rate,
                pcie_share,
                ssd_share
            )
        );
        timings
    }

    /// Python's `_slot_of`: the slot a running request holds, as the slot table shows it (the lowest
    /// free one, kept to its end). Call with `status_lock` held.
    pub(crate) fn slot_of(&mut self, st: &Arc<Mutex<RequestStatus>>) -> Option<usize> {
        let total = (self.engine.batch() as usize).max(1);
        let key = Arc::as_ptr(st) as usize;
        let cur = {
            let s = st.lock().unwrap();
            s.slot
        };
        if cur.is_none() || cur.unwrap() >= total {
            // The slots the request's siblings hold.
            let taken: HashSet<usize> = self
                .live_reqs
                .iter()
                .filter(|e| (Arc::as_ptr(&e.status) as usize) != key)
                .filter_map(|e| {
                    let s = e.status.lock().unwrap();
                    s.slot.filter(|sl| *sl < total)
                })
                .collect();
            let free = (0..total).find(|i| !taken.contains(i));
            let mut s = st.lock().unwrap();
            s.slot = free;
            free
        } else {
            cur
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen::Qwen;
    use crate::service_core::{AnswerRoom, EngineFacts};
    use crate::text::ByteTokenizer;

    // A scripted engine: its `last`, slot count and generation are set per test.
    struct ScriptedEngine {
        last: Mutex<Option<RunState>>,
        batch: u64,
        gen: Option<i64>,
    }
    impl EngineFacts for ScriptedEngine {
        fn max_context(&self) -> u64 {
            4096
        }
        fn last(&self) -> Option<RunState> {
            self.last.lock().unwrap().clone()
        }
        fn batch(&self) -> u64 {
            self.batch
        }
        fn gen(&self) -> Option<i64> {
            self.gen
        }
    }

    fn make_core(batch: u64) -> (ServiceCore<ByteTokenizer>, Arc<ScriptedEngine>) {
        let eng = Arc::new(ScriptedEngine { last: Mutex::new(None), batch, gen: Some(1) });
        let engine_fact: Arc<dyn EngineFacts> = eng.clone();
        let core = ServiceCore::new(engine_fact, ByteTokenizer, Box::new(Qwen::new()), "m", None);
        (core, eng)
    }

    /// One engine pass's counter group (the six summed counters); the windows, reuse, read time and
    /// decode clock are set by the caller.
    fn counters(offered: i64, accepted: i64, hits: i64, lookups: i64, offloaded: i64, file_reads: i64) -> RunStats {
        let mut last = RunStats::default();
        last.drafts_offered = Some(offered);
        last.drafts_accepted = Some(accepted);
        last.hits = Some(hits);
        last.lookups = Some(lookups);
        last.offloaded = Some(offloaded);
        last.file_reads = Some(file_reads);
        last
    }

    fn fresh_status() -> Arc<Mutex<RequestStatus>> {
        Arc::new(Mutex::new(RequestStatus::default()))
    }

    fn rate_window() -> Arc<Mutex<VecDeque<(f64, i64)>>> {
        Arc::new(Mutex::new(VecDeque::new()))
    }

    // test_pass_counts.py::test_pool_engine_counts_for_api_history_and_prometheus — the counter
    // groups sum across the request's two passes and the history row and Prometheus record carry
    // them, without the Service.run generator the Python test drives.
    #[test]
    fn the_pool_engine_counts_for_the_history_and_prometheus() {
        let (mut core, eng) = make_core(2);
        let st = fresh_status();
        let rate = rate_window();
        let ids = [1u32, 2, 3, 4];
        core.start_request(&st, &rate, true, 7, "/v1/chat/completions", &ids, 2000, None);
        // The request's own status is busy and mirrored onto the service's.
        assert!(st.lock().unwrap().busy);
        assert!(core.status.lock().unwrap().busy);
        assert_eq!(core.live_reqs.len(), 1);

        // The engine's `last` before the request: none.
        let before_gen = eng.last.lock().unwrap().as_ref().map(|s| s.last_gen);
        assert_eq!(before_gen, None);

        // The first pass (FIRST's counters, reused=2, prompt_ms=23) rebounding the engine's `last`.
        let mut first = counters(14, 10, 80, 100, 4, 2);
        first.windows = Some(10);
        first.reused = Some(2);
        first.prompt_ms = Some(23.0);
        first.decode_ms = Some(100.0);
        first.generated = Some(10);
        let first = RunState { last: first, last_gen: 1, ..Default::default() };
        *eng.last.lock().unwrap() = Some(first.clone());
        core.count_pass(&st, Some(&first), before_gen, 20);

        // The second pass (SECOND's counters, reused=7, prompt_ms=1).
        let mut second = counters(8, 6, 20, 20, 1, 0);
        second.windows = Some(11);
        second.reused = Some(7);
        second.prompt_ms = Some(1.0);
        second.decode_ms = Some(117.0);
        second.generated = Some(11);
        let second = RunState { last: second, last_gen: 2, ..Default::default() };
        *eng.last.lock().unwrap() = Some(second.clone());
        core.count_pass(&st, Some(&second), Some(1), 17);

        // The counters summed: drafts 22/16, hits 100 over 120 lookups, offloaded 5, file reads 2.
        {
            let s = st.lock().unwrap();
            assert_eq!(s.pass_counts.drafts_offered, Some(22));
            assert_eq!(s.pass_counts.drafts_accepted, Some(16));
            assert_eq!(s.pass_counts.hits, Some(100));
            assert_eq!(s.pass_counts.lookups, Some(120));
            assert_eq!(s.pass_counts.offloaded, Some(5));
            assert_eq!(s.pass_counts.file_reads, Some(2));
            // The windows over all the request's runs, and every pass's decode time.
            assert_eq!(s.windows, Some(21));
            assert_eq!(s.window_tokens, Some(37));
            assert_eq!(s.decode_ms, Some(217.0));
            assert_eq!(s.decoded, Some(21));
            assert_eq!(s.passes, Some(2));
        }

        // Settle: the first pass's reuse and read time stand (reused0=2, prompt_ms0=23), as in
        // Service.run; the engine's own `last` (reused=7) is replaced by them.
        let timings = core.settle_request(
            &st,
            true,
            "/v1/chat/completions",
            &ids,
            21,
            "stop",
            false,
            before_gen,
            Some(2),
            Some(23.0),
            1000.0,
            Some(1000.5),
            None,
            false,
            None,
        );
        let t = timings.expect("a DONE line arrived: the request has timings");
        assert_eq!((t.draft_n, t.draft_n_accepted), (Some(22), Some(16)));
        assert_eq!(t.decode_windows, Some((21, 37)));
        assert_eq!((t.predicted_ms, t.cache_n, t.prompt_ms), (217.0, 2, 23.0));

        let row = core.history.back().expect("the history keeps the request").clone();
        assert_eq!(
            (row.hit_rate, row.pcie_share, row.ssd_share),
            (Some(0.833), Some(0.04), Some(0.016))
        );
        assert_eq!((row.drafts_offered, row.drafts_accepted), (Some(22), Some(16)));
        assert_eq!(row.id, "r_0001");
        assert_eq!(row.finish, "stop");
        // The request left the live set and the service's status went idle.
        assert!(core.live_reqs.is_empty());
        assert!(!core.status.lock().unwrap().busy);
        // Prometheus carries the summed drafts.
        let snap = core.prom.snapshot();
        assert_eq!((snap.drafts_offered, snap.drafts_accepted), (22, 16));
    }

    // test_pass_counts.py::test_missing_counter_is_unknown_across_passes — a counter one pass omits
    // stays unknown, and the shares it feeds are unknown too.
    #[test]
    fn a_missing_counter_is_unknown_across_passes() {
        let (mut core, eng) = make_core(0);
        let st = fresh_status();
        let rate = rate_window();
        let ids = [1u32, 2];
        core.start_request(&st, &rate, false, 1, "/v1/chat/completions", &ids, 100, None);
        let before_gen = eng.last.lock().unwrap().as_ref().map(|s| s.last_gen);

        // The first pass omits hits and drafts_accepted.
        let mut first = counters(14, 10, 80, 100, 4, 2);
        first.windows = Some(10);
        first.decode_ms = Some(100.0);
        first.generated = Some(10);
        first.hits = None;
        first.drafts_accepted = None;
        let first = RunState { last: first, last_gen: 1, ..Default::default() };
        *eng.last.lock().unwrap() = Some(first.clone());
        core.count_pass(&st, Some(&first), before_gen, 5);
        {
            let s = st.lock().unwrap();
            assert_eq!(s.pass_counts.hits, None);
            assert_eq!(s.pass_counts.lookups, None);
            assert_eq!(s.pass_counts.drafts_offered, None);
            assert_eq!(s.pass_counts.drafts_accepted, None);
            // The singleton groups are complete: they sum.
            assert_eq!(s.pass_counts.offloaded, Some(4));
            assert_eq!(s.pass_counts.file_reads, Some(2));
        }
        // The second pass is complete, but the unknown group stays unknown.
        let mut second = counters(8, 6, 20, 20, 1, 0);
        second.windows = Some(11);
        second.decode_ms = Some(117.0);
        second.generated = Some(11);
        let second = RunState { last: second, last_gen: 2, ..Default::default() };
        *eng.last.lock().unwrap() = Some(second.clone());
        core.count_pass(&st, Some(&second), Some(1), 5);
        {
            let s = st.lock().unwrap();
            assert_eq!(s.pass_counts.hits, None);
            assert_eq!(s.pass_counts.drafts_offered, None);
            assert_eq!(s.pass_counts.offloaded, Some(5));
        }

        core.settle_request(
            &st,
            false,
            "/v1/chat/completions",
            &ids,
            10,
            "stop",
            false,
            before_gen,
            None,
            None,
            1000.0,
            None,
            None,
            false,
            None,
        );
        let row = core.history.back().expect("the history keeps the request").clone();
        // No lookups: no hit rate; the offloaded share has no denominator.
        assert_eq!(row.hit_rate, None);
        assert_eq!(row.pcie_share, None);
        assert_eq!(row.ssd_share, None);
    }

    // test_pass_counts.py::test_incomplete_pcie_counts_leave_transfer_shares_unknown — a later pass
    // omitting `offloaded` keeps the file reads unknown too (the two denominators must not mix).
    #[test]
    fn incomplete_pcie_counts_leave_the_transfer_shares_unknown() {
        let (mut core, eng) = make_core(0);
        let st = fresh_status();
        let rate = rate_window();
        let ids = [1u32, 2];
        core.start_request(&st, &rate, false, 1, "/v1/chat/completions", &ids, 100, None);
        let before_gen = eng.last.lock().unwrap().as_ref().map(|s| s.last_gen);

        let mut first = counters(14, 10, 80, 100, 4, 2);
        first.windows = Some(10);
        first.decode_ms = Some(100.0);
        first.generated = Some(10);
        let first = RunState { last: first, last_gen: 1, ..Default::default() };
        *eng.last.lock().unwrap() = Some(first.clone());
        core.count_pass(&st, Some(&first), before_gen, 5);
        // The second pass reports no `offloaded`.
        let mut second = counters(8, 6, 20, 20, 0, 0);
        second.windows = Some(11);
        second.decode_ms = Some(117.0);
        second.generated = Some(11);
        second.offloaded = None;
        let second = RunState { last: second, last_gen: 2, ..Default::default() };
        *eng.last.lock().unwrap() = Some(second.clone());
        core.count_pass(&st, Some(&second), Some(1), 5);
        {
            let s = st.lock().unwrap();
            // The hit rate's group is complete; the offloaded/file-reads book is not.
            assert_eq!(s.pass_counts.hits, Some(100));
            assert_eq!(s.pass_counts.lookups, Some(120));
            assert_eq!(s.pass_counts.offloaded, None);
            assert_eq!(s.pass_counts.file_reads, None);
        }

        core.settle_request(
            &st,
            false,
            "/v1/chat/completions",
            &ids,
            10,
            "stop",
            false,
            before_gen,
            None,
            None,
            1000.0,
            None,
            None,
            false,
            None,
        );
        let row = core.history.back().expect("the history keeps the request").clone();
        assert_eq!(row.hit_rate, Some(0.833));
        assert_eq!(row.pcie_share, None);
        assert_eq!(row.ssd_share, None);
    }

    // test_pass_counts.py::test_no_new_done_never_recounts_previous — a pass whose engine `last` did
    // not rebind counts nothing.
    #[test]
    fn no_new_done_never_recounts_the_previous() {
        let (mut core, eng) = make_core(0);
        let st = fresh_status();
        let rate = rate_window();
        let ids = [1u32, 2];
        core.start_request(&st, &rate, false, 1, "/v1/chat/completions", &ids, 100, None);
        let before_gen = eng.last.lock().unwrap().as_ref().map(|s| s.last_gen);

        let mut first = counters(14, 10, 80, 100, 4, 2);
        first.windows = Some(10);
        first.decode_ms = Some(100.0);
        first.generated = Some(10);
        let first = RunState { last: first, last_gen: 1, ..Default::default() };
        *eng.last.lock().unwrap() = Some(first.clone());
        core.count_pass(&st, Some(&first), before_gen, 5);
        // Two passes whose engine `last` did not rebind (the same generation): nothing new counts.
        core.count_pass(&st, Some(&first), Some(1), 5);
        core.count_pass(&st, None, Some(1), 5);
        {
            let s = st.lock().unwrap();
            assert_eq!(s.pass_counts.drafts_offered, Some(14));
            assert_eq!(s.pass_counts.drafts_accepted, Some(10));
            // The pass token tallies reset at the start of each count_pass regardless.
            assert_eq!(s.run_tokens, 0);
            assert_eq!(s.run_windows, 0);
        }

        core.settle_request(
            &st,
            false,
            "/v1/chat/completions",
            &ids,
            10,
            "stop",
            false,
            before_gen,
            None,
            None,
            1000.0,
            None,
            None,
            false,
            None,
        );
        let row = core.history.back().expect("the history keeps the request").clone();
        assert_eq!(row.drafts_offered, Some(14));
        assert_eq!(row.drafts_accepted, Some(10));
    }

    // The parallel bookkeeping: a second running request's status is mirrored onto the service's,
    // and settling the first leaves the newest still shown.
    #[test]
    fn the_service_status_shows_the_newest_running_request() {
        let (mut core, _eng) = make_core(2);
        let st1 = fresh_status();
        let rate1 = rate_window();
        let st2 = fresh_status();
        let rate2 = rate_window();
        let ids = [1u32, 2];
        // Two requests queue, then both start.
        core.status.lock().unwrap().queued = 2;
        core.start_request(&st1, &rate1, true, 1, "/v1/chat/completions", &ids, 100, None);
        core.start_request(&st2, &rate2, true, 2, "/v1/chat/completions", &ids, 100, None);
        assert_eq!(core.status.lock().unwrap().queued, 0);
        assert_eq!(core.live_reqs.len(), 2);
        // The service's status mirrors the newest (st2): a phase change during the run is shown only
        // once the next request settles (Python mirrors at start and at settle).
        st2.lock().unwrap().phase = "answering".to_string();
        {
            let src = st2.lock().unwrap();
            let mut dst = core.status.lock().unwrap();
            let queued = dst.queued;
            *dst = src.clone();
            dst.queued = queued;
        }
        assert_eq!(core.status.lock().unwrap().phase, "answering");

        // Settle the first: the newest (st2) is still shown.
        core.settle_request(
            &st1,
            true,
            "/v1/chat/completions",
            &ids,
            5,
            "stop",
            false,
            None,
            None,
            None,
            1000.0,
            None,
            None,
            false,
            None,
        );
        assert_eq!(core.live_reqs.len(), 1);
        assert!(Arc::ptr_eq(&core.live_reqs[0].status, &st2));
        assert!(core.status.lock().unwrap().busy);

        // Settle the second: nothing runs, the service's status goes idle.
        core.settle_request(
            &st2,
            true,
            "/v1/chat/completions",
            &ids,
            5,
            "stop",
            false,
            None,
            None,
            None,
            1000.0,
            None,
            None,
            false,
            None,
        );
        assert!(core.live_reqs.is_empty());
        assert!(!core.status.lock().unwrap().busy);
    }

    // `_slot_of`: the lowest free slot, kept to its end; a sibling's slot is taken.
    #[test]
    fn the_slot_of_a_request_is_the_lowest_free_one() {
        let (mut core, _eng) = make_core(2);
        let st1 = fresh_status();
        let st2 = fresh_status();
        let rate = rate_window();
        let ids = [1u32, 2];
        core.start_request(&st1, &rate, true, 1, "/v1/chat/completions", &ids, 100, None);
        core.start_request(&st2, &rate, true, 2, "/v1/chat/completions", &ids, 100, None);
        // The first request takes slot 0; the second takes slot 1 (the first holds 0).
        assert_eq!(core.slot_of(&st1), Some(0));
        assert_eq!(core.slot_of(&st2), Some(1));
        // Kept to its end: asking again answers the same slot.
        assert_eq!(core.slot_of(&st2), Some(1));
    }

    // The waiting row leaves the queue when the request starts, and the slot map carries its
    // answer-now state until it settles.
    #[test]
    fn the_waiting_row_leaves_when_the_request_starts() {
        let (mut core, _eng) = make_core(0);
        let st = fresh_status();
        let rate = rate_window();
        let ids = [1u32, 2];
        // A request waits (the VRAM gate or the FIFO), then starts.
        core.waiting.insert(
            42,
            WaitingRow { api: "openai".to_string(), model: "m".to_string(), prompt_tokens: 2, started: now(), live: None },
        );
        core.start_request(&st, &rate, false, 42, "/v1/chat/completions", &ids, 100, None);
        assert!(!core.waiting.contains_key(&42));
        // The slot map carries the request's (absent) answer-now state until it settles.
        assert_eq!(core.slot_requests.len(), 1);
        core.settle_request(
            &st,
            false,
            "/v1/chat/completions",
            &ids,
            5,
            "stop",
            false,
            None,
            None,
            None,
            1000.0,
            None,
            None,
            false,
            None,
        );
        assert!(core.slot_requests.is_empty());
    }

    // The totals and the finished-request count move with the request; the first run's reuse and read
    // time win over a later pass's.
    #[test]
    fn the_totals_and_the_finished_count_move_with_the_request() {
        let (mut core, eng) = make_core(0);
        let st = fresh_status();
        let rate = rate_window();
        let ids = [1u32, 2, 3];
        core.start_request(&st, &rate, false, 1, "/v1/chat/completions", &ids, 100, None);
        let mut first = counters(14, 10, 80, 100, 4, 2);
        first.windows = Some(10);
        first.reused = Some(9); // the engine reports a reused prefix; the first run's figure wins
        first.decode_ms = Some(100.0);
        first.generated = Some(10);
        let first = RunState { last: first, last_gen: 1, ..Default::default() };
        *eng.last.lock().unwrap() = Some(first.clone());
        core.count_pass(&st, Some(&first), None, 3);
        core.settle_request(
            &st,
            false,
            "/v1/chat/completions",
            &ids,
            10,
            "stop",
            false,
            None,
            Some(2),
            Some(23.0),
            1000.0,
            None,
            None,
            false,
            None,
        );
        assert_eq!(core.requests_done, 1);
        // prompt = seen (3, no cancel), reused = 2 (the first run's, not the engine's 9), written = 10,
        // prompt_ms = 23, decode_ms = 100.
        assert_eq!(core.totals.get("prompt").unwrap().as_i64(), Some(3));
        assert_eq!(core.totals.get("reused").unwrap().as_i64(), Some(2));
        assert_eq!(core.totals.get("written").unwrap().as_i64(), Some(10));
        assert_eq!(core.totals.get("prompt_ms").unwrap().as_f64(), Some(23.0));
        assert_eq!(core.totals.get("decode_ms").unwrap().as_f64(), Some(100.0));
        assert!(core.last_request_at.is_some());
    }

    // The staged ServiceCore the finish methods run on carries its configuration.
    #[test]
    fn the_staged_service_carries_its_configuration() {
        let (core, _eng) = make_core(0);
        assert!(matches!(core.answer_room, AnswerRoom::Auto));
        assert_eq!(core.model, "m");
        assert!(core.request_ctx.model.is_none());
    }
}