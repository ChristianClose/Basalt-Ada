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
#[path = "../test/test_service_finish.rs"]
mod tests;
