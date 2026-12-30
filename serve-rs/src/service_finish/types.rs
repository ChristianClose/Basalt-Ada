#[allow(unused_imports)]
use super::*;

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
    pub(super) counted: bool,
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
    pub(super) fn known(&self, value: Option<i64>) -> bool {
        if self.counted {
            value.is_some()
        } else {
            true
        }
    }

    /// `totals.get(key, 0)`: absent (before the first pass) reads as `0`; a written counter is its
    /// value (which `known` has just established is not `None` when the group is complete).
    pub(super) fn current(&self, value: Option<i64>) -> i64 {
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
    pub(super) fn to_best_row(&self) -> BestRow {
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
pub(super) fn add_total_int(totals: &mut Map<String, Value>, key: &str, add: i64) {
    let cur = totals.get(key).and_then(|v| v.as_i64()).unwrap_or(0);
    totals.insert(key.to_string(), json!(cur + add));
}

/// `totals[key] += add` for a millisecond counter.
pub(super) fn add_total_f64(totals: &mut Map<String, Value>, key: &str, add: f64) {
    let cur = totals.get(key).and_then(|v| v.as_f64()).unwrap_or(0.0);
    totals.insert(key.to_string(), json!(cur + add));
}
