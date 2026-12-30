#[allow(unused_imports)]
use super::*;

// ---- the pool's KV cells ----

/// One engine's KV cell: the tokens its pool holds and its capacity, as `kv_cells` reports it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KvCell {
    /// The tokens in use.
    pub used_tokens: i64,
    /// The pool's capacity, when the engine states one.
    pub capacity_tokens: Option<i64>,
}

/// A pool's KV cells: [`pool_kv`]'s answer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KvPool {
    /// The replicas' summed tokens in use.
    pub used_tokens: i64,
    /// The summed capacity, and only when every replica states one.
    pub capacity_tokens: Option<i64>,
}

/// `pool_kv` in `serve/service_status.py`: a pool's KV cells — its replicas' summed (each its own
/// engine and cards); a capacity only when every replica states one.
pub fn pool_kv(kvs: &[KvCell]) -> KvPool {
    let used: i64 = kvs.iter().map(|k| k.used_tokens).sum();
    let capacity = if kvs.is_empty() {
        // Python's `caps and None not in caps`: an empty list is falsy, so no capacity.
        None
    } else if kvs.iter().all(|k| k.capacity_tokens.is_some()) {
        Some(kvs.iter().map(|k| k.capacity_tokens.unwrap_or(0)).sum())
    } else {
        None
    };
    KvPool { used_tokens: used, capacity_tokens: capacity }
}

// ---- the live token rate ----

/// A live request's status: what [`rate_of`] reads of it.
#[derive(Debug, Clone, Copy, Default)]
pub struct LiveStatus {
    /// Whether a request is running.
    pub busy: bool,
    /// When the first token arrived, when it did.
    pub first_token: Option<f64>,
    /// The tokens generated.
    pub generated: i64,
}

/// `ServiceStatus._rate_of` in `serve/service_status.py`: tok/s over the last [`RATE_WINDOW_S`],
/// the window's newest and oldest samples when they span at least [`RATE_MIN_SPAN_S`](crate::service_core::RATE_MIN_SPAN_S);
/// else the mean since the first token with the span floored. `now`: the clock the window is read at.
pub fn rate_of(status: &LiveStatus, samples: &[(f64, i64)], now: f64) -> f64 {
    if !status.busy || status.first_token.is_none() {
        return 0.0;
    }
    let first_token = status.first_token.unwrap_or(now);
    // Python's `newest and oldest`: the window's last sample, and the first one inside it.
    let newest = samples.last();
    let oldest = samples.iter().find(|(at, _)| now - *at <= RATE_WINDOW_S);
    if let (Some(&(newest_at, newest_generated)), Some(&(oldest_at, oldest_generated))) =
        (newest, oldest)
    {
        let span = newest_at - oldest_at;
        if span >= RATE_MIN_SPAN_S {
            return (((newest_generated - oldest_generated) as f64) / span).max(0.0);
        }
    }
    (status.generated as f64) / RATE_MIN_SPAN_S.max(now - first_token)
}

// ---- the best requests ----

/// A finished request's row in the history, as [`BestBook::note_best`] reads it.
#[derive(Debug, Clone)]
pub struct BestRow {
    /// The request's id (`r_0001` and so on).
    pub id: String,
    /// When it started.
    pub time: f64,
    /// Its output tokens.
    pub output_tokens: i64,
    /// Its decode rate, when the engine gave one.
    pub decode_tok_s: Option<f64>,
    /// Its prompt tokens.
    pub prompt_tokens: i64,
    /// The cached prefix of them, when the engine reported one.
    pub reused: Option<i64>,
    /// The prompt's read time in ms, when the engine gave one.
    pub prompt_ms: Option<f64>,
}

/// One best record: a rate and the request that made it. A decode record carries `output_tokens`,
/// a prefill record `read_tokens`; the other is `None`.
#[derive(Debug, Clone, PartialEq)]
pub struct BestRecord {
    /// The rate, tok/s.
    pub tok_s: f64,
    /// The request's id.
    pub id: String,
    /// When the request started.
    pub time: f64,
    /// Its output tokens (a decode record).
    pub output_tokens: Option<i64>,
    /// Its newly read prompt tokens (a prefill record).
    pub read_tokens: Option<i64>,
}

/// `_note_best`/`_drop_stale_best` in `serve/service_status.py`: the fastest whole request of this
/// engine, "decode" and "prefill". A best is a fact about the engine that produced it: a restarted
/// engine (another model, other flags, a crash) starts its own.
#[derive(Debug, Clone)]
pub struct BestBook {
    /// The best records, "decode" and "prefill".
    pub best: IndexMap<String, BestRecord>,
    /// The engine process the figures came from (`Service._best_gen`).
    pub best_gen: i64,
}

impl BestBook {
    /// A new book: no records, the engine generation `gen`.
    pub fn new(best_gen: i64) -> Self {
        Self { best: IndexMap::new(), best_gen }
    }

    /// `_drop_stale_best`: a best belongs to the engine that made it. Call with the engine's
    /// current generation; another one clears the records.
    pub fn drop_stale_best(&mut self, engine_gen: i64) {
        if engine_gen != self.best_gen {
            self.best_gen = engine_gen;
            self.best = IndexMap::new();
        }
    }

    /// `_note_best`: keep finished request `r` as the best decode or prefill when it is the fastest
    /// big enough one. A best counts only when big enough that fixed costs do not decide it
    /// ([`BEST_MIN_OUT`](crate::service_core::BEST_MIN_OUT) output tokens,
    /// [`BEST_MIN_READ`](crate::service_core::BEST_MIN_READ) newly read prompt tokens), and a prompt
    /// read faster than [`BEST_MAX_READ_TOK_S`](crate::service_core::BEST_MAX_READ_TOK_S) pairs the
    /// wrong token count with the wrong time, so it is not a record either.
    pub fn note_best(&mut self, engine_gen: i64, r: &BestRow) {
        self.drop_stale_best(engine_gen);
        let current_decode = self.best.get("decode").map(|rec| rec.tok_s).unwrap_or(0.0);
        // Python's `r["output_tokens"] or 0` and `r["decode_tok_s"] and ...`: a missing or zero
        // figure is falsy, so it records nothing.
        if r.output_tokens >= BEST_MIN_OUT
            && r.decode_tok_s.is_some_and(|tok_s| tok_s != 0.0)
            && r.decode_tok_s.unwrap_or(0.0) > current_decode
        {
            self.best.insert(
                "decode".to_string(),
                BestRecord {
                    tok_s: r.decode_tok_s.unwrap_or(0.0),
                    id: r.id.clone(),
                    time: r.time,
                    output_tokens: Some(r.output_tokens),
                    read_tokens: None,
                },
            );
        }
        // experts read over PCIe or computed elsewhere are not in the hit rate's lookups
        let read = r.prompt_tokens.saturating_sub(r.reused.unwrap_or(0));
        if read >= BEST_MIN_READ && r.prompt_ms.is_some_and(|ms| ms != 0.0) {
            let rate = py_round(read as f64 / (r.prompt_ms.unwrap_or(0.0) / 1000.0), 1);
            let current_prefill = self.best.get("prefill").map(|rec| rec.tok_s).unwrap_or(0.0);
            if rate <= BEST_MAX_READ_TOK_S && rate > current_prefill {
                self.best.insert(
                    "prefill".to_string(),
                    BestRecord {
                        tok_s: rate,
                        id: r.id.clone(),
                        time: r.time,
                        output_tokens: None,
                        read_tokens: Some(read),
                    },
                );
            }
        }
    }
}

// ---- the request slots and the scheduler ----

/// The request slots of [`slot_stats`]'s answer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlotStats {
    /// How many slots exist.
    pub total: i64,
    /// How many requests run in them.
    pub active: i64,
    /// How many wait for one.
    pub queue_depth: i64,
}

/// `slot_stats` in `serve/service_status.py`: request slots — how many exist, how many requests run
/// in them, and how many wait for one. `total`: the engine's slot count; `running`: the requests
/// running (its live requests, or one while the single stream is busy); `queued`: the requests
/// waiting for admission; `waiting`: the engine's own queue depth.
pub fn slot_stats(total: i64, running: i64, queued: i64, waiting: i64) -> SlotStats {
    SlotStats {
        total: total.max(1),
        active: (running - waiting).clamp(0, total.max(1)),
        queue_depth: queued + waiting,
    }
}

/// The scheduler's figures of [`scheduler`]'s answer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scheduler {
    /// The requests that run.
    pub running: i64,
    /// The requests that wait for admission.
    pub queued: i64,
    /// The requests sitting preempted (their cells in RAM until the KV pool has room).
    pub preempted: i64,
    /// How many times a request was preempted.
    pub preemptions: i64,
}

/// `scheduler` in `serve/service_status.py`: the requests that run, wait for admission and sit
/// preempted. `active`/`queued`: [`slot_stats`]'s answer; `preempted`/`preemptions`: the engine's
/// own figures.
pub fn scheduler(active: i64, queued: i64, preempted: i64, preemptions: i64) -> Scheduler {
    Scheduler {
        running: (active - preempted).max(0),
        queued,
        preempted,
        preemptions,
    }
}

// ---- the stateful half: the reports on the ServiceCore state ----

/// The `prompt_progress` figures of one request: what a streamed chunk's `prompt_progress` carries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PromptProgressView {
    /// The prompt's token count.
    pub total: i64,
    /// The cached prefix of it.
    pub cache: i64,
    /// The tokens read so far, the cached prefix counted too.
    pub processed: i64,
    /// The read time in ms.
    pub time_ms: i64,
}

/// `ServiceStatus.prompt_progress` in `serve/service_status.py`: llama.cpp's `prompt_progress` for
/// the request this thread runs — {total, cache, processed, time_ms}; `None` before the engine has
/// said anything of the read (or when it has no such figures). `state`: the engine's thread-local
/// progress ([`PromptProgress::prompt_progress`](crate::engine_stats::PromptProgress::prompt_progress));
/// `n_prompt` stands in for the total when only the cache is known.
pub fn prompt_progress_view(state: &ProgressState, n_prompt: Option<i64>) -> Option<PromptProgressView> {
    // Python's `not isinstance(s, dict) or not s`: no PP/PL/RESUME line has filled the state.
    let said_anything = state.read.is_some()
        || state.total.is_some()
        || state.ms.is_some()
        || state.cache.is_some()
        || state.prompt.is_some()
        || state.cap.is_some();
    if !said_anything {
        return None;
    }
    // Python's `total = s.get("total") if s.get("total") is not None else n_prompt`, then `if total
    // is None: return None`: an unstated total stands in the request's own prompt count.
    let total = match state.total {
        Some(total) => total,
        None => n_prompt?,
    };
    // Python's `int(s.get("cache") or 0)`: an absent cache is 0.
    let cache = state.cache.unwrap_or(0).min(total);
    // Python's `min(max(int(s["read"]), cache), total) if s.get("read") is not None else cache`.
    let processed = match state.read {
        Some(read) => read.max(cache).min(total),
        None => cache,
    };
    Some(PromptProgressView {
        total,
        cache,
        processed,
        // Python's `int(s.get("ms") or 0)`: truncates toward zero, as the cast does.
        time_ms: state.ms.unwrap_or(0.0) as i64,
    })
}

impl<T: CoreTokenizer + ControlSource + DetokSource> ServiceCore<T> {
}
