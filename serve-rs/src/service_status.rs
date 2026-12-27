//! What the service reports: rates, slots and the best requests — the PURE half of
//! `serve/service_status.py`.
//!
//! The pure functions and bookkeeping:
//! * [`pool_kv`] — a pool's KV cells: its replicas' summed (each its own engine and cards); a
//!   capacity only when every replica states one;
//! * [`rate_of`] (`ServiceStatus._rate_of`) — the live tok/s: the windowed rate over the last
//!   [`RATE_WINDOW_S`](crate::service_core::RATE_WINDOW_S), or the mean since the first token with
//!   the span floored;
//! * [`BestBook`] (`_note_best` / `_drop_stale_best`) — the fastest big-enough decode and prefill
//!   of the engine that produced them: a restarted engine starts its own;
//! * [`slot_stats`] / [`scheduler`] — the request-slot and scheduler arithmetic of the status body.
//!
//! The `ServiceStatus` class's stateful half lands here on the [`ServiceCore`] state:
//! * [`ServiceCore::tok_s`] (`_tok_s`) — tok/s over the last window, summed over the parallel
//!   requests; the service's own status when nothing runs in parallel;
//! * [`ServiceCore::tok_s_mean`] (`_tok_s_mean`) — the mean since the first token;
//! * [`ServiceCore::prefill_tok_s_mean`] (`_prefill_tok_s_mean`) — the engine's mean while a request
//!   is still reading its prompt, 0.0 once every running request has its first token;
//! * [`ServiceCore::slot_stats`] (`slot_stats`) — the request slots, the engine-side figures through
//!   [`EngineFacts`](crate::service_core::EngineFacts);
//! * [`ServiceCore::prompt_progress`] + [`prompt_progress_view`] (`prompt_progress`) — llama.cpp's
//!   `prompt_progress` figures for the request this thread runs.
//!
//! REMAINS: nothing in the status port — `slot_table`/`kv_cells`/`telemetry_extra`/`metrics`/
//! `prom_snapshot`/`v1_status`/`vram_state`/`status_body` land here over the [`ServiceCore`] state
//! and the widened [`EngineFacts`](crate::service_core::EngineFacts) seam. The telemetry sampler
//! itself is p6-util's; [`ServiceCore::metrics`] and [`ServiceCore::v1_status`] take it as an
//! `Option<&Telemetry>` parameter (the router owns it — Python mirrors it onto every service), and
//! the `_vram_worker` that writes `vram_applied`/`vram_error` is `service_load`'s REMAINS.
//!
//! Python's tests are the authority; the mirrors:
//! - `test_kv_metrics.py::test_a_pools_kv_cells_sum_and_need_every_capacity` -> [`pool_kv`]
//! - `test_metrics.py::LiveRate::test_window_at_high_speed` -> [`rate_of`]
//! - `test_metrics.py::test_best_keeps_the_fastest_big_enough_request` +
//!   `test_best_belongs_to_the_engine_that_made_it` -> [`BestBook`]
//! - `test_metrics.py::test_prefill_tok_s_mean_drops_to_zero_when_live_req_starts_decoding` ->
//!   [`ServiceCore::prefill_tok_s_mean`]
//! - `test_prompt_progress.py::PromptProgress` (the figures) -> [`prompt_progress_view`]
//! - `test_console_lines.py::Served::test_slots_and_metrics_carry_the_fields` +
//!   `test_a_running_slot_shows_its_start_path_and_read_time` +
//!   `test_a_running_request_shows_only_its_own_drafts` -> [`ServiceCore::slot_table`]
//! - `test_console_page.py`'s slot-row key set + `test_metrics.py::Http::test_the_contract` ->
//!   [`ServiceCore::metrics`]
//! - `test_metrics.py::Http::test_the_expert_total_is_reported_with_or_without_spill` +
//!   `test_the_context_stays_through_a_restart` -> [`ServiceCore::metrics`]
//! - `test_metrics.py::Http::test_requests_have_an_id_and_the_path` +
//!   `test_only_the_newest_are_listed` -> [`HistoryRow::to_json`](crate::service_finish::HistoryRow::to_json)
//!   + [`ServiceCore::metrics`]
//! - `test_kv_metrics.py::Server::test_kv_cells_of_a_running_request` -> [`ServiceCore::kv_cells`]
//! - `test_live_usage.py::test_v1_status` + `test_v1_status_needs_no_history` +
//!   `test_v1_status_elastic_kv_ceiling` -> [`ServiceCore::v1_status`]
//! - `test_status_endpoint.py::Status::test_idle_shows_no_phase` +
//!   `test_the_rate_stays_while_the_newest_reads` -> [`ServiceCore::status_body`]
//! - `test_prometheus.py`'s snapshot keys -> [`ServiceCore::prom_snapshot`]
//!
//! Deviations from Python, all documented at the site:
//! - Python's status is a dict; the live status is the [`LiveStatus`] struct and the rate samples a
//!   `[(f64, i64)]` slice (the `collections.deque`'s contents).
//! - `slot_stats` and `scheduler` take their engine-side figures (slot total, running, queued,
//!   waiting; preempted, preemptions) as arguments: the `getattr`/`queue_depth()` half stays with
//!   the caller, which has the engine.
//! - The clock is a parameter (`now: f64`) where Python reads `time.time()` inside the method, as
//!   [`rate_of`] already does: the window is read at a stated moment.
#![allow(dead_code)] // staged module: the Service that consumes these is not ported yet.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex};

use indexmap::IndexMap;
use serde_json::{json, Map, Value};

use crate::engine_console::{engine_facts, fact_int, hardware_view};

use crate::engine_slots::SlotView;
use crate::engine_stats::ProgressState;
use crate::live::request_fields;
use crate::prometheus::{HistSnap, PromSnapshot};
use crate::service_core::{
    py_round, spill_of, CoreTokenizer, ServiceCore, BEST_MAX_READ_TOK_S, BEST_MIN_OUT, BEST_MIN_READ,
    RATE_MIN_SPAN_S, RATE_WINDOW_S, REQUESTS_SHOWN,
};
use crate::service_finish::{now, RequestStatus};
use crate::service_run::timings_value;
use crate::telemetry::Telemetry;
use crate::text::{ControlSource, DetokSource};
use crate::totals::totals_with_cost;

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
    /// `_tok_s` in `serve/service_status.py`: tok/s over the last [`RATE_WINDOW_S`], summed over the
    /// parallel requests; 0.0 when idle. `now`: the clock the window is read at (Python's
    /// `time.time()`).
    pub fn tok_s(&self, now: f64) -> f64 {
        // Python's first snapshot: every running request's status and rate window.
        let many: Vec<(LiveStatus, Vec<(f64, i64)>)> = {
            let _guard = self.status_lock.lock().unwrap();
            self.live_reqs
                .iter()
                .map(|e| {
                    let st = e.status.lock().unwrap();
                    let rt = e.rate.lock().unwrap();
                    (
                        LiveStatus { busy: st.busy, first_token: st.first_token, generated: st.generated },
                        rt.iter().copied().collect(),
                    )
                })
                .collect()
        };
        if !many.is_empty() {
            return many.iter().map(|(st, rt)| rate_of(st, rt, now)).sum();
        }
        // Nothing runs in parallel: the service's own status and rate window.
        let (s, rate) = {
            let _guard = self.status_lock.lock().unwrap();
            let st = self.status.lock().unwrap();
            let rt = self.rate.lock().unwrap();
            (
                LiveStatus { busy: st.busy, first_token: st.first_token, generated: st.generated },
                rt.iter().copied().collect::<Vec<_>>(),
            )
        };
        rate_of(&s, &rate, now)
    }

    /// `_tok_s_mean` in `serve/service_status.py`: the mean tok/s since the first token, summed over
    /// the running requests (the service's own status when nothing runs in parallel). `now`: the
    /// clock the mean is taken at.
    pub fn tok_s_mean(&self, now: f64) -> f64 {
        let many = {
            let _guard = self.status_lock.lock().unwrap();
            if self.live_reqs.is_empty() {
                vec![self.status.lock().unwrap().clone()]
            } else {
                self.live_reqs.iter().map(|e| e.status.lock().unwrap().clone()).collect::<Vec<_>>()
            }
        };
        // Python's `s["generated"] / max(1e-6, time.time() - s["first_token"])` over the busy
        // requests with a first token; a request still reading contributes nothing.
        many.iter()
            .filter(|s| s.busy && s.first_token.is_some())
            .map(|s| (s.generated as f64) / (now - s.first_token.unwrap_or(now)).max(1e-6))
            .sum()
    }

    /// `_prefill_tok_s_mean` in `serve/service_status.py`: the engine-reported mean over newly read
    /// tokens, excluding the cached prefix, while a request is still reading its prompt; 0.0 once
    /// every running request has its first token. `None` when the engine has not stated one.
    pub fn prefill_tok_s_mean(&self) -> Option<f64> {
        let reading = {
            let _guard = self.status_lock.lock().unwrap();
            let many = if self.live_reqs.is_empty() {
                vec![self.status.lock().unwrap().clone()]
            } else {
                self.live_reqs.iter().map(|e| e.status.lock().unwrap().clone()).collect::<Vec<_>>()
            };
            many.iter().any(|s| s.busy && s.first_token.is_none())
        };
        if reading {
            self.engine.prefill_tok_s_mean()
        } else {
            Some(0.0)
        }
    }

    /// `slot_stats` in `serve/service_status.py`: request slots — how many exist, how many requests
    /// run in them, and how many wait for one. The engine-side figures (its slot count and its own
    /// admission queue) come through [`EngineFacts`](crate::service_core::EngineFacts); the
    /// arithmetic is [`slot_stats`]'s.
    pub fn slot_stats(&self) -> SlotStats {
        // Python's `int(getattr(self.engine, "batch", 0) or 0)`: a zero-slot engine still shows one.
        let total = self.engine.batch() as i64;
        let (running, queued) = {
            let _guard = self.status_lock.lock().unwrap();
            // Python's `len(self.live_reqs) if total else int(bool(self.status.get("busy")))`.
            let running = if total != 0 {
                self.live_reqs.len() as i64
            } else {
                i64::from(self.status.lock().unwrap().busy)
            };
            (running, self.status.lock().unwrap().queued)
        };
        // Python's `waiting = depth() if total and depth else 0`: the engine's own queue counts only
        // when it has slots and the figure.
        let waiting = if total != 0 { self.engine.queue_depth().unwrap_or(0) } else { 0 };
        slot_stats(total, running, queued, waiting)
    }

    /// `prompt_progress` in `serve/service_status.py`: llama.cpp's `prompt_progress` for the request
    /// this thread runs; `None` before the engine has said anything of the read (or when it has no
    /// such figures). `n_prompt` stands in for the total when only the cache is known.
    pub fn prompt_progress(&self, n_prompt: Option<i64>) -> Option<PromptProgressView> {
        // Python's `getattr(self.engine, "prompt_progress", None)`: the engine has no such callable.
        let state = self.engine.prompt_progress()?;
        prompt_progress_view(&state, n_prompt)
    }

    /// `run_state` in `serve/service_status.py`: what the model does now — its state and, while
    /// busy, the newest request's tokens and time and the model's rate. `now`: the clock the
    /// elapsed time and the rate window are read at (Python reads `time.time()` inside the method).
    pub fn run_state(&self, now: f64) -> Value {
        // Python's first snapshot, under the status lock: the service's own status, replaced by the
        // newest live request's status when requests run in parallel — the merge `{**s, **live}` of
        // one shape over the other reads as the live one. `decoding` is true while any live request
        // has its first token, so a reply generating in one slot reads as generating even though the
        // newest request still waits or reads its prompt.
        let (status, decoding) = {
            let _guard = self.status_lock.lock().unwrap();
            let decoding = self
                .live_reqs
                .iter()
                .any(|entry| entry.status.lock().unwrap().first_token.is_some());
            let status = match self.live_reqs.last() {
                Some(entry) => entry.status.lock().unwrap().clone(),
                None => self.status.lock().unwrap().clone(),
            };
            (status, decoding)
        };
        let busy = status.busy;
        // The state machine, read off the lock as Python reads `self.loading`, `loaded()` and the
        // engine's `asleep` outside its condition: a load in progress outranks everything, a busy
        // request with no first token and nothing decoding is reading, any other busy request is
        // generating, then an engine that is down or asleep, else idle.
        let state = if self.loading {
            "loading"
        } else if busy && status.first_token.is_none() && !decoding {
            "reading"
        } else if busy {
            "generating"
        } else if !self.loaded() {
            "unloaded"
        } else if self.engine.asleep() {
            "asleep"
        } else {
            "idle"
        };
        // Python's `s.get(...) if busy else None`: the request's figures read only while it runs,
        // and `elapsed_s` only once it has started (a zero `started` is Python's falsy).
        json!({
            "state": state,
            "prompt_tokens": if busy { json!(status.prompt_tokens) } else { Value::Null },
            "generated": if busy { json!(status.generated) } else { Value::Null },
            "elapsed_s": if busy && status.started != 0.0 {
                json!(py_round(now - status.started, 1))
            } else {
                Value::Null
            },
            "tok_s": if state == "generating" {
                json!(py_round(self.tok_s(now), 1))
            } else {
                Value::Null
            },
            "phase": if busy { json!(status.phase) } else { Value::Null },
            "prefill_tok_s_mean": if busy {
                self.engine.prefill_tok_s_mean().map_or(Value::Null, |mean| json!(mean))
            } else {
                Value::Null
            },
        })
    }

    /// `scheduler` in `serve/service_status.py`: the requests that run, wait for admission and sit
    /// preempted (their cells in RAM until the KV pool has room). The engine's own figures come
    /// through [`EngineFacts`](crate::service_core::EngineFacts); the arithmetic is [`scheduler`]'s.
    pub fn scheduler(&self) -> Scheduler {
        // Python's `info = getattr(self.engine, "info", {}) or {}`.
        let info = self.engine.info().unwrap_or_default();
        let base = self.slot_stats();
        // Python's `int(info.get("preempted") or 0)` / `int(info.get("preemptions") or 0)`.
        let preempted = fact_int(&info, "preempted");
        let preemptions = fact_int(&info, "preemptions");
        scheduler(base.active, base.queue_depth, preempted, preemptions)
    }

    /// `slot_table` in `serve/service_status.py`: per-slot rows and the waiting requests. Row N is
    /// the engine's slot N when the engine says which request runs where (an idle row then shows
    /// what its slot holds for the next turn); otherwise the oldest running requests take the rows,
    /// each keeping its row until it ends. The rest of the live requests wait for admission.
    /// `now`: the clock the waited times are read at (Python reads `time.time()` inside the method).
    pub fn slot_table(&self, now: f64) -> (Vec<Value>, Vec<Value>) {
        let base = self.slot_stats();
        let total = base.total;
        let active = base.active;
        // Python's `_engine_slots`: the engine's own slot view when it carries one row per slot,
        // else none (`slot_view` is the EngineFacts seam's `getattr(engine, "slot_view", None)`).
        let view: Option<Vec<SlotView>> = self.engine.slot_view().filter(|v| v.len() as i64 == total);
        // Python's `owners = {v["owner"]: b for b, v in enumerate(view or []) if v["owner"] is not None}`.
        let mut owners: HashMap<u64, usize> = HashMap::new();
        if let Some(view) = &view {
            for (b, row) in view.iter().enumerate() {
                if let Some(owner) = row.owner {
                    owners.insert(owner, b);
                }
            }
        }
        // ---- the status lock: the live snapshot, the slot assignment, the queue and the last holds
        // One live entry: its status handle (the slot assignment writes back, as Python's
        // `st["slot"] = ...` mutates the shared status dict), its rate window and its address in
        // `slot_requests` (Python keys that dict by `id(st)`).
        let (by_slot, queue, last) = {
            let _guard = self.status_lock.lock().unwrap();
            let mut entries: Vec<(Arc<Mutex<RequestStatus>>, Arc<Mutex<VecDeque<(f64, i64)>>>, usize)> =
                if !self.live_reqs.is_empty() {
                    self.live_reqs
                        .iter()
                        .map(|entry| {
                            (
                                entry.status.clone(),
                                entry.rate.clone(),
                                Arc::as_ptr(&entry.status) as usize,
                            )
                        })
                        .collect()
                } else if self.status.lock().unwrap().busy {
                    // Python's serial path: the service's own status and rate window.
                    vec![(
                        self.status.clone(),
                        self.rate.clone(),
                        Arc::as_ptr(&self.status) as usize,
                    )]
                } else {
                    Vec::new()
                };
            // Python's `live.sort(key=lambda st: st.get("started") or 0)`: oldest first, stable.
            entries.sort_by(|a, b| {
                let sa = a.0.lock().unwrap().started;
                let sb = b.0.lock().unwrap().started;
                sa.partial_cmp(&sb).unwrap_or(Ordering::Equal)
            });
            // Python's owners split: a request in no slot waits for one; the rest keep their slots.
            let (running, waiting): (
                Vec<(Arc<Mutex<RequestStatus>>, Arc<Mutex<VecDeque<(f64, i64)>>>, usize)>,
                Vec<(Arc<Mutex<RequestStatus>>, Arc<Mutex<VecDeque<(f64, i64)>>>, usize)>,
            ) = if !owners.is_empty() {
                let mut run = Vec::new();
                let mut wait = Vec::new();
                for entry in entries {
                    if owners.contains_key(&entry.0.lock().unwrap().thread) {
                        run.push(entry);
                    } else {
                        wait.push(entry);
                    }
                }
                // Python's `st["slot"] = owners[st["thread"]]` on the shared status dicts.
                for entry in &run {
                    let thread = entry.0.lock().unwrap().thread;
                    let slot = owners.get(&thread).copied();
                    entry.0.lock().unwrap().slot = slot;
                }
                (run, wait)
            } else {
                let cut = (active.max(0) as usize).min(entries.len());
                (entries.drain(..cut).collect(), entries)
            };
            // Python's `taken` and the free-slot assignment; `st["slot"] = next(free, None)`.
            let mut taken: HashSet<usize> = HashSet::new();
            for entry in &running {
                if let Some(slot) = entry.0.lock().unwrap().slot {
                    if (slot as i64) < total {
                        taken.insert(slot);
                    }
                }
            }
            for entry in &running {
                let needs = {
                    let slot = entry.0.lock().unwrap().slot;
                    slot.is_none() || (slot.unwrap() as i64) >= total
                };
                if needs {
                    let next_free = (0..total.max(0) as usize).find(|i| !taken.contains(i));
                    entry.0.lock().unwrap().slot = next_free;
                    if let Some(i) = next_free {
                        taken.insert(i);
                    }
                }
            }
            // by_slot: slot -> (the status, its rate window, the request's live fields), in the
            // running order. A repeated slot key overwrites the value and keeps the position, as
            // Python's dict comprehension does (an exhausted `next(...)` hands out `None` twice).
            let mut by_slot: IndexMap<Option<usize>, (RequestStatus, Vec<(f64, i64)>, Value)> =
                IndexMap::new();
            for entry in &running {
                let status = entry.0.lock().unwrap().clone();
                let rate = entry.1.lock().unwrap().iter().copied().collect();
                let live_req = self
                    .slot_requests
                    .iter()
                    .find(|(addr, _)| *addr == entry.2)
                    .and_then(|(_, req)| req.clone());
                by_slot.insert(status.slot, (status, rate, request_fields(live_req.as_deref())));
            }
            // The queue: the waiting live statuses, then the admission-waiting rows by arrival.
            let mut queue: Vec<Value> = Vec::new();
            let mut push_queue = |status: &RequestStatus, live_req: Option<&crate::live::LiveRequest>| {
                // Python's `request_fields(self.slot_requests.get(id(st)) or st.get("live"))`: a
                // live status is always in slot_requests; the `st.get("live")` fallback stands for
                // the admission-waiting rows, whose `live` the Rust [`WaitingRow`] carries.
                let mut row = Map::new();
                row.insert("api".to_string(), json!(status.api));
                row.insert("model".to_string(), json!(status.model));
                row.insert("prompt_tokens".to_string(), json!(status.prompt_tokens));
                if let Some(fields) = request_fields(live_req).as_object() {
                    for (key, value) in fields {
                        row.insert(key.clone(), value.clone());
                    }
                }
                // Python's `round(now - (st.get("started") or now), 1)`: a zero start reads as now.
                let started = if status.started != 0.0 { status.started } else { now };
                row.insert("waited_s".to_string(), json!(py_round(now - started, 1)));
                queue.push(Value::Object(row));
            };
            for entry in &waiting {
                let status = entry.0.lock().unwrap().clone();
                let live_req = self
                    .slot_requests
                    .iter()
                    .find(|(addr, _)| *addr == entry.2)
                    .and_then(|(_, req)| req.clone());
                push_queue(&status, live_req.as_deref());
            }
            let mut waiting_rows: Vec<crate::service_finish::WaitingRow> =
                self.waiting.values().cloned().collect();
            // Python's `sorted(self.waiting.values(), key=lambda w: w["started"])`.
            waiting_rows.sort_by(|a, b| a.started.partial_cmp(&b.started).unwrap_or(Ordering::Equal));
            for row in &waiting_rows {
                let status = RequestStatus {
                    api: row.api.clone(),
                    model: row.model.clone(),
                    prompt_tokens: row.prompt_tokens,
                    started: row.started,
                    ..RequestStatus::default()
                };
                push_queue(&status, row.live.as_deref());
            }
            // Python's `last = {k: dict(v) for k, v in self.slot_last.items()}`.
            let last = self.slot_last.clone();
            (by_slot, queue, last)
        };
        // ---- outside the lock: the engine's figures ----
        // Python's `reading`: the slots whose request has no first token yet, in by_slot order.
        let reading: Vec<Option<usize>> = by_slot
            .iter()
            .filter(|(_, (status, _, _))| status.first_token.is_none())
            .map(|(slot, _)| *slot)
            .collect();
        // Python's `pre = str((info or {}).get("preempted_slots") or "")` and the digit split.
        let info = self.engine.info().unwrap_or_default();
        let pre = match info.get("preempted_slots") {
            None | Some(Value::Null) => String::new(),
            Some(Value::String(word)) => word.clone(),
            // Python's `str(...)` of a non-string figure; a JSON scalar renders as its str reads.
            Some(other) => other.to_string(),
        };
        // Python's `{int(x) for x in pre.split(",") if x.strip().isdigit()}`. `is_ascii_digit`
        // narrows Python's Unicode `isdigit`; an engine's INFO word carries ASCII digits.
        let preempted: HashSet<usize> = pre
            .split(',')
            .filter_map(|word| {
                let trimmed = word.trim();
                if !trimmed.is_empty() && trimmed.chars().all(|c| c.is_ascii_digit()) {
                    trimmed.parse().ok()
                } else {
                    None
                }
            })
            .collect();
        // Python's `progress = getattr(self.engine, "progress", None)`.
        let progress = self.engine.progress();
        // Python's `console = getattr(self.engine, "console", None)`.
        let console = self.engine.console();
        // Python's second status-lock read: each slot's last request's start, for an idle slot's
        // console figures. A row states its pool GPU only when the service shares one; the None
        // key stands for a service without one, as Python's `r.get("gpu") == self.pool_gpu` does.
        let mut last_start: HashMap<usize, f64> = HashMap::new();
        {
            let _guard = self.status_lock.lock().unwrap();
            for row in self.history.iter() {
                if let Some(slot) = row.slot {
                    if row.gpu == self.pool_gpu {
                        last_start.insert(slot, row.time);
                    }
                }
            }
        }
        // Python's `drafts`: one snapshot per call — the callable, or the `slot_drafts` attribute
        // the production impl falls back to — states one dict generation.
        let drafts: HashMap<usize, (Option<i64>, Option<i64>, f64)> =
            self.engine.get_slot_drafts().unwrap_or_default();
        let mut rows: Vec<Value> = Vec::new();
        for i in 0..total.max(0) as usize {
            let mut row = Map::new();
            // Python's `held = dict(last.get(i, {}))` and a batch slot's own counts when newer
            // than a solo request's (`bd[2] >= held.get("at", 0)`).
            let held = last.get(&i).copied();
            let ctx_used = held.map_or(0, |hold| hold.ctx);
            let mut drafts_offered = held.and_then(|hold| hold.offered);
            let mut drafts_accepted = held.and_then(|hold| hold.accepted);
            if let Some(&(accepted, offered, at)) = drafts.get(&i) {
                let held_at = held.map_or(0.0, |hold| hold.at);
                if at >= held_at {
                    drafts_accepted = accepted;
                    drafts_offered = offered;
                }
            }
            // Python's `cons`: the engine's own figures of the slot's current or last request.
            let since = match by_slot.get(&Some(i)) {
                Some((status, _, _)) => Some(status.started),
                None => last_start.get(&i).copied(),
            };
            let cons: Value = match &console {
                Some(console) => console.slot(i as i64, since, now),
                // Python's default when the engine has no console.
                None => json!({ "accept_pos": null, "accept_hist": null, "hit": null }),
            };
            let cons_has_offered = cons
                .as_object()
                .is_some_and(|object| object.contains_key("drafts_offered"));
            let cons_has_accepted = cons
                .as_object()
                .is_some_and(|object| object.contains_key("drafts_accepted"));
            row.insert("id".to_string(), json!(i));
            row.insert("n_ctx".to_string(), json!(self.engine.max_context()));
            row.insert("is_processing".to_string(), json!(by_slot.contains_key(&Some(i))));
            row.insert("state".to_string(), json!("idle"));
            row.insert("api".to_string(), Value::Null);
            row.insert("model".to_string(), Value::Null);
            row.insert("tok_s".to_string(), json!(0.0));
            row.insert("generated".to_string(), json!(0));
            row.insert("max_tokens".to_string(), Value::Null);
            row.insert("prompt_tokens".to_string(), json!(0));
            row.insert("prefill_done".to_string(), json!(0));
            row.insert("reused".to_string(), Value::Null);
            row.insert("ttft_s".to_string(), Value::Null);
            row.insert("draft_len".to_string(), Value::Null);
            row.insert("ctx_used".to_string(), json!(ctx_used));
            row.insert(
                "drafts_offered".to_string(),
                drafts_offered.map_or(Value::Null, |v| json!(v)),
            );
            // Draft counts are the slot's last finished request's.
            row.insert(
                "drafts_accepted".to_string(),
                drafts_accepted.map_or(Value::Null, |v| json!(v)),
            );
            row.insert("started".to_string(), Value::Null);
            row.insert("path".to_string(), Value::Null);
            row.insert("prompt_ms".to_string(), Value::Null);
            // Python's `**cons`: the engine's own figures overwrite the base row's.
            if let Some(object) = cons.as_object() {
                for (key, value) in object {
                    row.insert(key.clone(), value.clone());
                }
            }
            // Python's `if view: row["ctx_used"] = view[i]["held"]`.
            if let Some(view) = &view {
                row.insert("ctx_used".to_string(), json!(view[i].held as i64));
            }
            if let Some((status, rate, fields)) = by_slot.get(&Some(i)) {
                // Python's `if "request_id" in st: row.update(...)`: the merged status carries the
                // live request's fields.
                if let Some(object) = fields.as_object() {
                    if object.contains_key("request_id") {
                        row.insert(
                            "request_id".to_string(),
                            object.get("request_id").cloned().unwrap_or(Value::Null),
                        );
                        row.insert(
                            "request_state".to_string(),
                            object.get("request_state").cloned().unwrap_or(Value::Null),
                        );
                    }
                }
                let prompt = status.prompt_tokens;
                let generated = status.generated;
                let decoding = status.first_token.is_some();
                // Python's `done`: the whole prompt once decoding; the engine's read figure while
                // this slot is the only one still reading.
                let done: Option<i64> = if decoding {
                    Some(prompt)
                } else if let Some((read, _)) = progress {
                    if reading.len() == 1 && reading[0] == Some(i) {
                        Some(read.min(prompt))
                    } else {
                        None
                    }
                } else {
                    None
                };
                // Python's `(st.get("windows") or 0) + (st.get("run_windows") or 0)`, the window
                // tokens likewise: the finished passes' windows and the run in progress.
                let windows = status.windows.unwrap_or(0) + status.run_windows;
                let win_tokens = status.window_tokens.unwrap_or(0) + status.run_tokens;
                row.insert(
                    "state".to_string(),
                    json!(if decoding { "decoding" } else { "prefill" }),
                );
                row.insert("api".to_string(), json!(status.api));
                row.insert("model".to_string(), json!(status.model));
                row.insert(
                    "tok_s".to_string(),
                    json!(py_round(
                        rate_of(
                            &LiveStatus {
                                busy: status.busy,
                                first_token: status.first_token,
                                generated: status.generated,
                            },
                            rate,
                            now,
                        ),
                        1,
                    )),
                );
                row.insert("generated".to_string(), json!(generated));
                row.insert("max_tokens".to_string(), json!(status.max_tokens));
                row.insert("prompt_tokens".to_string(), json!(prompt));
                row.insert("prefill_done".to_string(), done.map_or(Value::Null, |v| json!(v)));
                row.insert("ctx_used".to_string(), json!(prompt + generated));
                row.insert("reused".to_string(), status.reused.map_or(Value::Null, |v| json!(v)));
                // Python's `round(st["first_token"] - st["started"], 2) if decoding and
                // st.get("started")`: a zero start is Python's falsy.
                row.insert(
                    "ttft_s".to_string(),
                    match (decoding, status.first_token, status.started != 0.0) {
                        (true, Some(first_token), true) => {
                            json!(py_round(first_token - status.started, 2))
                        }
                        _ => Value::Null,
                    },
                );
                row.insert(
                    "draft_len".to_string(),
                    if windows != 0 {
                        json!(py_round(win_tokens as f64 / windows as f64, 2))
                    } else {
                        Value::Null
                    },
                );
                row.insert("started".to_string(), json!(status.started));
                row.insert("path".to_string(), json!(status.path));
                row.insert("prompt_ms".to_string(), status.prompt_ms.map_or(Value::Null, |v| json!(v)));
                // Python's `drafts_offered=row.get(...) if console is None or "drafts_offered" in
                // cons else None`: a running request's own drafts (the engine's XSLOT counts), none
                // before its first window.
                if console.is_some() && !cons_has_offered {
                    row.insert("drafts_offered".to_string(), Value::Null);
                }
                if console.is_some() && !cons_has_accepted {
                    row.insert("drafts_accepted".to_string(), Value::Null);
                }
            }
            // Python's `if i in preempted`: its cells wait in RAM for the KV pool's room.
            if preempted.contains(&i) {
                row.insert("state".to_string(), json!("preempted"));
            }
            rows.push(Value::Object(row));
        }
        (rows, queue)
    }

    /// `kv_cells` in `serve/service_status.py`: the KV cells in use — `used_tokens`, the context
    /// the running requests hold on the cards, and `capacity_tokens`, the cells all sessions
    /// together can hold before a request is refused when the engine states one. `rows`/`info`:
    /// the caller's own reads when it has them (the `/metrics` path reads both once); otherwise
    /// this method reads them itself, as Python does.
    pub fn kv_cells(&self, rows: Option<&[Value]>, info: Option<&Map<String, Value>>) -> KvCell {
        // Python's `rows = self.slot_table()[0] if self.loaded() else []`.
        let built;
        let rows: &[Value] = match rows {
            Some(rows) => rows,
            None => {
                built = if self.loaded() { self.slot_table(now()).0 } else { Vec::new() };
                &built
            }
        };
        // Python's `info = getattr(self.engine, "info", {}) or {}`.
        let owned;
        let info: &Map<String, Value> = match info {
            Some(info) => info,
            None => {
                owned = self.engine.info().unwrap_or_default();
                &owned
            }
        };
        // Python's `sum(int(r["ctx_used"] or 0) for r in rows if r["is_processing"] and
        // r["state"] != "preempted")`: a null or absent figure reads as 0.
        let used: i64 = rows
            .iter()
            .filter(|row| {
                row.get("is_processing").and_then(Value::as_bool).unwrap_or(false)
                    && row.get("state").and_then(Value::as_str) != Some("preempted")
            })
            .map(|row| row.get("ctx_used").and_then(Value::as_i64).unwrap_or(0))
            .sum();
        // Python's `ceiling if isinstance(ceiling, int) and ceiling >= 0 else None`: a float or a
        // negative reads as none. (`as_i64` also refuses a bool, which Python's `isinstance(True,
        // int)` accepts; an engine states a number.)
        let capacity = info
            .get("elastic_kv_ceiling")
            .and_then(Value::as_i64)
            .filter(|ceiling| *ceiling >= 0);
        KvCell {
            used_tokens: used,
            capacity_tokens: capacity,
        }
    }

    /// `telemetry_extra` in `serve/service_status.py`: this model's speeds, for the hardware
    /// sampler behind GET /metrics. `now`: the clock the rates are read at.
    pub fn telemetry_extra(&self, now: f64) -> Value {
        // Python reads `time.time()` once per call to `_tok_s` and `slot_table`; one `now` reads
        // all of them, as the module's clock convention states.
        let tok_s = self.tok_s(now);
        let prefill = self.prefill_tok_s_mean();
        let rows = self.slot_table(now).0;
        let slot_tok_s: Vec<Value> = rows
            .iter()
            .map(|row| row.get("tok_s").cloned().unwrap_or(Value::Null))
            .collect();
        json!({
            "tok_s": json!(tok_s),
            "prefill_tok_s_mean": prefill.map_or(Value::Null, |v| json!(v)),
            "slot_tok_s": slot_tok_s,
        })
    }

    /// `prom_snapshot` in `serve/service_status.py`: a thread-safe snapshot of the Prometheus
    /// counters and latency histograms, with the engine's own figures merged over them.
    pub fn prom_snapshot(&self) -> Value {
        // Python holds the status lock around the PromStats snapshot; PromStats is not behind a
        // lock here (the `&self` split is the compiler's), so the snapshot reads it directly.
        let mut snap = prom_base_value(&self.prom.snapshot());
        // Python's `if console is not None and hasattr(console, "prom_totals")`: the Rust console
        // always carries prom_totals, so the console's presence is the whole guard.
        if let Some(console) = self.engine.console() {
            if let Some(object) = console.prom_totals().as_object() {
                for (key, value) in object {
                    snap.insert(key.clone(), value.clone());
                }
            }
        }
        // Python's `ct = getattr(self.engine, "conversation_totals", None); if isinstance(ct, dict)`.
        if let Some(totals) = self.engine.conversation_totals() {
            snap.insert(
                "conversation_totals".to_string(),
                json!({
                    "restores": totals.restores,
                    "restored_tokens": totals.restored_tokens,
                    "restored_ms": totals.restored_ms,
                }),
            );
        }
        // Python's `isinstance(info.get("preemptions"), int) and clock is not None`: a batch
        // scheduler that preempts.
        let info = self.engine.info().unwrap_or_default();
        if let Some(clock) = self.engine.preempts() {
            if let Some(count) = info.get("preemptions").and_then(Value::as_i64) {
                snap.insert(
                    "preemptions".to_string(),
                    json!({ "count": count, "seconds": clock.seconds() }),
                );
            }
        }
        Value::Object(snap)
    }

    /// `metrics` in `serve/service_status.py`: GET /metrics — engine facts, live state, recent
    /// requests, hardware and speed history. `include_slots`: the console's `/metrics` with slots.
    /// `telemetry`: the hardware sampler (Python mirrors it onto every service —
    /// `router.py`'s `svc.telemetry = sampler`; the Rust slice keeps it on the router, so the
    /// caller passes it). `now`: the clock the rates and the staleness are read at.
    pub fn metrics(&self, now: f64, include_slots: bool, telemetry: Option<&Telemetry>) -> Value {
        // Python's `account = self.accounting`: the accounting is inlined into the core.
        let (hist_rows, mut totals) = {
            let _guard = self.status_lock.lock().unwrap();
            let hist_rows: Vec<Value> = self.history.iter().map(|row| row.to_json()).collect();
            // Python's `{"since": int(account.totals_since), "requests": account.requests_done,
            // **account.totals}`: the totals' own keys go over the two.
            let mut totals = Map::new();
            totals.insert("since".to_string(), json!(self.totals_since as i64));
            totals.insert("requests".to_string(), json!(self.requests_done));
            for (key, value) in &self.totals {
                totals.insert(key.clone(), value.clone());
            }
            (hist_rows, totals)
        };
        totals_with_cost(
            &mut totals,
            self.cost_input_per_million,
            self.cost_output_per_million,
            self.cost_cache_write_per_million,
            self.cost_cache_hit_per_million,
        );
        let run = self.run_state(now);
        let slots = self.slot_stats();
        let (rows, queue) = self.slot_table(now);
        let mut info = self.engine.info().unwrap_or_default();
        // Python reads `info["preempted"]` and `kv_cells(rows, info)` off the info block before
        // `spill_of`/`engine_facts` pop their words; both keys survive the pops, but the reads
        // happen here first, in Python's order.
        let live_preempted = info.get("preempted").and_then(Value::as_i64);
        let kv = self.kv_cells(Some(&rows), Some(&info));
        let mut live = run.as_object().cloned().unwrap_or_default();
        live.insert("load".to_string(), self.load_progress().map_or(Value::Null, Value::Object));
        live.insert("queued".to_string(), json!(slots.queue_depth));
        live.insert(
            "slots".to_string(),
            json!({ "total": slots.total, "active": slots.active, "queue_depth": slots.queue_depth }),
        );
        live.insert("queue".to_string(), Value::Array(queue));
        live.insert(
            "kv".to_string(),
            json!({ "used_tokens": kv.used_tokens, "capacity_tokens": kv.capacity_tokens }),
        );
        // The batch scheduler's slots preempted now (its INFO running= line); none when it never said.
        live.insert("preempted".to_string(), live_preempted.map_or(Value::Null, |v| json!(v)));
        // Every routed (layer, expert) pair, on the SSD or not.
        let experts_total = info.get("spill_total").and_then(Value::as_i64);
        let spill = spill_of(&mut info);
        let (cards, l3) = engine_facts(&mut info);
        // A start under way reads 0; the last READY's context stands in until the new one arrives.
        let max_context = {
            let stated = self.engine.max_context();
            if stated != 0 { stated } else { self.engine.known_ctx() }
        };
        let mut engine_block = Map::new();
        engine_block.insert("model".to_string(), json!(self.model));
        engine_block.insert("max_context".to_string(), json!(max_context));
        for (key, value) in &info {
            engine_block.insert(key.clone(), value.clone());
        }
        engine_block.insert("spill".to_string(), spill.map_or(Value::Null, Value::Object));
        engine_block.insert(
            "expert_total".to_string(),
            experts_total.map_or(Value::Null, |v| json!(v)),
        );
        // Python's `tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else
        // {"now": {"gpus": []}, "history": {}, "static": {"gpus": []}}`.
        let tel: Value = match telemetry {
            Some(telemetry) => telemetry.snapshot(),
            None => json!({ "now": { "gpus": [] }, "history": {}, "static": { "gpus": [] } }),
        };
        // Python's `_drop_stale_best` then `{k: dict(v) for k, v in self.best.items()}`. The book
        // is behind `&self` here, so the staleness clearing works on a clone: the reported figures
        // are the same (a stale book clears on every read), and `note_best` persists the book on
        // the `&mut` path as Python does.
        let best = {
            let _guard = self.status_lock.lock().unwrap();
            let mut book = self.best.clone();
            let gen = self.engine.gen().unwrap_or(book.best_gen);
            book.drop_stale_best(gen);
            let mut out = Map::new();
            for (key, record) in &book.best {
                let mut entry = Map::new();
                entry.insert("tok_s".to_string(), json!(record.tok_s));
                entry.insert("id".to_string(), json!(record.id));
                entry.insert("time".to_string(), json!(record.time));
                match record.output_tokens {
                    Some(output) => {
                        entry.insert("output_tokens".to_string(), json!(output));
                    }
                    None => {
                        entry.insert("read_tokens".to_string(), json!(record.read_tokens.unwrap_or(0)));
                    }
                }
                out.insert(key.clone(), Value::Object(entry));
            }
            out
        };
        let console = self.engine.console();
        let experts_map = console
            .as_ref()
            .map_or(Value::Null, |console| console.expert_map(now));
        let gaps = console.as_ref().map_or(Value::Null, |console| console.gaps());
        // The configured tier sizes under the engine's reported figures: the panel shows a tier as
        // off from the start, and the engine's CONV lines overwrite the figures when they arrive.
        let mut conversation = Map::new();
        if let Some(cfg) = self.engine.conv_cfg() {
            for (key, value) in cfg {
                conversation.insert(key, value);
            }
        }
        if let Some(conversation_live) = self.engine.conversation() {
            for (key, value) in conversation_live {
                conversation.insert(key, value);
            }
        }
        let hardware = hardware_view(
            tel.get("now").unwrap_or(&Value::Null),
            tel.get("static").unwrap_or(&Value::Null),
            &info,
            &cards,
            &l3,
        );
        let mut out = Map::new();
        if include_slots {
            out.insert("slots".to_string(), if self.loaded() { Value::Array(rows) } else { Value::Array(Vec::new()) });
        }
        out.insert("engine".to_string(), Value::Object(engine_block));
        out.insert("live".to_string(), Value::Object(live));
        // Python's `hist[::-1][:REQUESTS_SHOWN]`: newest first, the newest few.
        let mut requests = hist_rows;
        requests.reverse();
        requests.truncate(REQUESTS_SHOWN);
        out.insert("requests".to_string(), Value::Array(requests));
        out.insert("best".to_string(), Value::Object(best));
        out.insert("experts_map".to_string(), experts_map);
        out.insert("gaps".to_string(), gaps);
        // Python's `int(self.started_at)`; the core's `started_at` is `totals_since` (the unit's
        // `started_at` seam reports the same figure).
        out.insert("started".to_string(), json!(self.totals_since as i64));
        out.insert("totals".to_string(), Value::Object(totals));
        out.insert("conversation".to_string(), Value::Object(conversation));
        out.insert("hardware".to_string(), hardware);
        out.insert("hardware_static".to_string(), tel.get("static").cloned().unwrap_or(Value::Null));
        out.insert("history".to_string(), tel.get("history").cloned().unwrap_or(Value::Null));
        Value::Object(out)
    }

    /// `vram_state` in `serve/service_load.py`: the VRAM reserve's pending reservation, its applied
    /// figure and its last error. An empty applied dict is Python's falsy and reads as none.
    pub fn vram_state(&self) -> Value {
        let pending = self.vram_cv.queued();
        // Python's `applied or None`: an empty dict is falsy.
        let applied = self.vram_cv.applied().filter(|map| !map.is_empty());
        let error = self.vram_cv.error();
        json!({
            "pending": pending.map_or(Value::Null, Value::Object),
            "applied": applied.map_or(Value::Null, Value::Object),
            "error": error.map_or(Value::Null, Value::String),
        })
    }

    /// `v1_status` in `serve/service_status.py`: GET /v1/status — model, context, APIs, activity
    /// and last timings, for clients that poll status. `telemetry`: the hardware sampler (as
    /// [`metrics`]); `now`: the clock the uptimes are read at.
    pub fn v1_status(&self, now: f64, telemetry: Option<&Telemetry>) -> Value {
        let (status, last_timings, last_request_at) = {
            let _guard = self.status_lock.lock().unwrap();
            (
                self.status.lock().unwrap().clone(),
                self.last_timings.clone(),
                self.last_request_at,
            )
        };
        // Python's `now, static = self.telemetry.current() if getattr(self, "telemetry", None)
        // else ({}, {})`.
        let (now_tel, static_tel) = match telemetry {
            Some(telemetry) => telemetry.current(),
            None => (Value::Object(Map::new()), Value::Object(Map::new())),
        };
        let gpus = now_tel.get("gpus").and_then(Value::as_array).cloned().unwrap_or_default();
        let gpus_static = static_tel
            .get("gpus")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        // Python's `hw, name = (gpus[0] if gpus else {}), (gpus_static[0].get("name") if
        // gpus_static else None)`.
        let hw = gpus.first().cloned().unwrap_or(Value::Object(Map::new()));
        let name = gpus_static
            .first()
            .and_then(|gpu| gpu.get("name"))
            .cloned()
            .unwrap_or(Value::Null);
        // Python's `scaled(v, unit, digits) = round(v / unit, digits) if isinstance(v, (int,
        // float)) else None`.
        let scaled = |value: &Value, unit: f64, digits: usize| -> Value {
            value
                .as_f64()
                .map_or(Value::Null, |v| json!(py_round(v / unit, digits)))
        };
        let busy = status.busy;
        let ctx = self.engine.max_context() as i64;
        let images = self.vision.is_some();
        let info = self.engine.info().unwrap_or_default();
        let serving = (self.engine.batch() as i64).max(1);
        let asked = fact_int(&info, "batch_slots_asked");
        // The engine's asked slots stand when it stated any; its serving slots otherwise.
        let requested = if asked > 0 { asked } else { serving };
        let sched = self.scheduler();
        // Python's `last_t = dict(self.last_timings)` — the timings plus the `at` stamp the finish
        // wrote (`service_finish.py`: `dict(timings, at=int(time.time()))`).
        let last_t = last_timings.map(|(timings, at)| {
            let mut value = timings_value(&timings);
            if let Some(object) = value.as_object_mut() {
                object.insert("at".to_string(), json!(at));
            }
            value
        });
        // Python's `dict(info.get("vram") or {}, elastic=bool(...), **self.vram_state())`.
        let mut vram = info
            .get("vram")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        vram.insert(
            "elastic".to_string(),
            json!(py_truthy(info.get("vram_elastic").unwrap_or(&Value::Null))),
        );
        if let Some(state) = self.vram_state().as_object() {
            for (key, value) in state {
                vram.insert(key.clone(), value.clone());
            }
        }
        // Python's gpu block rides only when a static name is truthy; the ram block only when the
        // sampler states a total.
        let machine_gpu = if py_truthy(&name) {
            json!({
                "name": name,
                "used_mib": scaled(hw.get("mem_used").unwrap_or(&Value::Null), (1u64 << 20) as f64, 0),
                "total_mib": scaled(hw.get("mem_total").unwrap_or(&Value::Null), (1u64 << 20) as f64, 0),
                "util_pct": hw.get("util").cloned().unwrap_or(Value::Null),
                "temp_c": hw.get("temp").cloned().unwrap_or(Value::Null),
                "power_w": hw.get("power").cloned().unwrap_or(Value::Null),
            })
        } else {
            Value::Null
        };
        let ram_total = now_tel.get("ram_total");
        let machine_ram = if py_truthy(ram_total.unwrap_or(&Value::Null)) {
            json!({
                "used_gib": scaled(now_tel.get("ram_used").unwrap_or(&Value::Null), (1u64 << 30) as f64, 1),
                "total_gib": scaled(ram_total.unwrap_or(&Value::Null), (1u64 << 30) as f64, 1),
            })
        } else {
            Value::Null
        };
        json!({
            "service": "basalt",
            "model": self.model,
            "loaded": self.loaded(),
            "loading": self.loading,
            "load": self.load_progress().map_or(Value::Null, Value::Object),
            "asleep": self.engine.asleep(),
            // Python's `hasattr(self.engine, "restart") and not self.external_sleep`: the Rust
            // EngineFacts::restart always exists (it defaults to Ok(())), so the hasattr half is
            // always true and auto_load reads as `not external_sleep`.
            "auto_load": !self.external_sleep,
            "external_sleep": self.external_sleep,
            "structured_output": {
                "formats": ["json_object", "json_schema"],
                "method": "grammar",
                "constrained_decoding": self.grammar_engine,
                "stream_buffered": false,
            },
            // Python's `int(self.started_at)`; the core's `started_at` is `totals_since`.
            "started": json!(self.totals_since as i64),
            "uptime_s": json!((now - self.totals_since) as i64),
            "cache_max_tokens": json!(ctx),
            // The cells of K/V all sessions together can hold before a request is refused (none:
            // no elastic KV).
            "context": {
                "native": json!(ctx),
                "max_positions": json!(ctx),
                "elastic_kv_ceiling": info.get("elastic_kv_ceiling").cloned().unwrap_or(Value::Null),
            },
            "concurrency": {
                "serving": json!(serving),
                "requested": json!(requested),
                "running": json!(sched.running),
                "queued": json!(sched.queued),
                "preempted": json!(sched.preempted),
                "preemptions": json!(sched.preemptions),
            },
            "dialects": ["/v1/chat/completions", "/v1/messages", "/v1/responses"],
            "vision": { "enabled": images, "available": images, "error": null },
            "activity": {
                "requests": json!(self.requests_done + busy as i64),
                "in_flight": json!(busy as i64 + status.queued),
                "last_request_at": last_request_at
                    .filter(|at| *at != 0.0)
                    .map_or(Value::Null, |at| json!(at as i64)),
            },
            "last_timings": last_t.unwrap_or(Value::Null),
            "vram": Value::Object(vram),
            "machine": {
                "at": json!(now as i64),
                "gpu": machine_gpu,
                "ram": machine_ram,
            },
        })
    }

    /// The `/status` body (handler.py's `/status` branch): the service's status, the newest live
    /// request's fields over it, the rate figures while a request decodes, and `started` /
    /// `first_token` dropped. Python inlines this over the service's state in the handler; the
    /// Rust handler reaches the core only through a seam, so the body lands here. `now`: the clock
    /// the elapsed time and the rate window are read at.
    pub fn status_body(&self, now: f64) -> Value {
        let mut shown: Map<String, Value>;
        let decoding: bool;
        let busy: bool;
        let started: f64;
        {
            let _guard = self.status_lock.lock().unwrap();
            let service = self.status.lock().unwrap().clone();
            // Python's `live = list(shown.live_reqs.values())`: the (status, rate) pairs; the
            // handler reads the statuses, the newest last.
            let handles: Vec<Arc<Mutex<RequestStatus>>> =
                self.live_reqs.iter().map(|entry| entry.status.clone()).collect();
            let live: Vec<RequestStatus> =
                handles.iter().map(|handle| handle.lock().unwrap().clone()).collect();
            shown = status_to_map(&service);
            // Python's `if live or s.get("busy")`: the shown request's live fields. `current` is
            // the newest live status, or the service's own in the serial path.
            if !live.is_empty() || service.busy {
                let addr = handles
                    .last()
                    .map_or_else(|| Arc::as_ptr(&self.status) as usize, |handle| Arc::as_ptr(handle) as usize);
                let live_req = self
                    .slot_requests
                    .iter()
                    .find(|(address, _)| *address == addr)
                    .and_then(|(_, req)| req.clone());
                if let Some(fields) = request_fields(live_req.as_deref()).as_object() {
                    for (key, value) in fields {
                        shown.insert(key.clone(), value.clone());
                    }
                }
            }
            if let Some(newest) = live.last() {
                // Python's `st.setdefault("started", shown.status.get("started"))`: a status that
                // never recorded a start (the Rust zero) borrows the service's.
                let mut newest = newest.clone();
                if newest.started == 0.0 {
                    newest.started = service.started;
                }
                for (key, value) in status_to_map(&newest) {
                    shown.insert(key, value);
                }
            } else if !service.busy {
                // Python's `elif not s.get("busy")`: no request running — a finished copy is stale.
                shown.insert("phase".to_string(), Value::Null);
                shown.insert("generated".to_string(), json!(0));
            }
            // Python's `decoding`: any live request decoding, though the one shown may still be
            // reading its prompt.
            decoding = live.iter().any(|status| status.first_token.is_some())
                || (live.is_empty()
                    && shown
                        .get("first_token")
                        .and_then(Value::as_f64)
                        .is_some_and(|first| first != 0.0));
            busy = shown.get("busy").and_then(Value::as_bool).unwrap_or(false);
            started = shown.get("started").and_then(Value::as_f64).unwrap_or(0.0);
        }
        let mut out = shown;
        if busy {
            // Python's `s["elapsed_s"] = round(now - s["started"], 1)`.
            out.insert("elapsed_s".to_string(), json!(py_round(now - started, 1)));
            if decoding {
                // Python's `s["tokens_per_s"]` / `s["tokens_per_s_mean"]`: the service's rate
                // figures, rounded.
                out.insert("tokens_per_s".to_string(), json!(py_round(self.tok_s(now), 1)));
                out.insert("tokens_per_s_mean".to_string(), json!(py_round(self.tok_s_mean(now), 1)));
            }
        }
        // Python's `for k in ("started", "first_token"): s.pop(k, None)`.
        out.remove("started");
        out.remove("first_token");
        Value::Object(out)
    }
}

/// Python's truthiness of a status figure: `null` and an absent key are false, a bool is itself,
/// a number is false at zero, and an empty string / list / dict is false. The status body and the
/// `/v1/status` machine blocks read these guards (`if name`, `if now.get("ram_total")`).
fn py_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|number| number != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(object) => !object.is_empty(),
    }
}

/// One histogram as Python's `Histogram.snapshot()` tuple: `(buckets, counts, sum, count)`, which
/// JSON renders as a four-element array (`prometheus.py`'s `PromStats.snapshot`).
fn hist_value(snapshot: &HistSnap) -> Value {
    json!([snapshot.buckets, snapshot.counts, snapshot.sum, snapshot.count])
}

/// Python's `PromStats.snapshot()` dict: the four histograms as their `(buckets, counts, sum,
/// count)` tuples and the counters as they stand. The engine-scoped figures (`expert_lookups`,
/// `accept_pos`, `preemptions`, `conversation_totals`) are merged over this by [`ServiceCore::prom_snapshot`],
/// as Python merges `console.prom_totals()` and the engine's own counts.
fn prom_base_value(snapshot: &PromSnapshot) -> Map<String, Value> {
    let mut out = Map::new();
    out.insert("ttft".to_string(), hist_value(&snapshot.ttft));
    out.insert("e2e".to_string(), hist_value(&snapshot.e2e));
    out.insert("tpot".to_string(), hist_value(&snapshot.tpot));
    out.insert("queue".to_string(), hist_value(&snapshot.queue));
    out.insert("kv_refused".to_string(), json!(snapshot.kv_refused));
    out.insert("finished".to_string(), json!(snapshot.finished));
    out.insert("drafts_offered".to_string(), json!(snapshot.drafts_offered));
    out.insert("drafts_accepted".to_string(), json!(snapshot.drafts_accepted));
    out
}

/// The status dict as JSON: Python's `dict(shown.status)` — every field the status carries, under
/// Python's status-dict key names (`service_finish.py`'s `st.update(...)`). Deviation: Python's
/// status dict carries only the keys a request has set (it starts `{"busy": False, "queued": 0}`
/// and pops `tail`/`tool` at the end); the Rust status is a struct whose fields are always present,
/// so this states every field, `null`/empty standing in for an unset one.
fn status_to_map(status: &RequestStatus) -> Map<String, Value> {
    let mut pass_counts = Map::new();
    if status.pass_counts.is_counted() {
        // Python's `pass_counts` after the first pass: every counter of the groups, `None` when a
        // completed pass omitted it.
        pass_counts.insert(
            "drafts_offered".to_string(),
            status.pass_counts.drafts_offered.map_or(Value::Null, |v| json!(v)),
        );
        pass_counts.insert(
            "drafts_accepted".to_string(),
            status.pass_counts.drafts_accepted.map_or(Value::Null, |v| json!(v)),
        );
        pass_counts.insert("hits".to_string(), status.pass_counts.hits.map_or(Value::Null, |v| json!(v)));
        pass_counts.insert("lookups".to_string(), status.pass_counts.lookups.map_or(Value::Null, |v| json!(v)));
        pass_counts.insert(
            "offloaded".to_string(),
            status.pass_counts.offloaded.map_or(Value::Null, |v| json!(v)),
        );
        pass_counts.insert(
            "file_reads".to_string(),
            status.pass_counts.file_reads.map_or(Value::Null, |v| json!(v)),
        );
    }
    let mut out = Map::new();
    out.insert("busy".to_string(), json!(status.busy));
    out.insert("queued".to_string(), json!(status.queued));
    // Python's status dict carries only the keys a request has set, so an unset figure reads as
    // `None` through `.get()`; the Rust struct's empty string is its unset state and serialises as
    // null, as the dict's absent key does.
    let word = |text: &str| -> Value {
        if text.is_empty() { Value::Null } else { json!(text) }
    };
    out.insert("phase".to_string(), word(&status.phase));
    out.insert("prompt_tokens".to_string(), json!(status.prompt_tokens));
    out.insert("generated".to_string(), json!(status.generated));
    out.insert("started".to_string(), json!(status.started));
    out.insert("first_token".to_string(), status.first_token.map_or(Value::Null, |v| json!(v)));
    out.insert(
        "tool".to_string(),
        status.tool.as_ref().map_or(Value::Null, |tool| json!(tool)),
    );
    out.insert("tail".to_string(), word(&status.tail));
    out.insert("path".to_string(), word(&status.path));
    out.insert("prompt_ms".to_string(), status.prompt_ms.map_or(Value::Null, |v| json!(v)));
    out.insert("decode_ms".to_string(), status.decode_ms.map_or(Value::Null, |v| json!(v)));
    out.insert("decoded".to_string(), status.decoded.map_or(Value::Null, |v| json!(v)));
    out.insert("passes".to_string(), status.passes.map_or(Value::Null, |v| json!(v)));
    out.insert("windows".to_string(), status.windows.map_or(Value::Null, |v| json!(v)));
    out.insert("window_tokens".to_string(), status.window_tokens.map_or(Value::Null, |v| json!(v)));
    out.insert("pass_counts".to_string(), Value::Object(pass_counts));
    out.insert("max_tokens".to_string(), json!(status.max_tokens));
    out.insert("slot".to_string(), status.slot.map_or(Value::Null, |slot| json!(slot)));
    out.insert("reused".to_string(), status.reused.map_or(Value::Null, |v| json!(v)));
    out.insert("thread".to_string(), json!(status.thread));
    out.insert("api".to_string(), word(&status.api));
    out.insert("model".to_string(), word(&status.model));
    out.insert("run_tokens".to_string(), json!(status.run_tokens));
    out.insert("run_windows".to_string(), json!(status.run_windows));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine_console::ConsoleLines;
    use crate::engine_lines::PreemptClock;
    use crate::engine_run::ConversationTotals;
    use crate::qwen::Qwen;
    use crate::service_core::EngineFacts;
    use crate::service_finish::{LiveEntry, RequestStatus};
    use crate::text::ByteTokenizer;
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};

    /// A scripted engine: its slot count, admission queue, prefill mean, prompt-read state and its
    /// liveness and sleep are set per test. The status port's engine reads (info, the slot view,
    /// the slot drafts, the console, the preemption clock and the conversation totals) are set per
    /// test too; an unset one reads as the engine not reporting it, as Python's `getattr` does.
    struct ScriptedEngine {
        batch: u64,
        queue_depth: Mutex<Option<i64>>,
        prefill: Mutex<Option<f64>>,
        progress: Mutex<Option<ProgressState>>,
        alive: Mutex<Option<bool>>,
        asleep: Mutex<bool>,
        info: Mutex<Map<String, Value>>,
        slot_view: Mutex<Option<Vec<SlotView>>>,
        slot_drafts: Mutex<Option<HashMap<usize, (Option<i64>, Option<i64>, f64)>>>,
        console: Mutex<Option<Arc<ConsoleLines>>>,
        preempts: Mutex<Option<PreemptClock>>,
        conv_totals: Mutex<Option<ConversationTotals>>,
        progress_facts: Mutex<Option<(i64, i64)>>,
    }
    impl EngineFacts for ScriptedEngine {
        fn max_context(&self) -> u64 {
            4096
        }
        fn batch(&self) -> u64 {
            self.batch
        }
        fn queue_depth(&self) -> Option<i64> {
            *self.queue_depth.lock().unwrap()
        }
        fn prefill_tok_s_mean(&self) -> Option<f64> {
            *self.prefill.lock().unwrap()
        }
        fn prompt_progress(&self) -> Option<ProgressState> {
            self.progress.lock().unwrap().clone()
        }
        fn alive(&self) -> Option<bool> {
            *self.alive.lock().unwrap()
        }
        fn asleep(&self) -> bool {
            *self.asleep.lock().unwrap()
        }
        // Python's `getattr(self.engine, "info", {}) or {}`: an empty block reads as none.
        fn info(&self) -> Option<Map<String, Value>> {
            let info = self.info.lock().unwrap();
            if info.is_empty() {
                None
            } else {
                Some(info.clone())
            }
        }
        fn slot_view(&self) -> Option<Vec<SlotView>> {
            self.slot_view.lock().unwrap().clone()
        }
        fn get_slot_drafts(&self) -> Option<HashMap<usize, (Option<i64>, Option<i64>, f64)>> {
            self.slot_drafts.lock().unwrap().clone()
        }
        fn console(&self) -> Option<Arc<ConsoleLines>> {
            self.console.lock().unwrap().clone()
        }
        fn preempts(&self) -> Option<PreemptClock> {
            self.preempts.lock().unwrap().clone()
        }
        fn conversation_totals(&self) -> Option<ConversationTotals> {
            self.conv_totals.lock().unwrap().clone()
        }
        fn progress(&self) -> Option<(i64, i64)> {
            *self.progress_facts.lock().unwrap()
        }
    }

    fn make_core(batch: u64, prefill: Option<f64>) -> (ServiceCore<ByteTokenizer>, Arc<ScriptedEngine>) {
        let eng = Arc::new(ScriptedEngine {
            batch,
            queue_depth: Mutex::new(None),
            prefill: Mutex::new(prefill),
            progress: Mutex::new(None),
            alive: Mutex::new(Some(true)),
            asleep: Mutex::new(false),
            info: Mutex::new(Map::new()),
            slot_view: Mutex::new(None),
            slot_drafts: Mutex::new(None),
            console: Mutex::new(None),
            preempts: Mutex::new(None),
            conv_totals: Mutex::new(None),
            progress_facts: Mutex::new(None),
        });
        let engine_fact: Arc<dyn EngineFacts> = eng.clone();
        let core = ServiceCore::new(engine_fact, ByteTokenizer, Box::new(Qwen::new()), "m", None);
        (core, eng)
    }

    /// A running request's entry: its status and rate window.
    fn live_entry(busy: bool, first_token: Option<f64>, generated: i64, samples: Vec<(f64, i64)>) -> LiveEntry {
        LiveEntry {
            status: Arc::new(Mutex::new(RequestStatus { busy, first_token, generated, ..Default::default() })),
            rate: Arc::new(Mutex::new(samples.into())),
        }
    }

    /// test_kv_metrics.py::test_a_pools_kv_cells_sum_and_need_every_capacity.
    #[test]
    fn a_pools_kv_cells_sum_and_need_every_capacity() {
        let a = KvCell { used_tokens: 10, capacity_tokens: Some(100) };
        let b = KvCell { used_tokens: 5, capacity_tokens: Some(50) };
        assert_eq!(
            pool_kv(&[a, b]),
            KvPool { used_tokens: 15, capacity_tokens: Some(150) }
        );
        let unknown = KvCell { used_tokens: 1, capacity_tokens: None };
        assert_eq!(
            pool_kv(&[a, unknown]),
            KvPool { used_tokens: 11, capacity_tokens: None }
        );
        // an empty pool sums to zero with no capacity
        assert_eq!(pool_kv(&[]), KvPool { used_tokens: 0, capacity_tokens: None });
    }

    /// test_metrics.py::LiveRate::test_window_at_high_speed: 8 s at 300 tok/s, then 2 s at 150:
    /// the window reads ~150, not the 270 mean since the first token.
    #[test]
    fn the_window_at_high_speed() {
        let now = 1_000.0;
        let mut samples: Vec<(f64, i64)> = Vec::new();
        let mut n = 0i64;
        for i in 0..2400 {
            n += 1;
            samples.push((now - 10.0 + i as f64 / 300.0, n));
        }
        for i in 0..300 {
            n += 1;
            samples.push((now - 2.0 + (i as f64 + 1.0) / 150.0, n));
        }
        let status = LiveStatus { busy: true, first_token: Some(now - 10.0), generated: n };
        let rate = rate_of(&status, &samples, now);
        assert!(
            (rate - 150.0).abs() < 10.0,
            "the window reads ~150, not the 270 mean: {rate}"
        );
    }

    /// The mean since the first token when there is no usable window, with the span floored.
    #[test]
    fn without_a_window_the_mean_answers() {
        let now = 100.0;
        // not busy: no rate
        assert_eq!(
            rate_of(&LiveStatus::default(), &[(now - 1.0, 10)], now),
            0.0
        );
        // busy, no samples: the mean over the floored span
        let status = LiveStatus { busy: true, first_token: Some(now - 1.0), generated: 10 };
        assert_eq!(rate_of(&status, &[], now), 10.0);
        // samples all outside the window: the mean answers
        let status = LiveStatus { busy: true, first_token: Some(now - 2.0), generated: 20 };
        assert_eq!(rate_of(&status, &[(now - 10.0, 5)], now), 10.0);
        // a span below the floor: the mean answers
        let status = LiveStatus { busy: true, first_token: Some(now - 10.0), generated: 30 };
        let samples = [(now - 0.1, 30), (now - 0.05, 31)];
        assert_eq!(rate_of(&status, &samples, now), 3.0);
    }

    /// test_metrics.py::test_best_keeps_the_fastest_big_enough_request.
    #[test]
    fn best_keeps_the_fastest_big_enough_request() {
        let mut book = BestBook::new(1);
        let rows = [
            BestRow {
                id: "r_0001".into(),
                time: 1.0,
                output_tokens: 300,
                decode_tok_s: Some(100.0),
                prompt_tokens: 9000,
                reused: Some(1000),
                prompt_ms: Some(2000.0),
            },
            BestRow {
                id: "r_0002".into(),
                time: 2.0,
                output_tokens: 100,
                decode_tok_s: Some(500.0),
                prompt_tokens: 5000,
                reused: Some(2000),
                prompt_ms: Some(100.0),
            }, // too short for either
            BestRow {
                id: "r_0003".into(),
                time: 3.0,
                output_tokens: 256,
                decode_tok_s: Some(120.0),
                prompt_tokens: 100,
                reused: None,
                prompt_ms: Some(10.0),
            },
            BestRow {
                id: "r_0004".into(),
                time: 4.0,
                output_tokens: 0,
                decode_tok_s: None,
                prompt_tokens: 197_798,
                reused: Some(0),
                prompt_ms: Some(9.1),
            }, // a whole prompt beside one run's read time: no record
        ];
        for r in &rows {
            book.note_best(1, r);
        }
        assert_eq!(
            book.best.get("decode"),
            Some(&BestRecord {
                tok_s: 120.0,
                id: "r_0003".into(),
                time: 3.0,
                output_tokens: Some(256),
                read_tokens: None,
            })
        );
        assert_eq!(
            book.best.get("prefill"),
            Some(&BestRecord {
                tok_s: 4000.0,
                id: "r_0001".into(),
                time: 1.0,
                output_tokens: None,
                read_tokens: Some(8000),
            })
        );
    }

    /// test_metrics.py::test_best_belongs_to_the_engine_that_made_it: a restarted engine starts its
    /// own best.
    #[test]
    fn best_belongs_to_the_engine_that_made_it() {
        let mut book = BestBook::new(1);
        book.note_best(
            1,
            &BestRow {
                id: "r_0001".into(),
                time: 1.0,
                output_tokens: 300,
                decode_tok_s: Some(400.0),
                prompt_tokens: 9000,
                reused: Some(0),
                prompt_ms: Some(1000.0),
            },
        );
        let mut keys: Vec<&String> = book.best.keys().collect();
        keys.sort();
        assert_eq!(keys, vec!["decode", "prefill"]);
        // a restarted engine: another model, other flags, a crash
        book.note_best(
            2,
            &BestRow {
                id: "r_0002".into(),
                time: 2.0,
                output_tokens: 1,
                decode_tok_s: Some(1.0),
                prompt_tokens: 10,
                reused: None,
                prompt_ms: Some(1.0),
            },
        );
        assert!(book.best.is_empty(), "the restarted engine's own best, and the old one is gone");
    }

    /// The slot and scheduler arithmetic, as the status body reads them.
    #[test]
    fn slot_and_scheduler_arithmetic() {
        // one slot with a request running: active 1, nothing queued
        assert_eq!(
            slot_stats(1, 1, 0, 0),
            SlotStats { total: 1, active: 1, queue_depth: 0 }
        );
        // four slots, three running, one waiting in the engine's own queue
        assert_eq!(
            slot_stats(4, 3, 2, 1),
            SlotStats { total: 4, active: 2, queue_depth: 3 }
        );
        // a zero-slot engine still shows one
        assert_eq!(
            slot_stats(0, 0, 0, 0),
            SlotStats { total: 1, active: 0, queue_depth: 0 }
        );
        // the scheduler takes preempted out of the running
        assert_eq!(
            scheduler(2, 3, 1, 3),
            Scheduler { running: 1, queued: 3, preempted: 1, preemptions: 3 }
        );
        assert_eq!(
            scheduler(0, 0, 2, 0),
            Scheduler { running: 0, queued: 0, preempted: 2, preemptions: 0 }
        );
    }

    /// test_metrics.py::test_prefill_tok_s_mean_drops_to_zero_when_live_req_starts_decoding: while
    /// a request reads its prompt the engine's mean stands; its first token drops it to zero.
    #[test]
    fn prefill_tok_s_mean_drops_to_zero_when_a_live_request_starts_decoding() {
        let (mut core, _eng) = make_core(0, Some(8544.7));
        // a request is reading its prompt: the engine's mean stands
        {
            let mut s = core.status.lock().unwrap();
            s.busy = true;
            s.first_token = None;
        }
        core.live_reqs.push(live_entry(true, None, 0, vec![]));
        assert_eq!(core.prefill_tok_s_mean(), Some(8544.7));
        // its first token arrived: nothing is reading any more
        core.live_reqs[0].status.lock().unwrap().first_token = Some(123.4);
        assert_eq!(core.prefill_tok_s_mean(), Some(0.0));
        // the serial path reads the service's own status the same way
        core.live_reqs.clear();
        {
            let mut s = core.status.lock().unwrap();
            s.first_token = Some(1.0);
        }
        assert_eq!(core.prefill_tok_s_mean(), Some(0.0));
        core.status.lock().unwrap().first_token = None;
        assert_eq!(core.prefill_tok_s_mean(), Some(8544.7));
        // an engine that has not stated one: nothing to report
        let (core, _eng) = make_core(0, None);
        core.status.lock().unwrap().busy = true;
        assert_eq!(core.prefill_tok_s_mean(), None);
    }

    /// `_tok_s`: the parallel requests' rates sum; the serial case reads the service's own status,
    /// and idle is 0.0.
    #[test]
    fn tok_s_sums_the_parallel_requests() {
        let now = 1_000.0;
        let (mut core, _eng) = make_core(2, None);
        // two requests decoding at ~100 tok/s over the last second each
        core.live_reqs.push(live_entry(true, Some(now - 1.0), 100, vec![(now - 1.0, 0), (now, 100)]));
        core.live_reqs.push(live_entry(true, Some(now - 1.0), 100, vec![(now - 1.0, 0), (now, 100)]));
        assert!((core.tok_s(now) - 200.0).abs() < 1e-9, "the parallel rates sum");
        // nothing runs in parallel: the service's own status and rate window answer
        core.live_reqs.clear();
        {
            let mut s = core.status.lock().unwrap();
            s.busy = true;
            s.first_token = Some(now - 1.0);
            s.generated = 50;
        }
        *core.rate.lock().unwrap() = VecDeque::from([(now - 1.0, 0), (now, 50)]);
        assert!((core.tok_s(now) - 50.0).abs() < 1e-9, "the serial rate answers");
        // idle: no rate
        core.status.lock().unwrap().busy = false;
        assert_eq!(core.tok_s(now), 0.0);
    }

    /// `_tok_s_mean`: the mean since the first token, summed over the running requests; a request
    /// still reading contributes nothing; the serial case reads the service's own status.
    #[test]
    fn tok_s_mean_is_since_the_first_token() {
        let now = 1_000.0;
        let (mut core, _eng) = make_core(2, None);
        // one busy request: 200 tokens over the 10 s since its first token
        core.live_reqs.push(live_entry(true, Some(now - 10.0), 200, vec![]));
        assert!((core.tok_s_mean(now) - 20.0).abs() < 1e-9);
        // a second request adds its own mean; one still reading contributes nothing
        core.live_reqs.push(live_entry(true, Some(now - 5.0), 100, vec![]));
        core.live_reqs.push(live_entry(true, None, 0, vec![]));
        assert!((core.tok_s_mean(now) - 40.0).abs() < 1e-9);
        // the serial path: with no live requests the service's own status answers
        core.live_reqs.clear();
        {
            let mut s = core.status.lock().unwrap();
            s.busy = true;
            s.first_token = Some(now - 10.0);
            s.generated = 50;
        }
        assert!((core.tok_s_mean(now) - 5.0).abs() < 1e-9);
    }

    /// `slot_stats`: the engine's slot count and admission queue come through the seam; the serial
    /// case counts the service's own status, and a queued request adds to the depth.
    #[test]
    fn slot_stats_counts_the_running_and_the_waiting() {
        // a serial engine, busy: one slot shows, one request runs
        let (core, _eng) = make_core(0, None);
        core.status.lock().unwrap().busy = true;
        assert_eq!(core.slot_stats(), SlotStats { total: 1, active: 1, queue_depth: 0 });
        // a batch engine: the live requests run and the engine's own queue waits
        let (mut core, eng) = make_core(2, None);
        core.live_reqs.push(live_entry(true, None, 0, vec![]));
        core.live_reqs.push(live_entry(true, None, 0, vec![]));
        *eng.queue_depth.lock().unwrap() = Some(1);
        assert_eq!(core.slot_stats(), SlotStats { total: 2, active: 1, queue_depth: 1 });
        // a queued request adds to the depth
        core.status.lock().unwrap().queued = 2;
        assert_eq!(core.slot_stats(), SlotStats { total: 2, active: 1, queue_depth: 3 });
    }

    /// test_prompt_progress.py's figures: the cache counts as processed, `n_prompt` stands in for an
    /// unstated total, and the read is clamped to it.
    #[test]
    fn prompt_progress_clamps_and_stands_in() {
        // nothing said of the read: no answer
        assert_eq!(prompt_progress_view(&ProgressState::default(), Some(100)), None);
        // a RESUME-only state: the cache is all that is known; `n_prompt` stands in for the total
        let state = ProgressState { cache: Some(4), ..Default::default() };
        assert_eq!(
            prompt_progress_view(&state, Some(100)).unwrap(),
            PromptProgressView { total: 100, cache: 4, processed: 4, time_ms: 0 }
        );
        // ... and with nothing to stand in it: no answer
        assert_eq!(prompt_progress_view(&state, None), None);
        // a reading request: the cache counts as processed, and the ms truncates toward zero
        let state =
            ProgressState { cache: Some(4), read: Some(14), total: Some(14), ms: Some(70.7), ..Default::default() };
        assert_eq!(
            prompt_progress_view(&state, None).unwrap(),
            PromptProgressView { total: 14, cache: 4, processed: 14, time_ms: 70 }
        );
        // a read past the total is clamped to it
        let state = ProgressState { read: Some(200), total: Some(100), ..Default::default() };
        assert_eq!(
            prompt_progress_view(&state, None).unwrap(),
            PromptProgressView { total: 100, cache: 0, processed: 100, time_ms: 0 }
        );
    }

    /// `prompt_progress` reads the engine's state through the seam; an engine that has said nothing
    /// answers `None`.
    #[test]
    fn prompt_progress_reads_the_engine() {
        let (core, eng) = make_core(0, None);
        // an engine that has said nothing: no answer
        assert_eq!(core.prompt_progress(Some(100)), None);
        // a filled state: the figures, with `n_prompt` standing in only for an unstated total
        *eng.progress.lock().unwrap() = Some(ProgressState {
            cache: Some(4),
            read: Some(14),
            total: Some(14),
            ms: Some(70.0),
            ..Default::default()
        });
        assert_eq!(
            core.prompt_progress(None).unwrap(),
            PromptProgressView { total: 14, cache: 4, processed: 14, time_ms: 70 }
        );
        *eng.progress.lock().unwrap() = Some(ProgressState { cache: Some(4), ..Default::default() });
        assert_eq!(
            core.prompt_progress(Some(100)).unwrap(),
            PromptProgressView { total: 100, cache: 4, processed: 4, time_ms: 0 }
        );
    }

    /// `run_state`'s state machine: an idle loaded engine states `idle`; a busy request with no
    /// first token and nothing decoding is `reading`; any other busy request is `generating`; a
    /// load in progress outranks everything; a dead engine is `unloaded`; a sleeping engine is
    /// `asleep`. The request's figures read only while it runs.
    #[test]
    fn run_state_states_what_the_model_does_now() {
        let now = 1000.0;
        let (mut core, eng) = make_core(0, None);
        // a loaded, awake engine with no requests: idle, with no figures to report
        let report = core.run_state(now);
        assert_eq!(report["state"], "idle");
        for key in ["prompt_tokens", "generated", "elapsed_s", "tok_s", "phase", "prefill_tok_s_mean"] {
            assert!(report[key].is_null(), "{key} reads as null while nothing runs");
        }
        // a busy request reading its prompt: no first token, nothing decoding
        core.live_reqs.push(live_entry(true, None, 0, vec![]));
        assert_eq!(core.run_state(now)["state"], "reading");
        // its first token lands, and the request has been running for ten seconds: generating,
        // with the request's own figures and the model's rate
        *core.live_reqs[0].status.lock().unwrap() = RequestStatus {
            busy: true,
            first_token: Some(now - 1.0),
            generated: 50,
            started: now - 10.0,
            prompt_tokens: 120,
            phase: "decode".to_string(),
            ..Default::default()
        };
        let report = core.run_state(now);
        assert_eq!(report["state"], "generating");
        assert_eq!(report["prompt_tokens"], 120);
        assert_eq!(report["generated"], 50);
        assert_eq!(report["phase"], "decode");
        assert_eq!(report["elapsed_s"], 10.0);
        assert!(!report["tok_s"].is_null(), "a generating request states its rate");
        // a load in progress outranks everything
        core.loading = true;
        assert_eq!(core.run_state(now)["state"], "loading");
        core.loading = false;
        // a dead engine with nothing running: unloaded
        core.live_reqs.clear();
        *eng.alive.lock().unwrap() = Some(false);
        assert_eq!(core.run_state(now)["state"], "unloaded");
        // an alive but sleeping engine: asleep
        *eng.alive.lock().unwrap() = Some(true);
        *eng.asleep.lock().unwrap() = true;
        assert_eq!(core.run_state(now)["state"], "asleep");
    }

    /// `run_state`'s parallel reading: the newest live request's status replaces the service's own,
    /// so the figures are the newest request's — and a reply generating in one slot states
    /// `generating` even though the newest request still reads its prompt. With nothing running in
    /// parallel the service's own status states the request, and a request that never started has
    /// no elapsed time.
    #[test]
    fn run_state_reads_the_newest_live_request_and_any_decoding_slot() {
        let now = 1000.0;
        let (mut core, _eng) = make_core(0, None);
        // an earlier request generating, and the newest one still reading its prompt
        core.live_reqs.push(live_entry(true, Some(now - 2.0), 9, vec![]));
        core.live_reqs.push(live_entry(true, None, 0, vec![]));
        core.live_reqs[1].status.lock().unwrap().prompt_tokens = 77;
        let report = core.run_state(now);
        // the reply reads as generating while any slot decodes ...
        assert_eq!(report["state"], "generating");
        // ... but the figures are the newest request's own
        assert_eq!(report["prompt_tokens"], 77);
        assert_eq!(report["generated"], 0);
        // a busy request that never started has no elapsed time
        assert!(report["elapsed_s"].is_null());
        // with nothing running in parallel, the service's own status states the request
        core.live_reqs.clear();
        {
            let mut s = core.status.lock().unwrap();
            s.busy = true;
            s.first_token = None;
            s.prompt_tokens = 5;
        }
        let report = core.run_state(now);
        assert_eq!(report["state"], "reading");
        assert_eq!(report["prompt_tokens"], 5);
        assert!(report["elapsed_s"].is_null(), "started is still zero: no elapsed time");
    }

    /// test_status_endpoint.py::Status::test_idle_shows_no_phase +
    /// test_cleared_after_a_request_ends: an idle service shows no phase and no generated tokens,
    /// and the status body drops `started`/`first_token`.
    #[test]
    fn idle_shows_no_phase() {
        let (core, _eng) = make_core(0, None);
        let body = core.status_body(1000.0);
        assert_eq!(body["busy"], false);
        assert!(body["phase"].is_null());
        assert_eq!(body["generated"], 0);
        assert!(body.get("started").is_none(), "the body drops started");
        assert!(body.get("first_token").is_none(), "the body drops first_token");
        assert!(body.get("elapsed_s").is_none(), "an idle service has no elapsed time");
    }

    /// test_status_endpoint.py::Status::test_the_rate_stays_while_the_newest_reads: the shown
    /// request is the newest live one, while the rate figures belong to the service — the older
    /// request's decode keeps them alive.
    #[test]
    fn the_rate_stays_while_the_newest_reads() {
        let (mut core, _eng) = make_core(0, None);
        let now = 1000.0;
        // the older request: decoding, with a rate window
        core.live_reqs.push(LiveEntry {
            status: Arc::new(Mutex::new(RequestStatus {
                busy: true,
                phase: "answering".to_string(),
                generated: 40,
                started: now - 6.0,
                first_token: Some(now - 2.0),
                prompt_tokens: 10,
                max_tokens: 100,
                ..Default::default()
            })),
            rate: Arc::new(Mutex::new(vec![(now - 1.0, 0), (now, 50)].into())),
        });
        // the newest request: still reading its prompt
        core.live_reqs.push(LiveEntry {
            status: Arc::new(Mutex::new(RequestStatus {
                busy: true,
                phase: "reading the prompt".to_string(),
                generated: 0,
                started: now,
                first_token: None,
                prompt_tokens: 10,
                max_tokens: 100,
                ..Default::default()
            })),
            rate: Arc::new(Mutex::new(VecDeque::new())),
        });
        let body = core.status_body(now);
        assert_eq!(body["phase"], "reading the prompt", "the newest request's phase");
        assert_eq!(body["generated"], 0, "the newest request's own figures");
        assert!(
            body["tokens_per_s"].as_f64().is_some_and(|rate| rate > 0.0),
            "the service still decodes: {}",
            body["tokens_per_s"]
        );
        assert!(body["elapsed_s"].as_f64().is_some());
    }

    /// test_live_usage.py::test_v1_status: the model, the context, the concurrency, the vision and
    /// the activity blocks, with an engine that states no elastic KV and no timings.
    #[test]
    fn v1_status_states_the_model_and_context() {
        let (mut core, _eng) = make_core(1, None);
        core.requests_done = 1;
        core.totals_since = 990.0;
        let status = core.v1_status(1000.0, None);
        assert_eq!(status["service"], "basalt");
        assert_eq!(status["model"], "m");
        assert_eq!(status["context"]["max_positions"], 4096);
        assert_eq!(status["cache_max_tokens"], 4096);
        assert_eq!(status["concurrency"]["serving"], 1);
        assert_eq!(status["concurrency"]["requested"], 1, "the engine asked no slots: its serving slots stand");
        assert_eq!(status["vision"]["available"], false);
        assert_eq!(status["activity"]["in_flight"], 0);
        assert!(status["activity"]["requests"].as_i64().is_some_and(|n| n >= 1));
        assert!(status["context"]["elastic_kv_ceiling"].is_null(), "an engine without an elastic KV");
        assert!(status["last_timings"].is_null(), "no timings yet");
        assert!(status["machine"]["gpu"].is_null(), "no sampler: no machine block");
        assert!(status["machine"]["ram"].is_null());
        // the vram block: no reservation pending or applied, no error
        assert_eq!(status["vram"]["elastic"], false);
        assert!(status["vram"]["pending"].is_null());
        assert!(status["vram"]["applied"].is_null());
        assert!(status["vram"]["error"].is_null());
        assert_eq!(status["auto_load"], true, "the Rust engine seam always carries restart");
    }

    /// test_live_usage.py::test_v1_status_elastic_kv_ceiling: the ceiling is the engine's latest
    /// INFO elastic_kv_ceiling, as it moves.
    #[test]
    fn v1_status_carries_the_elastic_ceiling() {
        let (core, eng) = make_core(1, None);
        for cells in [180224i64, 179968] {
            eng.info.lock().unwrap().insert("elastic_kv_ceiling".to_string(), json!(cells));
            let status = core.v1_status(1000.0, None);
            assert_eq!(status["context"]["elastic_kv_ceiling"], cells);
        }
    }

    /// test_live_usage.py::test_v1_status_needs_no_history: the machine block rides the sampler's
    /// readings — the gpu's name and memory, and the ram's.
    #[test]
    fn v1_status_states_the_machine() {
        struct FakeGpu;
        impl crate::telemetry::GpuReader for FakeGpu {
            fn ok(&self) -> bool {
                true
            }
            fn name(&self) -> Option<String> {
                Some("card".to_string())
            }
            fn read(&self) -> crate::nvml::GpuReadings {
                crate::nvml::GpuReadings {
                    util: Some(5),
                    mem_used: Some(3 << 20),
                    mem_total: Some(8 << 30),
                    temp: Some(40),
                    power: Some(50.0),
                    ..Default::default()
                }
            }
            fn driver_version(&self) -> Option<String> {
                None
            }
            fn cuda_version(&self) -> Option<String> {
                None
            }
            fn bus_id(&self) -> Option<String> {
                None
            }
        }
        let (core, _eng) = make_core(1, None);
        let tel = crate::telemetry::Telemetry::build(Some(vec![0]), None, None, |_| Box::new(FakeGpu));
        // the sampler reads once at start; wait for its first sample
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while tel
            .current()
            .0
            .get("gpus")
            .and_then(Value::as_array)
            .map_or(true, |gpus| gpus.is_empty())
        {
            assert!(std::time::Instant::now() < deadline, "the sampler never read");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let status = core.v1_status(1000.0, Some(&tel));
        assert_eq!(status["machine"]["gpu"]["name"], "card");
        assert_eq!(status["machine"]["gpu"]["used_mib"].as_f64(), Some(3.0));
        assert_eq!(status["machine"]["gpu"]["total_mib"].as_f64(), Some(8192.0));
        let ram = status["machine"]["ram"].as_object().expect("the sampler states a ram total");
        assert!(ram.contains_key("used_gib") && ram.contains_key("total_gib"));
        tel.stop();
    }

    /// test_kv_metrics.py::Server::test_kv_cells_of_a_running_request: the cells in use are the
    /// running requests' contexts; a preempted request's cells are in RAM and an idle slot's
    /// conversation is a cache that gives way — neither counts.
    #[test]
    fn kv_cells_of_a_running_request() {
        let (core, eng) = make_core(2, None);
        eng.info.lock().unwrap().insert("elastic_kv_ceiling".to_string(), json!(180224));
        let rows = vec![
            json!({ "is_processing": true, "state": "decoding", "ctx_used": 100 }),
            json!({ "is_processing": true, "state": "preempted", "ctx_used": 50 }),
            json!({ "is_processing": false, "state": "idle", "ctx_used": 30 }),
        ];
        let cells = core.kv_cells(Some(&rows), None);
        assert_eq!(cells.used_tokens, 100);
        assert_eq!(cells.capacity_tokens, Some(180224));
        // an engine that states no ceiling reads as none
        let (core, _eng) = make_core(2, None);
        let cells = core.kv_cells(Some(&rows), None);
        assert_eq!(cells.capacity_tokens, None);
    }

    /// test_prometheus.py's snapshot keys: the four histograms as their `(buckets, counts, sum,
    /// count)` tuples and the counters as they stand; the engine's own figures merge over them.
    #[test]
    fn prom_snapshot_states_the_counters() {
        let (core, _eng) = make_core(1, None);
        let snap = core.prom_snapshot();
        for key in ["ttft", "e2e", "tpot", "queue"] {
            let hist = snap.get(key).and_then(Value::as_array).unwrap_or_else(|| panic!("{key}"));
            assert_eq!(hist.len(), 4, "{key} is (buckets, counts, sum, count)");
        }
        assert!(snap["kv_refused"].is_object());
        assert!(snap["finished"].is_object());
        assert_eq!(snap["drafts_offered"], 0);
        assert_eq!(snap["drafts_accepted"], 0);
        // no console, no conversation totals, no preemptions: none of those keys ride
        assert!(snap.get("expert_lookups").is_none());
        assert!(snap.get("conversation_totals").is_none());
        assert!(snap.get("preemptions").is_none());
    }

    /// test_prometheus.py's engine-scoped keys: the console's prom_totals, the conversation totals
    /// and the preemption clock merge over the counters.
    #[test]
    fn prom_snapshot_carries_the_engine_facts() {
        let (core, eng) = make_core(1, None);
        *eng.console.lock().unwrap() = Some(Arc::new(ConsoleLines::new()));
        *eng.preempts.lock().unwrap() = Some(PreemptClock::new());
        *eng.conv_totals.lock().unwrap() = Some(ConversationTotals {
            restores: 3,
            restored_tokens: 30,
            restored_ms: 1.5,
        });
        eng.info.lock().unwrap().insert("preemptions".to_string(), json!(2));
        let snap = core.prom_snapshot();
        // a fresh console states nulls for both of its keys, and they ride
        assert!(snap.get("expert_lookups").is_some());
        assert!(snap.get("accept_pos").is_some());
        assert_eq!(snap["conversation_totals"]["restores"], 3);
        assert_eq!(snap["conversation_totals"]["restored_tokens"], 30);
        let pre = snap.get("preemptions").expect("a batch scheduler that preempts");
        assert_eq!(pre["count"], 2);
        assert!(pre["seconds"].as_f64().is_some());
    }

    /// The slot table: the oldest running request takes row 0 and keeps it; the engine's INFO word
    /// marks another slot preempted; nothing waits.
    #[test]
    fn slot_table_states_the_rows_and_queue() {
        let (mut core, eng) = make_core(2, None);
        eng.info.lock().unwrap().insert("preempted_slots".to_string(), json!("1"));
        core.live_reqs.push(LiveEntry {
            status: Arc::new(Mutex::new(RequestStatus {
                busy: true,
                phase: "reading the prompt".to_string(),
                prompt_tokens: 10,
                max_tokens: 100,
                started: 990.0,
                api: "chat".to_string(),
                model: "m".to_string(),
                thread: 7,
                ..Default::default()
            })),
            rate: Arc::new(Mutex::new(VecDeque::new())),
        });
        let (rows, queue) = core.slot_table(1000.0);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["is_processing"], true);
        assert_eq!(rows[0]["state"], "prefill");
        assert_eq!(rows[0]["prompt_tokens"], 10);
        assert_eq!(rows[0]["started"], 990.0);
        assert_eq!(rows[0]["ctx_used"], 10, "the request's own context");
        assert_eq!(rows[1]["state"], "preempted", "its cells wait in RAM");
        assert_eq!(rows[1]["is_processing"], false);
        assert!(queue.is_empty());
    }

    /// The engine's own slot view decides which request runs where: the request runs in the
    /// engine's slot, and an idle row shows what its slot holds.
    #[test]
    fn slot_table_follows_the_engine_slot_view() {
        let (mut core, eng) = make_core(2, None);
        // the engine says thread 7 runs in slot 1
        *eng.slot_view.lock().unwrap() = Some(vec![
            SlotView { owner: None, held: 0 },
            SlotView { owner: Some(7), held: 42 },
        ]);
        core.live_reqs.push(LiveEntry {
            status: Arc::new(Mutex::new(RequestStatus {
                busy: true,
                prompt_tokens: 10,
                started: 990.0,
                thread: 7,
                ..Default::default()
            })),
            rate: Arc::new(Mutex::new(VecDeque::new())),
        });
        let (rows, _queue) = core.slot_table(1000.0);
        assert_eq!(rows[0]["is_processing"], false);
        assert_eq!(rows[0]["ctx_used"], 0, "the idle row shows what its slot holds");
        assert_eq!(rows[1]["is_processing"], true);
        assert_eq!(rows[1]["ctx_used"], 10, "the request's own context");
        // the assignment writes back to the shared status, as Python's `st["slot"] = ...` does
        assert_eq!(core.live_reqs[0].status.lock().unwrap().slot, Some(1));
    }

    /// The metrics contract: the console's key set, with the engine's facts, the live state, the
    /// recent requests and the machine's history.
    #[test]
    fn metrics_states_the_contract() {
        let (mut core, _eng) = make_core(1, None);
        core.requests_done = 2;
        core.totals_since = 900.0;
        let report = core.metrics(1000.0, false, None);
        for key in [
            "engine", "live", "requests", "best", "experts_map", "gaps", "started", "totals",
            "conversation", "hardware", "hardware_static", "history",
        ] {
            assert!(report.get(key).is_some(), "missing {key}");
        }
        assert_eq!(report["engine"]["model"], "m");
        assert_eq!(report["engine"]["max_context"], 4096);
        assert_eq!(report["started"], 900);
        assert_eq!(report["totals"]["requests"], 2);
        assert_eq!(report["totals"]["since"], 900);
        assert!(report.get("slots").is_none(), "without slots");
        assert!(report["live"]["slots"].is_object());
        assert!(report["live"]["kv"].is_object());
        assert!(report["live"]["queue"].is_array());
        assert!(report["requests"].is_array());
        // with slots: the rows ride
        let report = core.metrics(1000.0, true, None);
        assert!(report["slots"].is_array());
    }

    /// The sampler's speeds for this model: the decode rate over the window and every slot's rate.
    #[test]
    fn telemetry_extra_states_the_speeds() {
        let (mut core, _eng) = make_core(1, None);
        let now = 1000.0;
        core.live_reqs.push(LiveEntry {
            status: Arc::new(Mutex::new(RequestStatus {
                busy: true,
                first_token: Some(now - 2.0),
                generated: 40,
                ..Default::default()
            })),
            rate: Arc::new(Mutex::new(vec![(now - 1.0, 0), (now, 50)].into())),
        });
        let extra = core.telemetry_extra(now);
        assert!(extra["tok_s"].as_f64().is_some_and(|rate| rate > 0.0));
        let slots = extra["slot_tok_s"].as_array().expect("one row per slot");
        assert_eq!(slots.len(), 1);
        assert!(slots[0].as_f64().is_some_and(|rate| rate > 0.0));
        // no request reading its prompt: the prefill mean reads 0.0
        assert_eq!(extra["prefill_tok_s_mean"].as_f64(), Some(0.0));
    }

    /// The vram state: the pending reservation, the applied figure (an empty dict is falsy) and the
    /// last error.
    #[test]
    fn vram_state_states_the_reserve() {
        let (core, _eng) = make_core(1, None);
        let state = core.vram_state();
        assert!(state["pending"].is_null());
        assert!(state["applied"].is_null());
        assert!(state["error"].is_null());
        // an applied reservation rides; an empty one is Python's falsy and reads as none
        core.vram_cv.set_applied(Some(serde_json::Map::from_iter([(
            "reserve_mib".to_string(),
            json!(512),
        )])));
        assert_eq!(core.vram_state()["applied"]["reserve_mib"], 512);
        core.vram_cv.set_applied(Some(serde_json::Map::new()));
        assert!(core.vram_state()["applied"].is_null(), "an empty dict is falsy");
        core.vram_cv.set_error(Some("no room".to_string()));
        assert_eq!(core.vram_state()["error"], "no room");
    }
}