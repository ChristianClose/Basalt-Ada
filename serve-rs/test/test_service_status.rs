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
