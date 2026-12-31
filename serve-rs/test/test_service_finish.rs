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

#[test]
fn share_model_state_shares_totals_history_and_last_timings_across_replicas() {
    let (mut primary, _e1) = make_core(0);
    let (mut replica, _e2) = make_core(0);
    primary.gpu_index = 0;
    replica.gpu_index = 1;
    replica.share_model_state(&mut primary);
    assert_eq!(primary.pool_gpu, Some(0));
    assert_eq!(replica.pool_gpu, Some(1));
    assert!(Arc::ptr_eq(&primary.status_lock, &replica.status_lock));

    let st = Arc::new(Mutex::new(RequestStatus::default()));
    let rate = Arc::new(Mutex::new(VecDeque::new()));
    let ids = vec![1u32, 2, 3];
    replica.start_request(&st, &rate, false, 1, "/v1/chat/completions", &ids, 100, None);
    replica.settle_request(
        &st,
        false,
        "/v1/chat/completions",
        &ids,
        7,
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

    let shared = primary.pool_accounting.as_ref().expect("primary shares accounting");
    let acc = shared.lock().unwrap();
    assert_eq!(acc.requests_done, 1);
    assert_eq!(acc.totals.get("written").and_then(Value::as_i64), Some(7));
    assert_eq!(acc.history.len(), 1);
    assert_eq!(acc.history[0].gpu, Some(1));
    drop(acc);

    let p_metrics = primary.metrics(1010.0, false, None);
    assert_eq!(p_metrics["totals"]["requests"], serde_json::json!(1));
    assert_eq!(p_metrics["totals"]["written"], serde_json::json!(7));
    assert_eq!(p_metrics["requests"].as_array().unwrap().len(), 1);
}
