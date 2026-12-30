use super::*;

#[test]
fn start_up_and_monitoring_lines_are_never_replies() {
    assert_eq!(route("auto flags: x\n", 3), Route::Auto);
    assert_eq!(route("INFO batch_slots=3\n", 3), Route::Info);
    assert_eq!(route("XSLOT 0 1 2 3 4 5 6 7/8\n", 3), Route::Console);
    assert_eq!(route("XMAP experts 10 2 3\n", 3), Route::Console);
    assert_eq!(route("XGAP v=1 enabled=1\n", 3), Route::Console);
    assert_eq!(route("CONV restored=4 restored_ms=1.5\n", 3), Route::Conversation);
    assert_eq!(route("TRACE on\n", 3), Route::Trace);
    assert_eq!(route("CACHE cleared\n", 3), Route::Cache);
}

#[test]
fn prompt_answers_and_heartbeats_have_their_own_queues() {
    assert_eq!(route("PROMPT 1 128\n", 3), Route::Prompt);
    assert_eq!(route("PROMPT ERR overflow\n", 3), Route::Prompt);
    assert_eq!(route("WAIT room\n", 3), Route::Wait);
}

#[test]
fn a_slot_line_goes_to_its_slot_and_a_bdone_releases_the_room_wait() {
    assert_eq!(route("BT 0 11 22\n", 3), Route::Slot { slot: 0, done: false });
    assert_eq!(route("BP 2 0.5\n", 3), Route::Slot { slot: 2, done: false });
    assert_eq!(
        route("BDONE 1 stop 12.5 40\n", 3),
        Route::Slot { slot: 1, done: true }
    );
    // A \r\n line is normalised before routing, as the reader does.
    assert_eq!(route("BT 0 11 22\r\n", 3), Route::Slot { slot: 0, done: false });
}

#[test]
fn a_slot_line_naming_no_such_slot_falls_through_to_the_control_lines() {
    // Out of range, non-numeric, and missing slots all become control lines, never an error.
    assert_eq!(route("BT 9 11\n", 3), Route::Control);
    assert_eq!(route("BT x 11\n", 3), Route::Control);
    assert_eq!(route("BT\n", 3), Route::Control);
    // With no slots at all, every slot line is a control line.
    assert_eq!(route("BT 0 11\n", 0), Route::Control);
    assert_eq!(route("BDONE 0 stop 1.0\n", 0), Route::Control);
}

#[test]
fn a_fatal_verifier_line_ends_the_run_with_its_note() {
    assert_eq!(
        route("ERR verify: timed out at layer 3\n", 3),
        Route::Fatal("unrecoverable verification failure: verify: timed out at layer 3".to_string())
    );
    assert_eq!(
        route("ERR verify batch: an earlier window never finished\n", 3),
        Route::Fatal(
            "unrecoverable verification failure: verify batch: an earlier window never finished"
                .to_string()
        )
    );
    // A plain ERR is a control line, not a fatal one.
    assert_eq!(route("ERR something else\n", 3), Route::Control);
}

#[test]
fn the_request_protocol_lines_are_control_lines() {
    for line in [
        "T 11\n",
        "DONE 1 10 1.0 2.0 stop\n",
        "PP 10 100 5.0\n",
        "PL 10 100 5.0 20.0\n",
        "RESUME 42\n",
        "REUSED 7\n",
        "PMATCH 1 5:5 0:0 0:0\n",
        "BADM 1\n",
        "BWAIT 1\n",
        "YIELDED 1\n",
    ] {
        assert_eq!(route(line, 3), Route::Control, "line {line:?}");
    }
}

#[test]
fn info_facts_accumulate_and_the_preempt_clock_notes_the_scheduler() {
    let mut state = EngineRunState::new(false);
    let line = "INFO running=3 preempted=2 batch_slots=4\n";
    let routed = route(line, 4);
    state.apply(&routed, line, 4, 100.0);
    assert_eq!(state.info.get("running"), Some(&InfoFact::Int(3)));
    assert_eq!(state.info.get("batch_slots"), Some(&InfoFact::Int(4)));
    // the preempt clock counts 2 slot-seconds from now=100
    assert!((state.preempts.seconds_at(102.0) - 4.0).abs() < 1e-9);
}

#[test]
fn a_second_preempted_line_closes_the_first_stretch() {
    let mut state = EngineRunState::new(false);
    let first = "INFO preempted=2\n";
    state.apply(&route(first, 4), first, 4, 100.0);
    let second = "INFO preempted=0\n";
    state.apply(&route(second, 4), second, 4, 105.0);
    // the first stretch: 2 slots x (105 - 100) = 10 slot-seconds; then none are preempted
    assert!((state.preempts.seconds_at(105.0) - 10.0).abs() < 1e-9);
}

#[test]
fn conv_facts_accumulate_and_a_restore_adds_to_the_totals() {
    let mut state = EngineRunState::new(false);
    let line = "CONV parked=1 bytes=2048 retained=5 restored=3 restored_ms=1.5\n";
    state.apply(&route(line, 4), line, 4, 0.0);
    assert_eq!(state.conversation.get("parked"), Some(&serde_json::json!(1)));
    assert_eq!(state.conversation.get("restored"), Some(&serde_json::json!(3)));
    let totals = state.conversation_totals.as_ref().unwrap();
    assert_eq!(totals.restores, 1);
    assert_eq!(totals.restored_tokens, 3);
    assert!((totals.restored_ms - 1.5).abs() < 1e-9);
    // a second restore accumulates onto the first
    let second = "CONV restored=4 restored_ms=2.0\n";
    state.apply(&route(second, 4), second, 4, 0.0);
    let totals = state.conversation_totals.as_ref().unwrap();
    assert_eq!(totals.restores, 2);
    assert_eq!(totals.restored_tokens, 7);
    assert!((totals.restored_ms - 3.5).abs() < 1e-9);
}

#[test]
fn a_conv_line_without_a_restore_does_not_touch_the_totals() {
    let mut state = EngineRunState::new(false);
    let line = "CONV parked=1 bytes=2048\n";
    state.apply(&route(line, 4), line, 4, 0.0);
    assert_eq!(state.conversation.get("parked"), Some(&serde_json::json!(1)));
    assert!(state.conversation_totals.is_none());
}

#[test]
fn a_fatal_line_records_its_note_and_ends_the_run() {
    let mut state = EngineRunState::new(false);
    let line = "ERR verify: timed out at layer 3\n";
    let routed = route(line, 4);
    state.apply(&routed, line, 4, 0.0);
    assert_eq!(
        state.silent_note.as_deref(),
        Some("unrecoverable verification failure: verify: timed out at layer 3")
    );
    assert!(state.ended);
}

#[test]
fn a_wait_heartbeat_is_shared_progress() {
    let mut state = EngineRunState::new(false);
    let line = "WAIT room\n";
    state.apply(&route(line, 4), line, 4, 42.0);
    assert_eq!(state.batch_progress, 42.0);
}

#[test]
fn only_a_token_bearing_bt_or_a_bdone_is_shared_progress() {
    let mut state = EngineRunState::new(false);
    // a token-bearing BT window is progress, but no slot ended
    let bt = "BT 0 11 22\n";
    state.apply(&route(bt, 4), bt, 4, 10.0);
    assert_eq!(state.batch_progress, 10.0);
    assert_eq!(state.slot_ends, 0);
    // a BP logprob line and an empty BT are not progress
    let bp = "BP 0 0.5\n";
    state.apply(&route(bp, 4), bp, 4, 20.0);
    assert_eq!(state.batch_progress, 10.0, "BP is not shared progress");
    let empty_bt = "BT 0\n";
    state.apply(&route(empty_bt, 4), empty_bt, 4, 30.0);
    assert_eq!(state.batch_progress, 10.0, "an empty BT is not shared progress");
    // a BDONE is progress and ends a slot (it releases a KV-room wait)
    let bdone = "BDONE 0 stop 1.0\n";
    state.apply(&route(bdone, 4), bdone, 4, 40.0);
    assert_eq!(state.batch_progress, 40.0);
    assert_eq!(state.slot_ends, 1);
}

#[test]
fn with_no_slots_a_slot_line_is_not_shared_progress() {
    let mut state = EngineRunState::new(false);
    let bt = "BT 0 11 22\n";
    state.apply(&route(bt, 0), bt, 0, 10.0);
    assert_eq!(state.batch_progress, 0.0, "with no slots there is no per-slot progress");
}

#[test]
fn the_end_of_output_records_the_engine_last_error() {
    let mut state = EngineRunState::new(false);
    state.finish(Some("ERR context overflow at 4096\n"));
    assert!(state.ended);
    assert_eq!(state.last_err.as_deref(), Some("context overflow at 4096"));
    // a non-ERR last line records nothing
    let mut clean = EngineRunState::new(false);
    clean.finish(Some("DONE 1 10 1.0 stop\n"));
    assert!(clean.ended);
    assert!(clean.last_err.is_none());
    // no last line at all
    let mut silent = EngineRunState::new(false);
    silent.finish(None);
    assert!(silent.ended);
    assert!(silent.last_err.is_none());
}

#[test]
fn note_load_replaces_the_load_status() {
    let mut state = EngineRunState::new(false);
    assert!(state.load_status.is_object());
    state.note_load(serde_json::json!({"phase": "loading"}));
    assert_eq!(state.load_status, serde_json::json!({"phase": "loading"}));
}

#[test]
fn the_queue_is_fifo_and_its_eof_sentinel_is_an_item() {
    let q = Queue::new();
    assert_eq!(q.get_nowait(), Err(QueueEmpty), "an empty queue is empty, not EOF");
    q.put_line("a\n");
    q.put_line("b\n");
    q.put_eof(); // the EOF sentinel is an item, distinct from empty
    assert_eq!(q.get_nowait(), Ok(QueueItem::Line("a\n".to_string())));
    assert_eq!(q.get_nowait(), Ok(QueueItem::Line("b\n".to_string())));
    assert_eq!(q.get_nowait(), Ok(QueueItem::Eof));
    assert_eq!(q.get_nowait(), Err(QueueEmpty));
}

#[test]
fn get_blocks_until_a_line_arrives() {
    let q = std::sync::Arc::new(Queue::new());
    let producer = std::sync::Arc::clone(&q);
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(10));
        producer.put_line("hello\n");
    });
    assert_eq!(q.get(), QueueItem::Line("hello\n".to_string()));
}

#[test]
fn get_timeout_gives_up_on_an_empty_queue_and_returns_a_late_line() {
    let q = Queue::new();
    assert_eq!(
        q.get_timeout(Duration::from_millis(10)),
        Err(QueueEmpty),
        "an empty queue times out"
    );
    let late = std::sync::Arc::new(Queue::new());
    let producer = std::sync::Arc::clone(&late);
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(5));
        producer.put_line("late\n");
    });
    assert_eq!(
        late.get_timeout(Duration::from_secs(5)),
        Ok(QueueItem::Line("late\n".to_string()))
    );
}

#[test]
fn the_wake_sentinel_wakes_a_blocked_get_without_carrying_a_line() {
    let q = std::sync::Arc::new(Queue::new());
    // A blocked get is woken by the wake sentinel, which carries no line (Python's `_WAKE`).
    let waker = std::sync::Arc::clone(&q);
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(10));
        waker.wake();
    });
    assert_eq!(q.get(), QueueItem::Wake);
    // the wake sentinel is an item in FIFO order, distinct from a line and from EOF
    let q2 = Queue::new();
    q2.put_line("before\n");
    q2.wake();
    q2.put_eof();
    assert_eq!(q2.get_nowait(), Ok(QueueItem::Line("before\n".to_string())));
    assert_eq!(q2.get_nowait(), Ok(QueueItem::Wake));
    assert_eq!(q2.get_nowait(), Ok(QueueItem::Eof));
}

fn drain(q: &Queue) -> Vec<QueueItem> {
    let mut items = Vec::new();
    while let Ok(item) = q.get_nowait() {
        let is_eof = item == QueueItem::Eof;
        items.push(item);
        if is_eof {
            break;
        }
    }
    items
}

#[test]
fn the_reader_routes_each_line_and_publishes_eof_to_every_queue() {
    let queues = Queues::new(2);
    let state = Mutex::new(EngineRunState::new(false));
    let mut terminated = 0;
    let outcome = run_reader(
        [
            "INFO batch_slots=2\n",
            "TRACE on\n",
            "CACHE cleared\n",
            "PROMPT 1 128\n",
            "T 11\n",
            "BT 0 11 22\n",
            "BDONE 0 stop 1.0\n",
            "DONE 1 10 1.0 stop\n",
        ]
        .into_iter()
        .map(String::from),
        &queues,
        &state,
        &mut None,
        &mut || terminated += 1,
    );
    assert!(!outcome.fatal);
    assert_eq!(terminated, 0);
    // each answer queue carries its line, then the EOF sentinel
    assert_eq!(
        drain(&queues.trace_q),
        vec![QueueItem::Line("TRACE on\n".to_string()), QueueItem::Eof]
    );
    assert_eq!(
        drain(&queues.cache_q),
        vec![QueueItem::Line("CACHE cleared\n".to_string()), QueueItem::Eof]
    );
    assert_eq!(
        drain(&queues.prompt_q),
        vec![QueueItem::Line("PROMPT 1 128\n".to_string()), QueueItem::Eof]
    );
    // T and DONE are control lines; BT and BDONE go to slot 0's queue
    assert_eq!(
        drain(&queues.lines),
        vec![
            QueueItem::Line("T 11\n".to_string()),
            QueueItem::Line("DONE 1 10 1.0 stop\n".to_string()),
            QueueItem::Eof
        ]
    );
    assert_eq!(
        drain(&queues.slot_q[0]),
        vec![
            QueueItem::Line("BT 0 11 22\n".to_string()),
            QueueItem::Line("BDONE 0 stop 1.0\n".to_string()),
            QueueItem::Eof
        ]
    );
    assert_eq!(
        drain(&queues.slot_q[1]),
        vec![QueueItem::Eof],
        "an idle slot still gets EOF"
    );
    // the INFO line updated the state but was queued nowhere
    let st = state.lock().unwrap();
    assert_eq!(st.info.get("batch_slots"), Some(&InfoFact::Int(2)));
    assert_eq!(st.slot_ends, 1, "the BDONE ended a slot");
    assert!(st.ended);
}

#[test]
fn a_fatal_line_terminates_the_engine_and_stops_before_the_trailing_done() {
    let queues = Queues::new(1);
    let state = Mutex::new(EngineRunState::new(false));
    let mut terminated = 0;
    let outcome = run_reader(
        [
            "T 11\n",
            "ERR verify: timed out at layer 3\n",
            "DONE 1 10 1.0 stop\n", // after the fatal line: never read
        ]
        .into_iter()
        .map(String::from),
        &queues,
        &state,
        &mut None,
        &mut || terminated += 1,
    );
    assert!(outcome.fatal);
    assert_eq!(terminated, 1);
    assert_eq!(
        outcome.last_line.as_deref(),
        Some("ERR verify: timed out at layer 3\n")
    );
    let st = state.lock().unwrap();
    assert!(st.ended);
    assert_eq!(
        st.silent_note.as_deref(),
        Some("unrecoverable verification failure: verify: timed out at layer 3")
    );
    assert_eq!(
        st.last_err.as_deref(),
        Some("verify: timed out at layer 3"),
        "the fatal ERR line is the engine's last error"
    );
    // the line before the fatal was queued; the trailing DONE was not; EOF follows
    assert_eq!(
        drain(&queues.lines),
        vec![QueueItem::Line("T 11\n".to_string()), QueueItem::Eof]
    );
}

#[test]
fn the_reader_logs_the_lines_it_does_not_parse() {
    let queues = Queues::new(0);
    let state = Mutex::new(EngineRunState::new(false));
    // A log that records into a shared buffer, so the test can read what was logged back out of
    // the `Box<dyn Write>` the reader holds.
    struct SharedLog(std::sync::Arc<std::sync::Mutex<String>>);
    impl Write for SharedLog {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().push_str(&String::from_utf8_lossy(buf));
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let recorded = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
    let mut log: Option<Box<dyn Write>> = Some(Box::new(SharedLog(std::sync::Arc::clone(&recorded))));
    let mut terminated = || {};
    run_reader(
        ["a device-side trap\n", "READY 4096 can_stop\n"]
            .into_iter()
            .map(String::from),
        &queues,
        &state,
        &mut log,
        &mut terminated,
    );
    let logged = recorded.lock().unwrap().clone();
    assert!(
        logged.contains("a device-side trap\n"),
        "the unparsed line is logged as it came: {logged:?}"
    );
    assert!(!logged.contains("READY"), "a protocol line is not logged: {logged:?}");
}

// -- The EngineRun umbrella: the child-state single source of truth -------------------------

/// A stdin sink a test reads back after the run wrote to it.
struct SharedSink(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

impl Write for SharedSink {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// A child whose liveness a test flips; `terminate` is how the run would end it.
struct FakeProc(std::sync::Arc<std::sync::atomic::AtomicBool>);

impl EngineProc for FakeProc {
    fn alive(&self) -> bool {
        self.0.load(std::sync::atomic::Ordering::SeqCst)
    }
    fn terminate(&self) {
        self.0.store(false, std::sync::atomic::Ordering::SeqCst);
    }
    fn kill(&self) {
        self.0.store(false, std::sync::atomic::Ordering::SeqCst);
    }
    fn wait(&self, _timeout: Duration) -> bool {
        true
    }
}

/// A run with a child attached, returning the run, the stdin sink and the child's liveness flag.
fn attached_run(
    slots: usize,
    child_up: bool,
) -> (
    EngineRun,
    std::sync::Arc<std::sync::Mutex<Vec<u8>>>,
    std::sync::Arc<std::sync::atomic::AtomicBool>,
) {
    let sink = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let child_up = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(child_up));
    let mut run = EngineRun::new(false, slots);
    run.attach(
        Box::new(SharedSink(std::sync::Arc::clone(&sink))),
        Box::new(FakeProc(std::sync::Arc::clone(&child_up))),
    );
    (run, sink, child_up)
}

#[test]
fn a_fresh_run_holds_its_state_and_its_queues() {
    let run = EngineRun::new(false, 2);
    assert!(!run.state().lock().unwrap().ended, "a fresh launch has not ended");
    assert_eq!(run.queues().slot_q.len(), 2, "one queue per batch slot");
    run.lines().put_line("DONE 1 10 1.0");
    assert_eq!(
        run.lines().get_nowait().unwrap(),
        QueueItem::Line("DONE 1 10 1.0".to_string()),
        "the control-line queue carries the request's lines"
    );
    assert!(
        run.queues().prompt_q.get_nowait().is_err(),
        "the prompt queue is a different queue"
    );
}

#[test]
fn write_stdin_writes_the_payload_under_the_lock() {
    let (run, sink, _child_up) = attached_run(0, true);
    run.write_stdin("GEN 8 1,2,3\n").unwrap();
    assert_eq!(*sink.lock().unwrap(), b"GEN 8 1,2,3\n".to_vec());
}

#[test]
fn write_stdin_without_a_child_is_the_engine_death_error() {
    let run = EngineRun::new(false, 0);
    let err = run.write_stdin("GEN 8\n").unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::BrokenPipe);
}

#[test]
fn alive_tracks_the_child_and_the_launch() {
    let (run, _sink, child_up) = attached_run(0, true);
    assert!(run.alive(), "an attached, running child on a live launch is alive");

    child_up.store(false, std::sync::atomic::Ordering::SeqCst);
    assert!(!run.alive(), "a child that has exited is not alive");
    child_up.store(true, std::sync::atomic::Ordering::SeqCst);

    run.state().lock().unwrap().ended = true;
    assert!(!run.alive(), "a launch whose output ended is not alive");

    let detached = EngineRun::new(false, 0);
    assert!(!detached.alive(), "a launch with no child attached is not alive");
}
