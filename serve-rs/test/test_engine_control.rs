use super::*;
use crate::engine_run::{Queue, QueueItem};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// A fake clock (Python's `FakeClock`): a shared reading the tests move forward by hand, so the
/// deadline logic runs with no real sleeps.
#[derive(Clone)]
struct FakeClock(Rc<RefCell<f64>>);

impl FakeClock {
    fn new(now: f64) -> Self {
        FakeClock(Rc::new(RefCell::new(now)))
    }

    fn tick(&self, seconds: f64) {
        *self.0.borrow_mut() += seconds;
    }

    fn now(&self) -> f64 {
        *self.0.borrow()
    }

    fn closure(&self) -> Box<dyn Fn() -> f64> {
        let cell = self.0.clone();
        Box::new(move || *cell.borrow())
    }
}

fn deadline(clock: &FakeClock, silence: f64, prompt_len: i64) -> ProgressDeadline {
    ProgressDeadline::with_clock(silence, prompt_len, clock.closure())
}

#[test]
fn pp_advances_only_past_the_high_water_position() {
    let clock = FakeClock::new(1000.0);
    let mut d = deadline(&clock, 10.0, 0);
    assert!(d.pp(100, 0.0));
    assert_eq!(d.progress_at, 1000.0);
    d.advance(None); // a known moment; the next PP must move past 100
    assert!(!d.pp(100, 0.0), "the same position is not progress");
    assert!(!d.pp(50, 0.0), "a lower position is not progress");
    assert!(!d.pp(100, 0.0), "alternating back to the high-water position is not progress");
    assert!(d.pp(150, 0.0));
    assert!(!d.pp(100, 0.0));
    assert!(!d.pp(150, 0.0));
}

#[test]
fn pp_gives_the_next_chunk_its_own_allowance() {
    let clock = FakeClock::new(1000.0);
    let mut d = deadline(&clock, 10.0, 0);
    clock.tick(1.0);
    d.pp(1000, 100.0); // 10 s at 100 tok/s x PP_SLACK 3 = 30 s
    assert_eq!(d.allow, 30.0);
    d.pp(1100, 100.0); // 1 s x 3 = 3 s: the 10 s silence wins
    assert_eq!(d.allow, 10.0);
    let mut small = deadline(&clock, 1.0, 0);
    small.pp(1000, 100.0); // the 30 s chunk allowance beats the 1 s silence
    assert_eq!(small.allow, 30.0);
}

#[test]
fn pl_advances_only_past_the_high_water_position() {
    let clock = FakeClock::new(1000.0);
    let mut d = deadline(&clock, 10.0, 0);
    assert!(d.live(100, Some(8000)));
    assert!(!d.live(100, Some(8000)), "an identical display is not progress");
    assert!(!d.live(50, Some(8000)), "a backward display is not progress");
    assert!(d.live(200, Some(8000)));
    assert!(!d.live(100, Some(8000)));
    assert!(!d.live(200, Some(8000)), "alternating back to the high-water position is not progress");
    assert!(d.live(300, Some(8000)), "a valid next position is progress");
    assert!(d.live(400, Some(8000)), "a new chunk continues the absolute position");
}

#[test]
fn pt_resume_token_and_window() {
    let clock = FakeClock::new(1000.0);
    let mut d = deadline(&clock, 10.0, 0);
    assert!(d.pt(500, 64));
    assert!(!d.pt(500, 64), "a repeated PT is not progress");
    assert!(!d.pt(500, 128), "the same token count with another max_new is not prompt progress");
    assert!(d.pt(501, 64), "a new tokenization is progress");
    assert!(!d.pt(500, 64), "alternating back to a smaller PT is not progress");
    assert!(!d.pt(501, 64), "a repeated high-water PT is not progress");
    assert!(!d.pt(400, 64), "a decreasing PT is not progress");
    assert!(!d.resume(0), "a zero reused prefix says nothing new");
    assert!(d.resume(100));
    assert!(!d.resume(100), "a repeated RESUME is not progress");
    assert!(!d.resume(50), "a smaller reused prefix is not progress");
    assert!(!d.window(0), "a window with no tokens is not progress");
    assert!(d.window(1));
    assert!(d.token());
}

#[test]
fn allowance_boundaries() {
    let clock = FakeClock::new(1000.0);
    let d = deadline(&clock, 2.0, 32768);
    assert!((d.allow - (2.0 + 32768.0 / 50.0)).abs() < 1e-9);
    assert!(!d.expired(clock.now() + d.allow - 0.01, 0.0));
    assert!(d.expired(clock.now() + d.allow, 0.0));
    let off = deadline(&clock, 0.0, 0);
    assert!(!off.expired(clock.now() + 10_000.0, 0.0));
    assert_eq!(off.wait(clock.now(), 0.0, WAIT_CAP_S), 0.5);
}

#[test]
fn another_slots_finished_window_is_progress_while_this_request_waits() {
    let clock = FakeClock::new(1000.0);
    let d = deadline(&clock, 1.0, 0);
    clock.tick(1.4); // past this request's own allowance
    assert!(d.expired(clock.now(), 0.0));
    let other = clock.now() - 0.2; // another slot's window ended inside the wait
    assert!(!d.expired(clock.now(), other));
    assert_eq!(d.deadline(other), other + d.allow);
}

#[test]
fn a_zero_silence_deadline_never_expires_and_waits_the_cap() {
    let clock = FakeClock::new(1000.0);
    let mut d = deadline(&clock, 0.0, 4096);
    assert_eq!(d.allow, 0.0, "no silence means no allowance, whatever the prompt length");
    assert!(!d.expired(clock.now() + 10_000.0, 0.0));
    assert_eq!(d.wait(clock.now(), 0.0, WAIT_CAP_S), WAIT_CAP_S);
    // progress still moves it, it just never expires
    assert!(d.token());
    assert_eq!(d.allow, 0.0);
}

#[test]
fn new_runs_on_a_monotonic_clock() {
    let d = ProgressDeadline::new(5.0, 100);
    // allow = 5 + 100/50 = 7; the monotonic clock only ever moves forward.
    assert!((d.allow - 7.0).abs() < 1e-9);
    let then = d.now();
    assert!(then >= 0.0);
    assert!(d.progress_at <= then);
}

#[test]
fn slot_progress_is_only_a_token_bearing_bt_or_a_bdone() {
    assert!(!slot_progress("BP 0 1 2"), "BP carries logprobs, not a window");
    assert!(!slot_progress("BT 0"), "an empty BT carries no tokens");
    assert!(!slot_progress("INFO waiting"));
    assert!(slot_progress("BT 0 90"));
    assert!(slot_progress("BDONE 0 10 stop"));
}

/// A fixed or endless line backlog (Python's `FakeQueue`): `get` advances the clock by `tick`, so
/// the deadline expires deterministically with no real sleeps. A `None` item is the EOF sentinel.
struct FakeQueue {
    lines: Vec<Option<String>>,
    endless: Option<String>,
    tick: f64,
    clock: Option<FakeClock>,
    gets: i64,
    drains: i64,
}

impl FakeQueue {
    fn backlog(lines: Vec<&str>, tick: f64, clock: FakeClock) -> Self {
        FakeQueue {
            lines: lines.into_iter().map(|line| Some(line.to_string())).collect(),
            endless: None,
            tick,
            clock: Some(clock),
            gets: 0,
            drains: 0,
        }
    }

    fn endless(line: &str, tick: f64, clock: FakeClock) -> Self {
        FakeQueue {
            lines: Vec::new(),
            endless: Some(line.to_string()),
            tick,
            clock: Some(clock),
            gets: 0,
            drains: 0,
        }
    }

    fn empty() -> Self {
        FakeQueue { lines: Vec::new(), endless: None, tick: 0.0, clock: None, gets: 0, drains: 0 }
    }

    fn take(&mut self) -> Result<Option<String>, QueueEmpty> {
        if let Some(item) = self.lines.first().cloned().flatten() {
            self.lines.remove(0);
            return Ok(Some(item));
        }
        if !self.lines.is_empty() {
            // the next item is the EOF sentinel (None): consume and report it
            self.lines.remove(0);
            return Ok(None);
        }
        if let Some(endless) = self.endless.clone() {
            return Ok(Some(endless));
        }
        Err(QueueEmpty)
    }
}

impl LineQueue for FakeQueue {
    fn get(&mut self, _timeout: f64) -> Result<Option<String>, QueueEmpty> {
        self.gets += 1;
        if self.tick != 0.0 {
            if let Some(clock) = &self.clock {
                clock.tick(self.tick);
            }
        }
        self.take()
    }

    fn get_nowait(&mut self) -> Result<Option<String>, QueueEmpty> {
        self.drains += 1;
        self.take()
    }
}

fn expect_line(result: Result<PumpOutcome, DeadlinePassed>) -> String {
    match result {
        Ok(PumpOutcome::Line(line)) => line,
        Ok(other) => panic!("expected a line, got {other:?}"),
        Err(DeadlinePassed) => panic!("expected a line, got DeadlinePassed"),
    }
}

#[test]
fn a_continuous_backlog_of_non_progress_lines_still_expires() {
    let clock = FakeClock::new(1000.0);
    let lines = FakeQueue::endless("INFO waiting", 0.2, clock.clone());
    let d = ProgressDeadline::with_clock(0.2, 0, clock.closure());
    let mut pump = ProgressPump::new(lines, || 0.0);
    let mut raised = false;
    for _ in 0..400 {
        match pump.next(&d) {
            Ok(_) => pump.note_line(&d),
            Err(DeadlinePassed) => {
                raised = true;
                break;
            }
        }
    }
    assert!(raised, "a continuous backlog must not postpone the raise");
    let touched = pump.lines().gets + pump.lines().drains;
    assert!(touched < 350, "the pump must stop after a bounded drain, touched {touched} times");
}

#[test]
fn a_terminal_already_received_is_returned_before_the_raise() {
    let clock = FakeClock::new(1000.0);
    let lines = FakeQueue::backlog(
        vec!["INFO a", "INFO b", "INFO c", "DONE 1 1 0 1 stop"],
        0.2,
        clock.clone(),
    );
    let d = ProgressDeadline::with_clock(0.2, 0, clock.closure());
    let mut pump = ProgressPump::new(lines, || 0.0);
    let mut seen: Vec<String> = Vec::new();
    let mut raised = false;
    for _ in 0..20 {
        match pump.next(&d) {
            Ok(PumpOutcome::Line(line)) => {
                seen.push(line);
                pump.note_line(&d);
            }
            Ok(_) => pump.note_line(&d),
            Err(DeadlinePassed) => {
                raised = true;
                break;
            }
        }
    }
    assert!(raised);
    assert!(seen.iter().any(|line| line == "DONE 1 1 0 1 stop"));
}

#[test]
fn genuine_progress_clears_the_drain() {
    let clock = FakeClock::new(1000.0);
    let lines = FakeQueue::backlog(vec!["INFO a", "PP 100 1000 1 100.0"], 0.2, clock.clone());
    let mut d = ProgressDeadline::with_clock(0.2, 0, clock.closure());
    let mut pump = ProgressPump::new(lines, || 0.0);
    let first = pump.next(&d);
    pump.note_line(&d);
    assert_eq!(expect_line(first), "INFO a");
    assert!(pump.is_expiring(), "the INFO line alone must start the drain");
    assert_eq!(expect_line(pump.next(&d)), "PP 100 1000 1 100.0");
    d.pp(100, 100.0); // the caller's PP handling
    pump.note_line(&d);
    assert!(!pump.is_expiring(), "genuine progress ends the drain");
}

#[test]
fn progress_noted_before_dispatch_does_not_poison_the_next_wait() {
    let clock = FakeClock::new(1000.0);
    let lines = FakeQueue::backlog(vec!["PP 100 1000 1 100.0"], 0.2, clock.clone());
    let mut d = ProgressDeadline::with_clock(0.2, 0, clock.closure());
    let mut pump = ProgressPump::new(lines, || 0.0);
    assert_eq!(expect_line(pump.next(&d)), "PP 100 1000 1 100.0");
    pump.note_line(&d); // caller order: before handling; the old deadline has just passed
    assert!(pump.is_expiring());
    d.pp(100, 100.0); // the handler extends the allowance
    assert!(matches!(pump.next(&d), Ok(PumpOutcome::NoLine)));
    assert!(!pump.is_expiring());
    assert_eq!(pump.drained(), 0);
}

#[test]
fn progress_during_an_active_drain_resets_the_drain_from_the_caller_order() {
    let clock = FakeClock::new(1000.0);
    let lines =
        FakeQueue::backlog(vec!["INFO a", "INFO b", "PP 100 1000 1 100.0"], 0.2, clock.clone());
    let mut d = ProgressDeadline::with_clock(0.2, 0, clock.closure());
    let mut pump = ProgressPump::new(lines, || 0.0);
    assert_eq!(expect_line(pump.next(&d)), "INFO a");
    pump.note_line(&d);
    assert!(pump.is_expiring());
    assert_eq!(expect_line(pump.next(&d)), "INFO b");
    pump.note_line(&d);
    assert_eq!(expect_line(pump.next(&d)), "PP 100 1000 1 100.0");
    pump.note_line(&d); // seen before handling: the latch is still set
    assert!(pump.is_expiring());
    assert_eq!(pump.drained(), 2);
    d.pp(100, 100.0); // the handler extends the allowance
    assert!(matches!(pump.next(&d), Ok(PumpOutcome::NoLine)));
    assert!(!pump.is_expiring());
    assert_eq!(pump.drained(), 0, "a renewed allowance resets the bounded-drain count");
}

#[test]
fn shared_progress_clears_a_stale_latch_without_a_new_line() {
    let clock = FakeClock::new(1000.0);
    let lines = FakeQueue::backlog(vec!["INFO a"], 0.2, clock.clone());
    let d = ProgressDeadline::with_clock(0.2, 0, clock.closure());
    let at = Rc::new(RefCell::new(0.0));
    let shared = at.clone();
    let mut pump = ProgressPump::new(lines, move || *shared.borrow());
    assert_eq!(expect_line(pump.next(&d)), "INFO a");
    pump.note_line(&d);
    assert!(pump.is_expiring());
    *at.borrow_mut() = clock.now() - 0.05; // another slot's window ended inside this request's allowance
    assert!(matches!(pump.next(&d), Ok(PumpOutcome::NoLine)));
    assert!(!pump.is_expiring());
}

#[test]
fn a_renewed_deadline_still_expires_when_no_more_progress_comes() {
    let clock = FakeClock::new(1000.0);
    let lines = FakeQueue::backlog(vec!["PP 100 1000 1 100.0"], 0.2, clock.clone());
    let mut d = ProgressDeadline::with_clock(0.2, 0, clock.closure());
    let mut pump = ProgressPump::new(lines, || 0.0);
    assert_eq!(expect_line(pump.next(&d)), "PP 100 1000 1 100.0");
    pump.note_line(&d);
    d.pp(100, 100.0); // the renewed allowance is 3.0 s
    clock.tick(3.01);
    assert!(matches!(pump.next(&d), Err(DeadlinePassed)));
}

#[test]
fn the_eof_sentinel_and_an_empty_queue_are_distinct() {
    let clock = FakeClock::new(1000.0);
    let d = ProgressDeadline::with_clock(10.0, 0, clock.closure());
    let lines = FakeQueue::empty();
    let mut pump = ProgressPump::new(lines, || 0.0);
    assert!(matches!(pump.next(&d), Ok(PumpOutcome::NoLine)));
    clock.tick(20.0);
    assert!(matches!(pump.next(&d), Err(DeadlinePassed)));
    let mut eof = FakeQueue::empty();
    eof.lines.push(None); // the engine's EOF sentinel
    let mut eof_pump = ProgressPump::new(eof, || 0.0);
    assert!(matches!(eof_pump.next(&d), Ok(PumpOutcome::Eof)));
}

#[test]
fn enc_path_keeps_simple_paths_and_quotes_what_the_engine_would_split() {
    assert_eq!(enc_path(Path::new("/tmp/vision/abc.img")).unwrap(), "/tmp/vision/abc.img");
    // whitespace forces quoting, so the engine's whitespace split keeps it one field
    assert_eq!(enc_path(Path::new("/tmp/my image.img")).unwrap(), "\"/tmp/my image.img\"");
    // inside the quotes backslashes double and quotes escape
    assert_eq!(
        enc_path(Path::new("/tmp/a\\b\"c.img")).unwrap(),
        "\"/tmp/a\\\\b\\\"c.img\""
    );
    // CR, LF or NUL cannot ride a line
    let crlf = "image encoder paths cannot contain CR, LF or NUL";
    assert_eq!(enc_path(Path::new("/tmp/a\nb.img")).unwrap_err(), crlf);
    assert_eq!(enc_path(Path::new("/tmp/a\r\nb.img")).unwrap_err(), crlf);
    assert_eq!(enc_path(Path::new("/tmp/a\0b.img")).unwrap_err(), crlf);
}

#[cfg(unix)]
#[test]
fn enc_path_refuses_a_path_that_is_not_text() {
    use std::os::unix::ffi::OsStringExt;
    // "/tmp" + 0xff: not valid UTF-8, so the engine cannot read it as a line field
    let raw = std::ffi::OsString::from_vec(vec![0x2f, 0x74, 0x6d, 0x70, 0xff]);
    assert_eq!(enc_path(Path::new(&raw)).unwrap_err(), "image encoder paths must be text");
}

#[test]
fn the_encode_commands_carry_the_register_prefix_and_quoted_paths() {
    let one = [(PathBuf::from("/tmp/a.img"), PathBuf::from("/tmp/a.part"))];
    assert_eq!(encode_images_command(&one, false).unwrap(), "ENC /tmp/a.img /tmp/a.part");
    assert_eq!(encode_images_command(&one, true).unwrap(), "ENCM /tmp/a.img /tmp/a.part");
    let two = [
        (PathBuf::from("/tmp/a.img"), PathBuf::from("/tmp/a.part")),
        (PathBuf::from("/tmp/b.img"), PathBuf::from("/tmp/b.part")),
    ];
    assert_eq!(
        encode_images_command(&two, false).unwrap(),
        "ENC /tmp/a.img /tmp/a.part /tmp/b.img /tmp/b.part"
    );
    // a spaced path is quoted, so each job stays a two-field pair
    let spaced = [(PathBuf::from("/tmp/my img.img"), PathBuf::from("/tmp/out.part"))];
    assert_eq!(
        encode_images_command(&spaced, false).unwrap(),
        "ENC \"/tmp/my img.img\" /tmp/out.part"
    );
}

#[test]
fn the_video_command_strips_the_trailing_space_when_words_is_empty() {
    let video = PathBuf::from("/tmp/clip.mp4");
    let out = PathBuf::from("/tmp/clip.part");
    assert_eq!(
        encode_video_command(&video, &out, "").unwrap(),
        "ENCV /tmp/clip.mp4 /tmp/clip.part"
    );
    assert_eq!(
        encode_video_command(&video, &out, "fps=2").unwrap(),
        "ENCV /tmp/clip.mp4 /tmp/clip.part fps=2"
    );
}

#[test]
fn collect_returns_the_engine_ok_lines_minus_the_enc_prefix() {
    let clock = FakeClock::new(1000.0);
    let mut lines =
        FakeQueue::backlog(vec!["ENC OK 3 2 2 5", "ENC OK 4 2 2 5"], 0.0, clock.clone());
    let now = clock.closure();
    let retired = Rc::new(RefCell::new(Vec::<String>::new()));
    let sink = Rc::clone(&retired);
    let mut retire = move |reason: String| sink.borrow_mut().push(reason);
    let outcome = collect_encode_replies(&mut lines, 2, "image", ENC_TIMEOUT_S, &now, &mut retire);
    assert_eq!(
        outcome,
        EncodeOutcome::Replied(vec!["OK 3 2 2 5".to_string(), "OK 4 2 2 5".to_string()])
    );
    assert!(retired.borrow().is_empty(), "a normal answer retires nothing");
}

#[test]
fn collect_reports_the_engine_refusal() {
    let clock = FakeClock::new(1000.0);
    let mut lines = FakeQueue::backlog(vec!["ENC ERR disk full"], 0.0, clock.clone());
    let now = clock.closure();
    let mut retire = |_: String| {};
    assert_eq!(
        collect_encode_replies(&mut lines, 1, "image", ENC_TIMEOUT_S, &now, &mut retire),
        EncodeOutcome::Refused("the image could not be read: disk full".to_string())
    );
    // a bare "ENC ERR" falls back to the generic refusal
    let mut bare = FakeQueue::backlog(vec!["ENC ERR"], 0.0, clock.clone());
    assert_eq!(
        collect_encode_replies(&mut bare, 1, "video", ENC_TIMEOUT_S, &now, &mut retire),
        EncodeOutcome::Refused("the video could not be read: the engine refused it".to_string())
    );
}

#[test]
fn collect_stops_when_the_engine_ends() {
    let clock = FakeClock::new(1000.0);
    let mut eof = FakeQueue::empty();
    eof.lines.push(None); // the engine's EOF sentinel
    let now = clock.closure();
    let mut retire = |_: String| {};
    assert_eq!(
        collect_encode_replies(&mut eof, 1, "image", ENC_TIMEOUT_S, &now, &mut retire),
        EncodeOutcome::Died("the engine ended".to_string())
    );
}

#[test]
fn collect_retires_and_dies_when_the_engine_says_nothing() {
    let clock = FakeClock::new(1000.0);
    let mut lines = FakeQueue::empty(); // always QueueEmpty
    let now = clock.closure();
    let retired = Rc::new(RefCell::new(Vec::<String>::new()));
    let sink = Rc::clone(&retired);
    let mut retire = move |reason: String| sink.borrow_mut().push(reason);
    let outcome = collect_encode_replies(&mut lines, 1, "image", ENC_TIMEOUT_S, &now, &mut retire);
    assert_eq!(
        outcome,
        EncodeOutcome::Died("the engine did not answer the image command".to_string())
    );
    assert_eq!(*retired.borrow(), vec!["the image command timed out".to_string()]);
}

#[test]
fn collect_ignores_transport_noise_until_the_deadline_passes() {
    let clock = FakeClock::new(1000.0);
    // a stray line before the deadline is ignored; the late answer still arrives
    let mut lines = FakeQueue::backlog(vec!["INFO noise", "ENC OK 1 1 1 1"], 0.1, clock.clone());
    let now = clock.closure();
    let mut retire = |_: String| {};
    assert_eq!(
        collect_encode_replies(&mut lines, 1, "image", ENC_TIMEOUT_S, &now, &mut retire),
        EncodeOutcome::Replied(vec!["OK 1 1 1 1".to_string()])
    );
    // a stray line after the deadline retires and dies instead
    let clock = FakeClock::new(1000.0);
    let mut late = FakeQueue::backlog(vec!["INFO noise"], 100.0, clock.clone()); // tick past the 1 s deadline
    let now = clock.closure();
    let retired = Rc::new(RefCell::new(Vec::<String>::new()));
    let sink = Rc::clone(&retired);
    let mut retire = move |reason: String| sink.borrow_mut().push(reason);
    assert_eq!(
        collect_encode_replies(&mut late, 1, "image", 1.0, &now, &mut retire),
        EncodeOutcome::Died("the engine did not answer the image command".to_string())
    );
    assert_eq!(*retired.borrow(), vec!["the image command timed out".to_string()]);
}

#[test]
fn a_callback_registered_before_set_runs_when_the_event_is_set() {
    let event = WakeEvent::new();
    assert!(!event.is_set());
    let hits = Arc::new(AtomicUsize::new(0));
    let sink = hits.clone();
    event.add_callback(move || {
        sink.fetch_add(1, Ordering::SeqCst);
    });
    assert_eq!(hits.load(Ordering::SeqCst), 0, "a pending callback must not run before set");
    event.set();
    assert!(event.is_set());
    assert_eq!(hits.load(Ordering::SeqCst), 1, "set must run the registered callback");
}

#[test]
fn a_callback_registered_after_set_runs_at_once() {
    let event = WakeEvent::new();
    event.set();
    let hits = Arc::new(AtomicUsize::new(0));
    let sink = hits.clone();
    event.add_callback(move || {
        sink.fetch_add(1, Ordering::SeqCst);
    });
    assert_eq!(hits.load(Ordering::SeqCst), 1, "an already-set event must run the callback at once");
    event.set();
    assert_eq!(hits.load(Ordering::SeqCst), 1, "the at-once callback must not be registered");
}

#[test]
fn a_detached_callback_no_longer_runs() {
    let event = WakeEvent::new();
    let hits = Arc::new(AtomicUsize::new(0));
    let sink = hits.clone();
    let id = event.add_callback(move || {
        sink.fetch_add(1, Ordering::SeqCst);
    });
    event.remove_callback(id);
    event.remove_callback(id); // detaching twice is a no-op (Python tolerates ValueError)
    event.set();
    assert_eq!(hits.load(Ordering::SeqCst), 0, "a detached callback must not run");
}

#[test]
fn every_registered_callback_runs_on_set() {
    let event = WakeEvent::new();
    let hits = Arc::new(AtomicUsize::new(0));
    for _ in 0..3 {
        let sink = hits.clone();
        event.add_callback(move || {
            sink.fetch_add(1, Ordering::SeqCst);
        });
    }
    event.set();
    assert_eq!(hits.load(Ordering::SeqCst), 3, "every registered callback must run");
}

#[test]
fn set_swallows_a_panicking_callback_and_keeps_going() {
    let event = WakeEvent::new();
    event.add_callback(|| panic!("a callback that blows up"));
    let hits = Arc::new(AtomicUsize::new(0));
    let sink = hits.clone();
    event.add_callback(move || {
        sink.fetch_add(1, Ordering::SeqCst);
    });
    event.set();
    assert_eq!(
        hits.load(Ordering::SeqCst),
        1,
        "the callback after a panicking one must still run (Python swallows the exception)"
    );
}

#[test]
fn attach_wake_pushes_a_wake_sentinel_when_the_event_is_set() {
    let queue = Arc::new(Queue::new());
    let event = Arc::new(WakeEvent::new());
    let detach = attach_wake(Some(Arc::clone(&event)), &queue);
    assert!(queue.get_nowait().is_err(), "the queue must be empty before the event is set");
    event.set();
    match queue.get_nowait() {
        Ok(QueueItem::Wake) => {}
        Ok(_) => panic!("expected a Wake sentinel, got a different item"),
        Err(_) => panic!("expected a Wake sentinel, the queue was empty"),
    }
    detach();
}

#[test]
fn attaching_a_none_event_gives_a_noop_detach() {
    let queue = Arc::new(Queue::new());
    let detach = attach_wake(None, &queue);
    detach(); // must not panic
    assert!(queue.get_nowait().is_err(), "a None event must not push anything");
}
