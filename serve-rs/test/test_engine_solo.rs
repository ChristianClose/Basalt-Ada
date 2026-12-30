use super::*;
use crate::engine_run::EngineProc;
use serde_json::json;
use std::collections::VecDeque;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

/// The line-handling branches only read and write counts — `set_counted` does not tokenize — so
/// the tokenizer is never called here.
struct StubTokenizer;

impl crate::prompt::PromptTokenizer for StubTokenizer {
    fn encode(
        &self,
        _text: &str,
        _parse_special: bool,
        _plain: &[(i64, i64)],
        _cuts: &[i64],
    ) -> Vec<u32> {
        Vec::new()
    }
}

fn text_prompt() -> PromptText {
    PromptText::new(
        Box::new(StubTokenizer),
        "hello".to_string(),
        vec![],
        String::new(),
        true,
        vec![],
    )
}

/// Mirrors `process_solo.py`'s P/T pairing: a P line sets the logprobs the next T line for the
/// same id carries, and that T line consumes it.
#[test]
fn a_p_line_sets_the_logprob_carried_by_the_next_t_line() {
    let mut clock = ProgressDeadline::new(10.0, 0);
    let mut progress = PromptProgress::default();
    let mut run = RunState::default();
    let mut solo = SoloRun::new(None, &mut clock, &mut progress, &mut run, 0);
    assert_eq!(solo.feed("P 65 -0.5", false), SoloLine::Silent);
    assert_eq!(
        solo.feed("T 65", false),
        SoloLine::Token(PickToken {
            id: 65,
            lp: Some((-0.5, vec![]))
        })
    );
    // The P line belonged to that T line: the next T for the same id is plain.
    assert_eq!(
        solo.feed("T 65", false),
        SoloLine::Token(PickToken { id: 65, lp: None })
    );
}

/// A T line with no preceding P line is a plain id (Python's `logprob_token(id, None)`).
#[test]
fn a_t_line_without_a_p_line_is_a_plain_id() {
    let mut clock = ProgressDeadline::new(10.0, 0);
    let mut progress = PromptProgress::default();
    let mut run = RunState::default();
    let mut solo = SoloRun::new(None, &mut clock, &mut progress, &mut run, 0);
    assert_eq!(
        solo.feed("T 7", false),
        SoloLine::Token(PickToken { id: 7, lp: None })
    );
}

/// A PT line counts the prompt the engine tokenized and heartbeats (Python's `yield None`).
#[test]
fn a_pt_line_with_a_text_prompt_counts_the_prompt() {
    let mut text = text_prompt();
    let mut clock = ProgressDeadline::new(10.0, 5);
    let mut progress = PromptProgress::default();
    let mut run = RunState::default();
    let mut solo = SoloRun::new(Some(&mut text), &mut clock, &mut progress, &mut run, 0);
    let event = solo.feed("PT 100 8084", false);
    drop(solo);
    assert_eq!(event, SoloLine::Heartbeat);
    assert_eq!(text.n, Some(100));
    assert_eq!(text.max_new, Some(8084));
}

/// Python's `elif line.startswith("PT ") and text is not None`: with an ids prompt a PT line
/// matches no branch, so it updates nothing and emits nothing.
#[test]
fn a_pt_line_without_a_text_prompt_matches_no_branch() {
    let mut clock = ProgressDeadline::new(10.0, 0);
    let mut progress = PromptProgress::default();
    let mut run = RunState::default();
    let mut solo = SoloRun::new(None, &mut clock, &mut progress, &mut run, 0);
    assert_eq!(solo.feed("PT 100 8084", false), SoloLine::Silent);
    assert_eq!(solo.feed("PP 40 100", false), SoloLine::Heartbeat);
}

/// A PP line records the read progress and the prefill mean, and heartbeats.
#[test]
fn a_pp_line_records_progress_and_heartbeats() {
    let mut clock = ProgressDeadline::new(10.0, 0);
    let mut progress = PromptProgress::default();
    let mut run = RunState::default();
    let mut solo = SoloRun::new(None, &mut clock, &mut progress, &mut run, 0);
    let event = solo.feed("PP 40 100 12 50.0", false);
    drop(solo);
    assert_eq!(event, SoloLine::Heartbeat);
    let pp = progress.prompt_progress();
    assert_eq!((pp.read, pp.total, pp.ms), (Some(40), Some(100), Some(12.0)));
    assert_eq!(progress.prefill_tok_s_mean, Some(50.0));
}

/// A PL line records the live progress and its speed, and heartbeats.
#[test]
fn a_pl_line_records_live_progress_and_heartbeats() {
    let mut clock = ProgressDeadline::new(10.0, 0);
    let mut progress = PromptProgress::default();
    let mut run = RunState::default();
    let mut solo = SoloRun::new(None, &mut clock, &mut progress, &mut run, 0);
    let event = solo.feed("PL 70 100 30 50.0", false);
    drop(solo);
    assert_eq!(event, SoloLine::Heartbeat);
    let pp = progress.prompt_progress();
    assert_eq!((pp.read, pp.total, pp.ms), (Some(70), Some(100), Some(30.0)));
    assert_eq!(progress.prefill_tok_s_mean, Some(50.0));
}

/// A RESUME line is silent (no yield) and records the reused prefix and the post-respell
/// prompt/cap.
#[test]
fn a_resume_line_is_silent_and_records_the_reuse() {
    let mut clock = ProgressDeadline::new(10.0, 0);
    let mut progress = PromptProgress::default();
    let mut run = RunState::default();
    let mut solo = SoloRun::new(None, &mut clock, &mut progress, &mut run, 0);
    let event = solo.feed("RESUME 99 140 8044", false);
    drop(solo);
    assert_eq!(event, SoloLine::Silent);
    let pp = progress.prompt_progress();
    assert_eq!((pp.cache, pp.prompt, pp.cap), (Some(99), Some(140), Some(8044)));
}

/// A DONE line ends the run, folding the live progress into `last`'s effective cap/prompt.
#[test]
fn a_done_line_ends_the_run_with_the_effective_fields() {
    let mut clock = ProgressDeadline::new(10.0, 0);
    let mut progress = PromptProgress::default();
    let mut run = RunState::default();
    let mut solo = SoloRun::new(None, &mut clock, &mut progress, &mut run, 0);
    assert_eq!(solo.feed("RESUME 99 140 8044", false), SoloLine::Silent);
    assert_eq!(solo.feed("DONE 2 140 1.0 1.0 length 0 0 99", false), SoloLine::Done);
    assert_eq!(run.last.effective_prompt, Some(140));
    assert_eq!(run.last.effective_cap, Some(8044));
}

/// An ERR line ends the run with its request error; an uncoded ERR is the engine's own failure.
#[test]
fn an_err_line_ends_the_run_with_its_request_error() {
    let mut clock = ProgressDeadline::new(10.0, 0);
    let mut progress = PromptProgress::default();
    let mut run = RunState::default();
    let mut solo = SoloRun::new(None, &mut clock, &mut progress, &mut run, 0);
    match solo.feed("ERR bad thing", false) {
        SoloLine::Err(request) => {
            assert!(request.is_engine(), "an uncoded ERR is the engine's failure");
            assert_eq!(request.message(), "bad thing");
        }
        other => panic!("expected an error, got {other:?}"),
    }
}

/// A cancel that lands with a T line ends the run without emitting the token.
#[test]
fn cancel_after_a_token_line_stops_without_emitting() {
    let mut clock = ProgressDeadline::new(10.0, 0);
    let mut progress = PromptProgress::default();
    let mut run = RunState::default();
    let mut solo = SoloRun::new(None, &mut clock, &mut progress, &mut run, 0);
    assert_eq!(solo.feed("T 65", true), SoloLine::Cancelled);
}

/// A cancel that lands with a PP or PL line ends the run without its heartbeat.
#[test]
fn cancel_after_a_pp_or_pl_line_stops() {
    let mut clock = ProgressDeadline::new(10.0, 0);
    let mut progress = PromptProgress::default();
    let mut run = RunState::default();
    let mut solo = SoloRun::new(None, &mut clock, &mut progress, &mut run, 0);
    assert_eq!(solo.feed("PP 40 100", true), SoloLine::Cancelled);
    let mut solo = SoloRun::new(None, &mut clock, &mut progress, &mut run, 0);
    assert_eq!(solo.feed("PL 70 100 30 50.0", true), SoloLine::Cancelled);
}

/// Mirrors `test_resume_effective_cap.py::test_solo_wire_protocol_carries_resume_effective_cap`:
/// a whole solo run's wire protocol — the counted prompt, the resumed prefix, two tokens and
/// the DONE — yields exactly the tokens, and `last` carries the RESUME's effective cap/prompt.
#[test]
fn the_solo_wire_protocol_carries_the_resume_effective_cap() {
    let mut text = text_prompt();
    let mut clock = ProgressDeadline::new(10.0, 5);
    let mut progress = PromptProgress::default();
    let mut run = RunState::default();
    let mut solo = SoloRun::new(Some(&mut text), &mut clock, &mut progress, &mut run, 0);
    let mut out = Vec::new();
    for line in [
        "PT 100 8084",
        "RESUME 99 140 8044",
        "T 65",
        "T 66",
        "DONE 2 140 1.0 1.0 length 0 0 99",
    ] {
        if let SoloLine::Token(token) = solo.feed(line, false) {
            out.push(token.id);
        }
    }
    drop(solo);
    assert_eq!(out, vec![65, 66]);
    assert_eq!(run.last.effective_prompt, Some(140));
    assert_eq!(run.last.effective_cap, Some(8044));
}

// -- the IO half: the request's line loop ----------------------------------------------

/// One id per UTF-8 byte — enough for the resolve test's counted prompt.
struct ByteTokenizer;

impl crate::prompt::PromptTokenizer for ByteTokenizer {
    fn encode(
        &self,
        text: &str,
        _parse_special: bool,
        _plain: &[(i64, i64)],
        _cuts: &[i64],
    ) -> Vec<u32> {
        text.bytes().map(|byte| byte as u32).collect()
    }
}

/// A child whose liveness a test flips, and whose kills and waits it counts (Python's `proc`).
struct TestProc {
    up: Arc<AtomicBool>,
    killed: Arc<AtomicUsize>,
}

impl EngineProc for TestProc {
    fn alive(&self) -> bool {
        self.up.load(Ordering::SeqCst)
    }
    fn terminate(&self) {
        self.up.store(false, Ordering::SeqCst);
    }
    fn kill(&self) {
        self.killed.fetch_add(1, Ordering::SeqCst);
        self.up.store(false, Ordering::SeqCst);
    }
    fn wait(&self, _timeout: Duration) -> bool {
        true
    }
}

/// A stdin sink a test reads back after the run wrote to it.
struct SharedSink(Arc<Mutex<Vec<u8>>>);

impl Write for SharedSink {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// A stdin sink that always fails — the gone pipe of Python's `(OSError, ValueError, AttributeError)`.
struct BrokenSink;

impl Write for BrokenSink {
    fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
        Err(std::io::Error::new(std::io::ErrorKind::BrokenPipe, "the pipe is gone"))
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// A run with a child attached, the stdin sink, the child's liveness flag and its kill count.
struct Harness {
    run: EngineRun,
    sink: Arc<Mutex<Vec<u8>>>,
    child_up: Arc<AtomicBool>,
    killed: Arc<AtomicUsize>,
}

fn harness(child_up: bool) -> Harness {
    let sink = Arc::new(Mutex::new(Vec::new()));
    let child_up = Arc::new(AtomicBool::new(child_up));
    let killed = Arc::new(AtomicUsize::new(0));
    let mut run = EngineRun::new(false, 0);
    run.attach(
        Box::new(SharedSink(Arc::clone(&sink))),
        Box::new(TestProc {
            up: Arc::clone(&child_up),
            killed: Arc::clone(&killed),
        }),
    );
    Harness {
        run,
        sink,
        child_up,
        killed,
    }
}

/// A run whose stdin always fails: the alive check passes, the payload write does not.
fn broken_harness() -> EngineRun {
    let mut run = EngineRun::new(false, 0);
    run.attach(
        Box::new(BrokenSink),
        Box::new(TestProc {
            up: Arc::new(AtomicBool::new(true)),
            killed: Arc::new(AtomicUsize::new(0)),
        }),
    );
    run
}

fn push_lines(run: &EngineRun, lines: &[&str]) {
    for line in lines {
        run.lines().put_line(*line);
    }
}

/// A [`SoloEngine`] over a run, with the restart check and death note as the given closures.
fn engine_with<'a>(
    run: &'a EngineRun,
    is_current: &'a dyn Fn() -> bool,
    death_note: &'a dyn Fn() -> String,
    can_stop: bool,
    max_context: i64,
    silence_s: f64,
    text_prompt: bool,
) -> SoloEngine<'a> {
    SoloEngine {
        run,
        is_current,
        death_note,
        can_stop,
        max_context,
        silence_s,
        text_prompt,
    }
}

/// Run a request collecting every token and heartbeat; the consumer never leaves early.
fn run_collect(
    engine: &SoloEngine,
    request: SoloRequest,
    cancel: &Arc<WakeEvent>,
    stop_soon: Option<&Arc<WakeEvent>>,
) -> (Result<(), SoloFailure>, Vec<i64>, usize) {
    let mut tokens = Vec::new();
    let mut beats = 0;
    let mut emit = |item: SoloYield| -> SoloFlow {
        match item {
            SoloYield::Token(token) => tokens.push(token.id),
            SoloYield::Heartbeat => beats += 1,
        }
        SoloFlow::Continue
    };
    let result = generate_once(engine, request, cancel, stop_soon, &mut emit);
    (result, tokens, beats)
}

/// An ids request yields the engine's tokens and writes the `GEN` payload (Python's
/// `_generate_once` ids branch: `GEN {max_new} {ids}`).
#[test]
fn a_solo_run_emits_its_tokens_and_writes_the_ids_payload() {
    let h = harness(true);
    push_lines(&h.run, &["T 65\n", "T 66\n", "DONE 2 140 1.0 1.0 length 0 0 99\n"]);
    let current = || true;
    let note = || "the engine exited (code 1)".to_string();
    let engine = engine_with(&h.run, &current, &note, true, 4096, 0.0, true);
    let mut progress = PromptProgress::default();
    let mut last = RunState::default();
    let request = SoloRequest {
        ids: vec![1, 2, 3],
        text: None,
        max_new: 8,
        sampling: None,
        embeddings: None,
        progress: &mut progress,
        last: &mut last,
        stamps: None,
    };
    let cancel = Arc::new(WakeEvent::new());
    let (result, tokens, _beats) = run_collect(&engine, request, &cancel, None);
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(tokens, vec![65, 66]);
    assert_eq!(*h.sink.lock().unwrap(), b"GEN 8 1,2,3\n".to_vec());
}

/// A text prompt on a text engine goes out as `GENT` (Python's text branch).
#[test]
fn a_text_prompt_on_a_text_engine_goes_out_as_gent() {
    let h = harness(true);
    push_lines(&h.run, &["DONE 1 2 1.0 1.0 length 0 0 5\n"]);
    let current = || true;
    let note = || "the engine exited (code 1)".to_string();
    let engine = engine_with(&h.run, &current, &note, true, 4096, 0.0, true);
    let mut text = PromptText::new(
        Box::new(StubTokenizer),
        "hello".to_string(),
        vec![],
        String::new(),
        false,
        vec![],
    );
    let mut progress = PromptProgress::default();
    let mut last = RunState::default();
    let request = SoloRequest {
        ids: vec![],
        text: Some(&mut text),
        max_new: 8,
        sampling: None,
        embeddings: None,
        progress: &mut progress,
        last: &mut last,
        stamps: None,
    };
    let cancel = Arc::new(WakeEvent::new());
    let (result, _tokens, _beats) = run_collect(&engine, request, &cancel, None);
    assert!(result.is_ok(), "{result:?}");
    // "hello" is 5 bytes; clip is off and there are no plain spans or cuts.
    assert_eq!(*h.sink.lock().unwrap(), b"GENT 8 5\nhello".to_vec());
}

/// An ids request carrying an embeddings handle goes out as `GENI` (Python's `GENI` branch).
#[test]
fn an_ids_prompt_with_embeddings_goes_out_as_geni() {
    let h = harness(true);
    push_lines(&h.run, &["DONE 1 2 1.0 1.0 length 0 0 5\n"]);
    let current = || true;
    let note = || "the engine exited (code 1)".to_string();
    let engine = engine_with(&h.run, &current, &note, true, 4096, 0.0, true);
    let mut progress = PromptProgress::default();
    let mut last = RunState::default();
    let request = SoloRequest {
        ids: vec![1, 2],
        text: None,
        max_new: 8,
        sampling: None,
        embeddings: Some("emb-42"),
        progress: &mut progress,
        last: &mut last,
        stamps: None,
    };
    let cancel = Arc::new(WakeEvent::new());
    let (result, _tokens, _beats) = run_collect(&engine, request, &cancel, None);
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(*h.sink.lock().unwrap(), b"GENI 8 emb-42 1,2\n".to_vec());
}

/// A text prompt on an engine that takes ids resolves to them first (Python's
/// `text.resolve(int(max_new), self.max_context)`), and the counted prompt lands on the text.
#[test]
fn a_text_prompt_on_an_ids_engine_resolves_to_ids() {
    let h = harness(true);
    push_lines(&h.run, &["DONE 1 2 1.0 1.0 length 0 0 5\n"]);
    let current = || true;
    let note = || "the engine exited (code 1)".to_string();
    // text_prompt: false — this engine takes ids, so the text prompt resolves to them.
    let engine = engine_with(&h.run, &current, &note, true, 4096, 0.0, false);
    let mut text = PromptText::new(
        Box::new(ByteTokenizer),
        "hi".to_string(),
        vec![],
        String::new(),
        false,
        vec![],
    );
    let mut progress = PromptProgress::default();
    let mut last = RunState::default();
    let request = SoloRequest {
        ids: vec![],
        text: Some(&mut text),
        max_new: 8,
        sampling: None,
        embeddings: None,
        progress: &mut progress,
        last: &mut last,
        stamps: None,
    };
    let cancel = Arc::new(WakeEvent::new());
    let (result, _tokens, _beats) = run_collect(&engine, request, &cancel, None);
    assert!(result.is_ok(), "{result:?}");
    // "hi" is 2 bytes; the byte tokenizer gives ids 104,105. The 8-token cap fits the room.
    assert_eq!(*h.sink.lock().unwrap(), b"GEN 8 104,105\n".to_vec());
    // The resolve counted the prompt on the text prompt.
    assert_eq!(text.n, Some(2));
}

/// A dead engine refuses the request without sending it (Python's
/// `raise EngineDied("the engine is unavailable; this request was not sent")`).
#[test]
fn an_engine_that_is_not_alive_refuses_the_request() {
    let h = harness(false); // the child is down
    let current = || true;
    let note = || "the engine exited (code 1)".to_string();
    let engine = engine_with(&h.run, &current, &note, true, 4096, 0.0, true);
    let mut progress = PromptProgress::default();
    let mut last = RunState::default();
    let request = SoloRequest {
        ids: vec![1, 2, 3],
        text: None,
        max_new: 8,
        sampling: None,
        embeddings: None,
        progress: &mut progress,
        last: &mut last,
        stamps: None,
    };
    let cancel = Arc::new(WakeEvent::new());
    let result = run_collect(&engine, request, &cancel, None).0;
    match result {
        Err(SoloFailure::Died(message)) => {
            assert_eq!(message, "the engine is unavailable; this request was not sent");
        }
        other => panic!("expected the engine-unavailable death, got {other:?}"),
    }
    assert!(h.sink.lock().unwrap().is_empty(), "the request was never sent");
}

/// A gone stdin pipe is the engine's death (Python's `except (OSError, ...): raise self._died()`).
#[test]
fn a_gone_stdin_pipe_is_the_engine_death() {
    let run = broken_harness();
    let current = || true;
    let note = || "the engine exited (code 3)".to_string();
    let engine = engine_with(&run, &current, &note, true, 4096, 0.0, true);
    let mut progress = PromptProgress::default();
    let mut last = RunState::default();
    let request = SoloRequest {
        ids: vec![1, 2, 3],
        text: None,
        max_new: 8,
        sampling: None,
        embeddings: None,
        progress: &mut progress,
        last: &mut last,
        stamps: None,
    };
    let cancel = Arc::new(WakeEvent::new());
    let result = run_collect(&engine, request, &cancel, None).0;
    match result {
        Err(SoloFailure::Died(message)) => assert_eq!(message, "the engine exited (code 3)"),
        other => panic!("expected the gone-pipe death, got {other:?}"),
    }
}

/// An `ERR` line fails the request with the engine's error, and — `done` — sends no STOP
/// (Python's `done = True; raise request_err(...)`).
#[test]
fn an_err_line_fails_the_request_without_a_stop() {
    let h = harness(true);
    push_lines(&h.run, &["ERR boom\n"]);
    let current = || true;
    let note = || "the engine exited (code 1)".to_string();
    let engine = engine_with(&h.run, &current, &note, true, 4096, 0.0, true);
    let mut progress = PromptProgress::default();
    let mut last = RunState::default();
    let request = SoloRequest {
        ids: vec![1, 2, 3],
        text: None,
        max_new: 8,
        sampling: None,
        embeddings: None,
        progress: &mut progress,
        last: &mut last,
        stamps: None,
    };
    let cancel = Arc::new(WakeEvent::new());
    let result = run_collect(&engine, request, &cancel, None).0;
    match result {
        Err(SoloFailure::Request(request)) => {
            assert!(request.is_engine(), "an uncoded ERR is the engine's failure");
            assert_eq!(request.message(), "boom");
        }
        other => panic!("expected an engine error, got {other:?}"),
    }
    assert_eq!(
        *h.sink.lock().unwrap(),
        b"GEN 8 1,2,3\n".to_vec(),
        "done means no STOP and no drain"
    );
}

/// The engine's EOF sentinel mid-request is its death (Python's `line is None: done = True;
/// raise self._died()`); the token before it was already yielded.
#[test]
fn the_engine_ending_mid_request_is_its_death() {
    let h = harness(true);
    push_lines(&h.run, &["T 65\n"]);
    h.run.lines().put_eof();
    let current = || true;
    let note = || "the engine exited (code 1)".to_string();
    let engine = engine_with(&h.run, &current, &note, true, 4096, 0.0, true);
    let mut progress = PromptProgress::default();
    let mut last = RunState::default();
    let request = SoloRequest {
        ids: vec![1, 2, 3],
        text: None,
        max_new: 8,
        sampling: None,
        embeddings: None,
        progress: &mut progress,
        last: &mut last,
        stamps: None,
    };
    let cancel = Arc::new(WakeEvent::new());
    let (result, tokens, _beats) = run_collect(&engine, request, &cancel, None);
    match result {
        Err(SoloFailure::Died(message)) => assert_eq!(message, "the engine exited (code 1)"),
        other => panic!("expected the mid-request death, got {other:?}"),
    }
    assert_eq!(tokens, vec![65], "the token before the EOF was emitted");
    assert_eq!(*h.sink.lock().unwrap(), b"GEN 8 1,2,3\n".to_vec(), "done means no STOP");
}

/// A consumer that leaves early makes the run STOP the engine and drain to the DONE (Python's
/// `break` closing the generator, whose `finally` stops and drains).
#[test]
fn a_consumer_that_leaves_early_stops_and_drains() {
    let h = harness(true);
    push_lines(&h.run, &["T 65\n", "T 66\n", "DONE 2 2 1.0 1.0 length 0 0 5\n"]);
    let current = || true;
    let note = || "the engine exited (code 1)".to_string();
    let engine = engine_with(&h.run, &current, &note, true, 4096, 0.0, true);
    let mut progress = PromptProgress::default();
    let mut last = RunState::default();
    let request = SoloRequest {
        ids: vec![1, 2, 3],
        text: None,
        max_new: 8,
        sampling: None,
        embeddings: None,
        progress: &mut progress,
        last: &mut last,
        stamps: None,
    };
    let cancel = Arc::new(WakeEvent::new());
    let mut tokens = Vec::new();
    let mut emit = |item: SoloYield| -> SoloFlow {
        if let SoloYield::Token(token) = item {
            tokens.push(token.id);
            if tokens.len() == 1 {
                return SoloFlow::Stop;
            }
        }
        SoloFlow::Continue
    };
    let result = generate_once(&engine, request, &cancel, None, &mut emit);
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(tokens, vec![65], "the consumer left after the first token");
    let written = String::from_utf8(h.sink.lock().unwrap().clone()).unwrap();
    assert!(written.contains("STOP\n"), "the run stopped the engine: {written:?}");
}

/// A `cancel` set before the request ends it without emitting, then STOPs and drains (Python's
/// `if cancel.is_set(): return` with `done` still false).
#[test]
fn a_cancelled_request_stops_and_drains_without_emitting() {
    let h = harness(true);
    push_lines(&h.run, &["T 65\n", "DONE 1 2 1.0 1.0 length 0 0 5\n"]);
    let current = || true;
    let note = || "the engine exited (code 1)".to_string();
    let engine = engine_with(&h.run, &current, &note, true, 4096, 0.0, true);
    let mut progress = PromptProgress::default();
    let mut last = RunState::default();
    let request = SoloRequest {
        ids: vec![1, 2, 3],
        text: None,
        max_new: 8,
        sampling: None,
        embeddings: None,
        progress: &mut progress,
        last: &mut last,
        stamps: None,
    };
    let cancel = Arc::new(WakeEvent::new());
    cancel.set(); // cancelled before the request even starts
    let mut tokens = Vec::new();
    let mut emit = |item: SoloYield| -> SoloFlow {
        if let SoloYield::Token(token) = item {
            tokens.push(token.id);
        }
        SoloFlow::Continue
    };
    let result = generate_once(&engine, request, &cancel, None, &mut emit);
    assert!(result.is_ok(), "{result:?}");
    assert!(tokens.is_empty(), "the cancel check runs before the first line is read");
    let written = String::from_utf8(h.sink.lock().unwrap().clone()).unwrap();
    assert!(written.contains("STOP\n"), "the cancelled run stopped the engine: {written:?}");
}

/// A `stop_soon` on an engine that cannot stop early skips the STOP and drains (Python's
/// `if not self.can_stop: return` before the STOP write).
#[test]
fn a_stop_soon_on_an_engine_that_cannot_stop_drains_without_a_stop() {
    let h = harness(true);
    push_lines(&h.run, &["T 65\n", "DONE 1 2 1.0 1.0 length 0 0 5\n"]);
    let current = || true;
    let note = || "the engine exited (code 1)".to_string();
    let engine = engine_with(&h.run, &current, &note, false, 4096, 0.0, true); // can_stop: false
    let mut progress = PromptProgress::default();
    let mut last = RunState::default();
    let request = SoloRequest {
        ids: vec![1, 2, 3],
        text: None,
        max_new: 8,
        sampling: None,
        embeddings: None,
        progress: &mut progress,
        last: &mut last,
        stamps: None,
    };
    let cancel = Arc::new(WakeEvent::new());
    let stop_soon = Arc::new(WakeEvent::new());
    stop_soon.set();
    let mut tokens = Vec::new();
    let mut emit = |item: SoloYield| -> SoloFlow {
        if let SoloYield::Token(token) = item {
            tokens.push(token.id);
        }
        SoloFlow::Continue
    };
    let result = generate_once(&engine, request, &cancel, Some(&stop_soon), &mut emit);
    assert!(result.is_ok(), "{result:?}");
    assert!(tokens.is_empty(), "the stop_soon check runs before the first line is read");
    let written = String::from_utf8(h.sink.lock().unwrap().clone()).unwrap();
    assert!(
        !written.contains("STOP"),
        "an engine that cannot stop early is not sent STOP: {written:?}"
    );
}

/// A `_WAKE` sentinel carries no line: it is skipped, emitting nothing (Python's
/// `if line is _WAKE: continue`).
#[test]
fn a_wake_sentinel_is_skipped_without_emitting() {
    let h = harness(true);
    h.run.lines().wake();
    push_lines(&h.run, &["T 65\n", "DONE 1 2 1.0 1.0 length 0 0 5\n"]);
    let current = || true;
    let note = || "the engine exited (code 1)".to_string();
    let engine = engine_with(&h.run, &current, &note, true, 4096, 0.0, true);
    let mut progress = PromptProgress::default();
    let mut last = RunState::default();
    let request = SoloRequest {
        ids: vec![1, 2, 3],
        text: None,
        max_new: 8,
        sampling: None,
        embeddings: None,
        progress: &mut progress,
        last: &mut last,
        stamps: None,
    };
    let cancel = Arc::new(WakeEvent::new());
    let (result, tokens, beats) = run_collect(&engine, request, &cancel, None);
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(tokens, vec![65], "the wake sentinel carries no line and emits nothing");
    assert_eq!(beats, 0);
}

/// An engine restart mid-request ends it with Python's
/// `EngineDied("the engine restarted during the request")`, and — `done` — sends no STOP.
#[test]
fn a_restart_mid_request_ends_it_without_a_stop() {
    let h = harness(true);
    push_lines(&h.run, &["T 65\n", "DONE 1 2 1.0 1.0 length 0 0 5\n"]);
    let calls = Arc::new(AtomicUsize::new(0));
    let current = move || calls.fetch_add(1, Ordering::SeqCst) == 0;
    let note = || "the engine exited (code 1)".to_string();
    let engine = engine_with(&h.run, &current, &note, true, 4096, 0.0, true);
    let mut progress = PromptProgress::default();
    let mut last = RunState::default();
    let request = SoloRequest {
        ids: vec![1, 2, 3],
        text: None,
        max_new: 8,
        sampling: None,
        embeddings: None,
        progress: &mut progress,
        last: &mut last,
        stamps: None,
    };
    let cancel = Arc::new(WakeEvent::new());
    let mut tokens = Vec::new();
    let mut emit = |item: SoloYield| -> SoloFlow {
        if let SoloYield::Token(token) = item {
            tokens.push(token.id);
        }
        SoloFlow::Continue
    };
    let result = generate_once(&engine, request, &cancel, None, &mut emit);
    match result {
        Err(SoloFailure::Died(message)) => {
            assert_eq!(message, "the engine restarted during the request");
        }
        other => panic!("expected the restart death, got {other:?}"),
    }
    assert_eq!(tokens, vec![65]);
    let written = String::from_utf8(h.sink.lock().unwrap().clone()).unwrap();
    assert!(!written.contains("STOP"), "done means no STOP: {written:?}");
}

/// A passed silence deadline ends the request silently and ends the engine (Python's
/// `raise self._silent(...)` -> `_mark_silent` + `_kill_silent`).
#[test]
fn silence_ends_the_request_and_kills_the_engine() {
    let h = harness(true);
    // no lines at all: the engine says nothing.
    let current = || true;
    let note = || "the engine exited (code 1)".to_string();
    let engine = engine_with(&h.run, &current, &note, true, 4096, 0.05, true); // silence 0.05 s
    let mut progress = PromptProgress::default();
    let mut last = RunState::default();
    let request = SoloRequest {
        ids: vec![1, 2, 3],
        text: None,
        max_new: 8,
        sampling: None,
        embeddings: None,
        progress: &mut progress,
        last: &mut last,
        stamps: None,
    };
    let cancel = Arc::new(WakeEvent::new());
    let result = run_collect(&engine, request, &cancel, None).0;
    match result {
        Err(SoloFailure::Silent(message)) => {
            assert!(message.starts_with("the engine said nothing for"), "{message}");
            assert!(message.ends_with("; the server ended the engine"), "{message}");
        }
        other => panic!("expected the silence failure, got {other:?}"),
    }
    let state = h.run.state().lock().unwrap();
    assert_eq!(
        state.silent_note.as_deref(),
        Some("the engine and the server lost step (engine_silence_s, 0 = wait forever)")
    );
    assert!(state.ended);
    drop(state);
    assert!(h.killed.load(Ordering::SeqCst) >= 1, "the silent engine was ended");
}

/// A drain that never reaches its DONE is the server ending the engine (Python's
/// `raise self._silent("the engine did not finish the request after it was stopped (STOP) ...")`).
#[test]
fn a_drain_that_never_finishes_is_the_server_ending_the_engine() {
    let h = harness(true);
    push_lines(&h.run, &["T 65\n"]); // no DONE: the drain will not finish
    let current = || true;
    let note = || "the engine exited (code 1)".to_string();
    let engine = engine_with(&h.run, &current, &note, true, 4096, 0.05, true); // silence 0.05 s
    let mut progress = PromptProgress::default();
    let mut last = RunState::default();
    let request = SoloRequest {
        ids: vec![1, 2, 3],
        text: None,
        max_new: 8,
        sampling: None,
        embeddings: None,
        progress: &mut progress,
        last: &mut last,
        stamps: None,
    };
    let cancel = Arc::new(WakeEvent::new());
    let mut tokens = Vec::new();
    let mut emit = |item: SoloYield| -> SoloFlow {
        if let SoloYield::Token(token) = item {
            tokens.push(token.id);
            return SoloFlow::Stop;
        }
        SoloFlow::Continue
    };
    let result = generate_once(&engine, request, &cancel, None, &mut emit);
    match result {
        Err(SoloFailure::Silent(message)) => {
            assert!(
                message.contains("did not finish the request after it was stopped (STOP) within"),
                "{message}"
            );
        }
        other => panic!("expected the drain silence, got {other:?}"),
    }
    assert_eq!(tokens, vec![65]);
    let written = String::from_utf8(h.sink.lock().unwrap().clone()).unwrap();
    assert!(written.contains("STOP\n"), "the drained run stopped the engine: {written:?}");
    assert!(h.killed.load(Ordering::SeqCst) >= 1, "the silent engine was ended");
}

/// Ten seconds of engine silence heartbeats the consumer (Python's
/// `time.monotonic() - beat >= 10.0: yield None`). A real 10 s, so it is `#[ignore]`d.
#[ignore = "a real 10 s of engine silence; run with cargo test -- --ignored"]
#[test]
fn ten_seconds_of_silence_heartbeats_the_consumer() {
    let h = harness(true);
    // A feeder that ends the request a moment after the heartbeat is due.
    let feeder = {
        let lines = Arc::clone(h.run.lines());
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(10_300));
            lines.put_line("DONE 1 2 1.0 1.0 length 0 0 5\n");
        })
    };
    let current = || true;
    let note = || "the engine exited (code 1)".to_string();
    let engine = engine_with(&h.run, &current, &note, true, 4096, 0.0, true); // silence 0: wait forever
    let mut progress = PromptProgress::default();
    let mut last = RunState::default();
    let request = SoloRequest {
        ids: vec![1, 2, 3],
        text: None,
        max_new: 8,
        sampling: None,
        embeddings: None,
        progress: &mut progress,
        last: &mut last,
        stamps: None,
    };
    let cancel = Arc::new(WakeEvent::new());
    let mut beats = 0;
    let mut emit = |item: SoloYield| -> SoloFlow {
        if let SoloYield::Heartbeat = item {
            beats += 1;
        }
        SoloFlow::Continue
    };
    let result = generate_once(&engine, request, &cancel, None, &mut emit);
    feeder.join().unwrap();
    assert!(result.is_ok(), "{result:?}");
    assert!(beats >= 1, "ten seconds of silence must heartbeat at least once");
}

// --- The media request: the re-read retry (NamedMedia in test_media_retry.py) ----------------

/// An engine refusal carrying this message — Python's `EngineError(message)`, which is a
/// `SoloFailure::Request(RequestError::Engine(_))`.
fn engine_failure(message: &str) -> SoloFailure {
    SoloFailure::Request(RequestError::Engine(message.to_string()))
}

/// A scripted media file: a fixed handle, the count of read notes, and the scripted result of each
/// supply. Mirrors the `media` mock of `test_media_retry.py`.
struct FakeMedia {
    handle: String,
    reads: usize,
    supply_results: VecDeque<bool>,
    supply_errors: Vec<String>,
}

impl FakeMedia {
    fn new(handle: &str, supply_results: Vec<bool>) -> Self {
        FakeMedia {
            handle: handle.to_string(),
            reads: 0,
            supply_results: supply_results.into(),
            supply_errors: Vec::new(),
        }
    }
}

impl MediaSupply for FakeMedia {
    fn handle(&self) -> String {
        self.handle.clone()
    }
    fn note_read(&mut self) {
        self.reads += 1;
    }
    fn supply(&mut self, error: &str) -> bool {
        self.supply_errors.push(error.to_string());
        self.supply_results.pop_front().unwrap_or(false)
    }
}

/// One scripted item of a pass: a yield, or the engine error that ends the pass.
enum Scripted {
    Token(i64),
    Heartbeat,
    Fail(SoloFailure),
}

/// A scripted inner request: each pass yields fixed items and ends on a fixed error (or Ok). It
/// records the `(ids, max_new, gprompt)` and the embeddings handle of every call, mirroring the
/// `sent` list the Python tests assert against.
struct FakeInner {
    passes: VecDeque<Vec<Scripted>>,
    sent: Vec<(Vec<i64>, i64, Option<i64>)>,
    embeddings_seen: Vec<Option<String>>,
}

impl FakeInner {
    fn new(passes: Vec<Vec<Scripted>>) -> Self {
        FakeInner {
            passes: passes.into(),
            sent: Vec::new(),
            embeddings_seen: Vec::new(),
        }
    }
}

impl MediaInner for FakeInner {
    fn run_pass(
        &mut self,
        ids: &[i64],
        max_new: i64,
        sampling: &Sampling,
        embeddings: Option<&str>,
        emit: &mut dyn FnMut(SoloYield) -> SoloFlow,
    ) -> Result<(), SoloFailure> {
        self.sent.push((ids.to_vec(), max_new, sampling.gprompt));
        self.embeddings_seen.push(embeddings.map(String::from));
        let pass = self.passes.pop_front().unwrap_or_default();
        for item in pass {
            let flow = match item {
                Scripted::Token(id) => emit(SoloYield::Token(PickToken { id, lp: None })),
                Scripted::Heartbeat => emit(SoloYield::Heartbeat),
                Scripted::Fail(failure) => return Err(failure),
            };
            if flow == SoloFlow::Stop {
                return Ok(());
            }
        }
        Ok(())
    }
}

/// The rows the engine asks for are supplied until the request runs: heartbeats and tokens pass
/// through in order, the media is read once, and the supply calls carry the exact refusals.
#[test]
fn the_rows_asked_for_are_supplied_until_the_request_runs() {
    let mut inner = FakeInner::new(vec![
        vec![
            Scripted::Heartbeat,
            Scripted::Fail(engine_failure(&format!("{MEDIA_NEEDED}0"))),
        ],
        vec![Scripted::Fail(engine_failure(&format!("{MEDIA_NEEDED}0,1")))],
        vec![
            Scripted::Heartbeat,
            Scripted::Token(41),
            Scripted::Token(42),
        ],
    ]);
    let mut media = FakeMedia::new("req.sve", vec![true, true]);
    let cancel = Arc::new(WakeEvent::new());
    let mut sampling = Sampling::default();
    let mut out = Vec::new();
    let mut emit = |item: SoloYield| -> SoloFlow {
        out.push(item);
        SoloFlow::Continue
    };
    let result = generate_media(
        &mut inner,
        &mut media,
        &cancel,
        vec![1],
        1,
        &mut sampling,
        &mut emit,
    );
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(
        out,
        vec![
            SoloYield::Heartbeat,
            SoloYield::Heartbeat,
            SoloYield::Token(PickToken { id: 41, lp: None }),
            SoloYield::Token(PickToken { id: 42, lp: None }),
        ]
    );
    assert_eq!(
        media.supply_errors,
        vec![
            format!("{MEDIA_NEEDED}0"),
            format!("{MEDIA_NEEDED}0,1"),
        ],
    );
    assert_eq!(media.reads, 1);
}

/// The media counts as read at the first token only: not at a heartbeat, and not again at a later
/// token.
#[test]
fn media_counts_as_read_at_the_first_token_only() {
    let mut inner = FakeInner::new(vec![vec![
        Scripted::Heartbeat,
        Scripted::Token(41),
        Scripted::Token(42),
    ]]);
    let mut media = FakeMedia::new("req.sve", vec![]);
    let cancel = Arc::new(WakeEvent::new());
    let mut sampling = Sampling::default();
    let mut emit = |item: SoloYield| -> SoloFlow {
        let _ = item;
        SoloFlow::Continue
    };
    let result = generate_media(
        &mut inner,
        &mut media,
        &cancel,
        vec![1],
        1,
        &mut sampling,
        &mut emit,
    );
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(media.reads, 1, "read is noted at the first token only");
}

/// A reply that lost its slot after emitting some tokens goes on after them: the prompt grows to
/// include them, the cap shrinks by their count, and a grammar in force learns where the prompt
/// ends and the reply starts.
#[test]
fn a_reply_that_lost_its_slot_goes_on_after_its_tokens() {
    let mut inner = FakeInner::new(vec![
        vec![
            Scripted::Token(41),
            Scripted::Token(42),
            Scripted::Fail(engine_failure(&format!("{MEDIA_NEEDED}0"))),
        ],
        vec![Scripted::Token(43)],
    ]);
    let mut media = FakeMedia::new("req.sve", vec![true]);
    let cancel = Arc::new(WakeEvent::new());
    let mut sampling = Sampling {
        grammar: Some(json!("g")),
        ..Sampling::default()
    };
    let mut out = Vec::new();
    let mut emit = |item: SoloYield| -> SoloFlow {
        out.push(item);
        SoloFlow::Continue
    };
    let result = generate_media(
        &mut inner,
        &mut media,
        &cancel,
        vec![1, 2],
        5,
        &mut sampling,
        &mut emit,
    );
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(
        out,
        vec![
            SoloYield::Token(PickToken { id: 41, lp: None }),
            SoloYield::Token(PickToken { id: 42, lp: None }),
            SoloYield::Token(PickToken { id: 43, lp: None }),
        ]
    );
    // The second pass goes on after the tokens: the prompt grew to them, the cap shrank by their
    // count, and the grammar learned where the prompt ends.
    assert_eq!(inner.sent[0], (vec![1, 2], 5, None));
    assert_eq!(inner.sent[1], (vec![1, 2, 41, 42], 3, Some(2)));
    assert_eq!(media.reads, 1);
}

/// A request that cannot be helped fails: either the engine asks for rows the file cannot supply
/// (supply returns false), or the engine refuses for a reason that is not a media refusal. Both
/// fail after a single pass.
#[test]
fn a_request_that_cannot_be_helped_fails() {
    let cancel = Arc::new(WakeEvent::new());
    let mut sampling = Sampling::default();
    let mut emit = |item: SoloYield| -> SoloFlow {
        let _ = item;
        SoloFlow::Continue
    };

    // The engine asks for rows the file cannot supply.
    let mut inner =
        FakeInner::new(vec![vec![Scripted::Fail(engine_failure(&format!("{MEDIA_NEEDED}0")))] ]);
    let mut media = FakeMedia::new("req.sve", vec![false]);
    let result = generate_media(
        &mut inner,
        &mut media,
        &cancel,
        vec![1],
        1,
        &mut sampling,
        &mut emit,
    );
    assert!(matches!(result, Err(SoloFailure::Request(_))));
    assert_eq!(inner.sent.len(), 1, "one pass");

    // The engine refuses for a reason that is not a media refusal: it propagates, also after one
    // pass, and supply is never reached.
    let mut inner = FakeInner::new(vec![vec![Scripted::Fail(engine_failure("another refusal"))]]);
    let mut media = FakeMedia::new("req.sve", vec![true]);
    let mut sampling = Sampling::default();
    let result = generate_media(
        &mut inner,
        &mut media,
        &cancel,
        vec![1],
        1,
        &mut sampling,
        &mut emit,
    );
    assert!(matches!(result, Err(SoloFailure::Request(_))));
    assert_eq!(inner.sent.len(), 1);
    assert!(media.supply_errors.is_empty());
}

/// A cancelled request is not sent again: the refusal is met with the cancel already set, and the
/// request ends without a supply.
#[test]
fn a_cancelled_request_is_not_sent_again() {
    let mut inner =
        FakeInner::new(vec![vec![Scripted::Fail(engine_failure(&format!("{MEDIA_NEEDED}0")))] ]);
    let mut media = FakeMedia::new("req.sve", vec![true]);
    let cancel = Arc::new(WakeEvent::new());
    cancel.set();
    let mut sampling = Sampling::default();
    let mut out = Vec::new();
    let mut emit = |item: SoloYield| -> SoloFlow {
        out.push(item);
        SoloFlow::Continue
    };
    let result = generate_media(
        &mut inner,
        &mut media,
        &cancel,
        vec![1],
        1,
        &mut sampling,
        &mut emit,
    );
    assert!(result.is_ok(), "{result:?}");
    assert!(out.is_empty());
    assert!(
        media.supply_errors.is_empty(),
        "supply is not called after the cancel"
    );
}

// --- The request dispatcher: the embeddings routing (MediaRetry in test_media_retry.py) ------

/// A missing media handle retries once with the legacy embeddings: the cached handle is sent, the
/// engine says "media cache miss" before the first token, the verified bytes are rewritten, and the
/// request goes out again carrying the legacy path.
#[test]
fn a_missing_media_handle_retries_once_with_legacy_embeddings() {
    let mut inner = FakeInner::new(vec![
        vec![
            Scripted::Heartbeat,
            Scripted::Fail(engine_failure("media cache miss")),
        ],
        vec![Scripted::Token(41)],
    ]);
    let mut legacy = || Ok::<String, SoloFailure>("verified.sve".to_string());
    let embeddings = RequestEmbeddings::Manifest {
        handle: "cached-handle",
        legacy: &mut legacy,
    };
    let cancel = Arc::new(WakeEvent::new());
    let mut sampling = Sampling::default();
    let mut out = Vec::new();
    let mut emit = |item: SoloYield| -> SoloFlow {
        out.push(item);
        SoloFlow::Continue
    };
    let result = generate(
        &mut inner,
        embeddings,
        &cancel,
        vec![1],
        1,
        &mut sampling,
        &mut emit,
    );
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(
        out,
        vec![
            SoloYield::Heartbeat,
            SoloYield::Token(PickToken { id: 41, lp: None }),
        ]
    );
    // The first pass carries the cached handle; the retry carries the legacy path.
    assert_eq!(
        inner.embeddings_seen,
        vec![
            Some("cached-handle".to_string()),
            Some("verified.sve".to_string()),
        ]
    );
}

/// A failure after the first token is not replayed: a token was already emitted, so the cache miss
/// propagates instead of being retried.
#[test]
fn a_failure_after_the_first_token_is_not_replayed() {
    let mut inner = FakeInner::new(vec![vec![
        Scripted::Token(41),
        Scripted::Fail(engine_failure("media cache miss")),
    ]]);
    let mut legacy = || Ok::<String, SoloFailure>("verified.sve".to_string());
    let embeddings = RequestEmbeddings::Manifest {
        handle: "cached-handle",
        legacy: &mut legacy,
    };
    let cancel = Arc::new(WakeEvent::new());
    let mut sampling = Sampling::default();
    let mut out = Vec::new();
    let mut emit = |item: SoloYield| -> SoloFlow {
        out.push(item);
        SoloFlow::Continue
    };
    let result = generate(
        &mut inner,
        embeddings,
        &cancel,
        vec![1],
        1,
        &mut sampling,
        &mut emit,
    );
    match result {
        Err(SoloFailure::Request(request)) => {
            assert!(request.is_engine());
            assert_eq!(request.message(), "media cache miss");
        }
        other => panic!("expected the cache miss, got {other:?}"),
    }
    assert_eq!(
        out,
        vec![SoloYield::Token(PickToken { id: 41, lp: None })],
        "the token before the miss was emitted"
    );
    assert_eq!(
        inner.embeddings_seen.len(),
        1,
        "a miss after a token is not replayed"
    );
}

/// A cancelled miss does not retry: the cancel is already set, so the request ends quietly.
#[test]
fn a_cancelled_miss_does_not_retry() {
    let mut inner =
        FakeInner::new(vec![vec![Scripted::Fail(engine_failure("media cache miss"))]]);
    let mut legacy = || Ok::<String, SoloFailure>("verified.sve".to_string());
    let embeddings = RequestEmbeddings::Manifest {
        handle: "cached-handle",
        legacy: &mut legacy,
    };
    let cancel = Arc::new(WakeEvent::new());
    cancel.set();
    let mut sampling = Sampling::default();
    let mut out = Vec::new();
    let mut emit = |item: SoloYield| -> SoloFlow {
        out.push(item);
        SoloFlow::Continue
    };
    let result = generate(
        &mut inner,
        embeddings,
        &cancel,
        vec![1],
        1,
        &mut sampling,
        &mut emit,
    );
    assert!(result.is_ok(), "{result:?}");
    assert!(out.is_empty());
    assert_eq!(
        inner.embeddings_seen.len(),
        1,
        "a cancelled miss is not retried"
    );
}

/// A fallback failure is not replayed: the retry itself fails, and — the retry not being caught —
/// its failure propagates.
#[test]
fn a_fallback_failure_is_not_replayed() {
    let mut inner = FakeInner::new(vec![
        vec![Scripted::Fail(engine_failure("media cache miss"))],
        vec![Scripted::Fail(engine_failure("media cache miss"))],
    ]);
    let mut legacy = || Ok::<String, SoloFailure>("verified.sve".to_string());
    let embeddings = RequestEmbeddings::Manifest {
        handle: "cached-handle",
        legacy: &mut legacy,
    };
    let cancel = Arc::new(WakeEvent::new());
    let mut sampling = Sampling::default();
    let mut emit = |item: SoloYield| -> SoloFlow {
        let _ = item;
        SoloFlow::Continue
    };
    let result = generate(
        &mut inner,
        embeddings,
        &cancel,
        vec![1],
        1,
        &mut sampling,
        &mut emit,
    );
    match result {
        Err(SoloFailure::Request(request)) => {
            assert!(request.is_engine());
            assert_eq!(request.message(), "media cache miss");
        }
        other => panic!("expected the cache miss, got {other:?}"),
    }
    assert_eq!(
        inner.embeddings_seen.len(),
        2,
        "the retry ran once and its failure propagated"
    );
    assert_eq!(inner.embeddings_seen[1], Some("verified.sve".to_string()));
}

/// A plain request (no embeddings) goes out once, carrying no handle.
#[test]
fn a_plain_request_goes_out_once_without_a_handle() {
    let mut inner = FakeInner::new(vec![vec![Scripted::Token(41)]]);
    let cancel = Arc::new(WakeEvent::new());
    let mut sampling = Sampling::default();
    let mut out = Vec::new();
    let mut emit = |item: SoloYield| -> SoloFlow {
        out.push(item);
        SoloFlow::Continue
    };
    let result = generate(
        &mut inner,
        RequestEmbeddings::None,
        &cancel,
        vec![1],
        1,
        &mut sampling,
        &mut emit,
    );
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(out, vec![SoloYield::Token(PickToken { id: 41, lp: None })]);
    assert_eq!(
        inner.embeddings_seen,
        vec![None],
        "a plain request carries no handle"
    );
}

/// A request carrying an engine handle goes out once, carrying it.
#[test]
fn a_handle_request_goes_out_once_carrying_it() {
    let mut inner = FakeInner::new(vec![vec![Scripted::Token(41)]]);
    let cancel = Arc::new(WakeEvent::new());
    let mut sampling = Sampling::default();
    let mut out = Vec::new();
    let mut emit = |item: SoloYield| -> SoloFlow {
        out.push(item);
        SoloFlow::Continue
    };
    let result = generate(
        &mut inner,
        RequestEmbeddings::Handle("emb-42"),
        &cancel,
        vec![1],
        1,
        &mut sampling,
        &mut emit,
    );
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(out, vec![SoloYield::Token(PickToken { id: 41, lp: None })]);
    assert_eq!(
        inner.embeddings_seen,
        vec![Some("emb-42".to_string())]
    );
}
