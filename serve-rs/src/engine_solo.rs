//! The solo run: the line-handling state machine AND the request's IO half, the two halves of
//! `serve/engine/process_solo.py::_generate_once`.
//!
//! [`SoloRun::feed`] is the state half: it takes one engine line — exactly the lines the reader
//! (`engine_run.rs`) has already routed to this request — and returns the event the run loop acts
//! on: the generated token, a heartbeat, the run's end, or nothing. [`generate_once`] is the IO
//! half: it writes the payload, attaches the cancel/stop wakes, polls `run.lines`, drives
//! [`SoloRun::feed`], and runs the STOP-and-drain `finally`. [`generate`] is the request dispatcher
//! of `process_solo.py::generate`: it routes a request's embeddings to a plain send, the media
//! re-read retry ([`generate_media`]), or the "media cache miss" retry ([`generate_manifest`]) behind
//! the [`MediaSupply`]/[`MediaInner`] seams. The batch dispatch (`generate_batched`) is not ported —
//! it needs the engine manager's batch shared state.
//!
//! The state `SoloRun` folds a run into is borrowed, not owned, because the request outlives the
//! loop: the text prompt (`PromptText`), the run's [`ProgressDeadline`], the engine-level
//! prompt-read state ([`PromptProgress`], Python's `tl.state`) and the per-request [`RunState`]
//! (whose `last` stats the handler reads after the run). Only the P-line logprob (`lp`) and the
//! model's `max_context` are this loop's own.
#![allow(dead_code)] // TODO(p4-handler): the HTTP handler calls generate_once per request.

use crate::engine_control::{
    attach_wake, monotonic_secs, ProgressDeadline, QueueEmpty, WakeEvent, WAIT_CAP_S,
};
use crate::engine_lines::request_err;
use crate::engine_run::{EngineRun, QueueItem};
use crate::media_file::MEDIA_NEEDED;
use crate::engine_slots::is_digit_word;
use crate::engine_stats::{PromptProgress, RunState};
use crate::engine::{build_gent_payload, build_ids_payload, Sampling};
use crate::errors::RequestError;
use crate::logprobs::{self, PickToken};
use crate::prompt::PromptText;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

/// What one engine line makes a solo run do — the event `_generate_once` yields or acts on.
#[derive(Debug, Clone, PartialEq)]
pub enum SoloLine {
    /// Emit the generated token, carrying the P line's logprobs when the engine sent one for it
    /// (Python's `yield logprob_token(int(line[2:]), lp)`).
    Token(PickToken),
    /// Emit a heartbeat (Python's `yield None`): a PT/PP/PL line, which resets the 10 s wait.
    Heartbeat,
    /// The run ended at its DONE line (Python's `done = True; return`); the driver stops without
    /// draining.
    Done,
    /// The run failed at its ERR line (Python's `done = True; raise request_err(...)`).
    Err(RequestError),
    /// `cancel` was set after a T/PP/PL line: the run ends without emitting, and — because
    /// `done` is still false — the driver's STOP-and-drain `finally` runs (Python's `return`).
    Cancelled,
    /// The line updated state only; emit nothing and keep reading (a P logprob line, a RESUME
    /// line, or a line the solo path does not parse).
    Silent,
}

/// One solo run's line-handling state: `_generate_once`'s per-line loop over an engine's output.
///
/// Borrowed state (text prompt, deadline, prompt-read state, run stats) is owned by the request
/// and the driver, so the driver can read `run.last` and the progress figures after the loop.
pub struct SoloRun<'a> {
    /// The request's text prompt, when it was sent as text (GENT). `None` for an ids prompt (GEN/
    /// GENI): a PT line then matches no branch, as Python's `and text is not None` decides.
    text: Option<&'a mut PromptText>,
    /// The run's progress deadline (the 10 s heartbeat / silence accounting).
    clock: &'a mut ProgressDeadline,
    /// The engine-level prompt-read state (Python's `self.progress`/`prefill_tok_s_mean` and the
    /// thread-local `tl.state`).
    progress: &'a mut PromptProgress,
    /// The per-request run stats; its `last` is what the handler reports after the run.
    run: &'a mut RunState,
    /// The model's `--max-context`, passed to `set_counted` as the context a counted prompt must
    /// fit. Python's `self.max_context`.
    max_context: i64,
    /// The P line of the next T line (logprobs), consumed by that T line. Python's `lp`.
    lp: Option<(i64, f64, Vec<(i64, f64)>)>,
}

impl<'a> SoloRun<'a> {
    pub fn new(
        text: Option<&'a mut PromptText>,
        clock: &'a mut ProgressDeadline,
        progress: &'a mut PromptProgress,
        run: &'a mut RunState,
        max_context: i64,
    ) -> Self {
        SoloRun {
            text,
            clock,
            progress,
            run,
            max_context,
            lp: None,
        }
    }

    /// Fold one engine line into the run and return what the driver does about it. `cancelled` is
    /// `cancel.is_set()` at the moment the line was read: Python re-checks the Event inside the
    /// T/PP/PL branches, after the state update and before the yield, so a cancel that lands
    /// mid-line ends the run without emitting that line's token or heartbeat.
    pub fn feed(&mut self, line: &str, cancelled: bool) -> SoloLine {
        // The P line carries the logprobs for the next T line; it emits nothing (Python's `continue`).
        if line.starts_with("P ") {
            let fields: Vec<String> = line.split_whitespace().skip(1).map(String::from).collect();
            self.lp = logprobs::parse_line(&fields);
            return SoloLine::Silent;
        }
        if let Some(rest) = line.strip_prefix("T ") {
            self.clock.token();
            if cancelled {
                return SoloLine::Cancelled;
            }
            // Python's `int(line[2:])` raises on a malformed id; the engine always sends one, and
            // a parse failure here leaves the P line unconsumed, as the raise would.
            return match rest.trim().parse::<i64>() {
                Ok(tid) => SoloLine::Token(logprobs::token(tid, self.lp.take())),
                Err(_) => SoloLine::Silent,
            };
        }
        if line.starts_with("PT ") {
            // Python's `elif line.startswith("PT ") and text is not None`: with no text prompt a
            // PT line matches no branch and updates nothing.
            if let Some(text) = self.text.as_deref_mut() {
                let f: Vec<&str> = line.split_whitespace().collect();
                if f.len() >= 3 && is_digit_word(f[1]) && is_digit_word(f[2].trim_start_matches('-')) {
                    let n = f[1].parse().unwrap_or(0);
                    let cap = f[2].parse().unwrap_or(0);
                    text.set_counted(n, cap, Some(self.max_context));
                    self.clock.pt(n, cap);
                }
                return SoloLine::Heartbeat;
            }
        } else if line.starts_with("PP ") {
            // The digit guard is Python's; `_note_read` and the deadline only move on a counted line,
            // but every PP line heartbeats (the cancel check and `yield None` sit outside the guard).
            let f: Vec<&str> = line.split_whitespace().collect();
            if f.len() >= 3 && is_digit_word(f[1]) && is_digit_word(f[2]) {
                self.progress.note_read(&f);
                self.progress.prefill_tok_s_mean = if f.len() >= 5 {
                    f[4].parse().ok()
                } else {
                    None
                };
                self.clock
                    .pp(f[1].parse().unwrap_or(0), self.progress.prefill_tok_s_mean.unwrap_or(0.0));
            }
            if cancelled {
                return SoloLine::Cancelled;
            }
            return SoloLine::Heartbeat;
        } else if line.starts_with("PL ") {
            // `_note_live` runs on every PL line (a line that is not a progress line changes
            // nothing); only a counted line moves the deadline.
            self.progress.note_live(line);
            let f: Vec<&str> = line.split_whitespace().collect();
            if f.len() >= 3 && is_digit_word(f[1]) && is_digit_word(f[2]) {
                self.clock
                    .live(f[1].parse().unwrap_or(0), Some(f[2].parse().unwrap_or(0)));
            }
            if cancelled {
                return SoloLine::Cancelled;
            }
            return SoloLine::Heartbeat;
        } else if line.starts_with("RESUME ") {
            // Reused tokens: the first chunk starts after them. No yield — Python's `try`/`except
            // (IndexError, ValueError)` skips a RESUME with no usable count.
            self.progress.note_resume(line);
            let f: Vec<&str> = line.split_whitespace().collect();
            if let Some(n) = f.get(1).and_then(|word| word.parse::<i64>().ok()) {
                self.clock.resume(n);
            }
            return SoloLine::Silent;
        } else if line.starts_with("DONE") {
            let pp = self.progress.prompt_progress();
            self.run.parse_done(line, pp.cap, pp.prompt);
            return SoloLine::Done;
        } else if line.starts_with("ERR") {
            // `err = line[4:].strip()`; the text prompt explains a coded error, else the raw text
            // stands. `request_err` decides Client/KvRoom/Overflow/Engine from the code.
            let err = line.get(4..).unwrap_or("").trim().to_string();
            let shown = self.text.as_deref_mut().map(|text| text.explain(&err));
            return SoloLine::Err(request_err(&err, shown.as_deref()));
        }
        // A line the solo path does not parse updates nothing and emits nothing.
        SoloLine::Silent
    }

    /// The current allowance (Python's `clock.allow`); `0.0` means the deadline never expires.
    pub fn allow(&self) -> f64 {
        self.clock.allow
    }

    /// The moment this request's deadline expires, given the shared batch progress (Python's
    /// `clock.deadline(batch_progress)`).
    pub fn deadline(&self, batch_progress: f64) -> f64 {
        self.clock.deadline(batch_progress)
    }

    /// The clock this deadline runs on (Python's `time.monotonic()`).
    pub fn now(&self) -> f64 {
        self.clock.now()
    }

    /// Whether the deadline has passed (Python's `clock.expired(now, batch_progress)`).
    pub fn expired(&self, now: f64, batch_progress: f64) -> bool {
        self.clock.expired(now, batch_progress)
    }

    /// The moment the deadline was last renewed (Python's `clock.progress_at`).
    pub fn progress_at(&self) -> f64 {
        self.clock.progress_at
    }
}

// ---------------------------------------------------------------------------
// The IO half: the request's line loop (`process_solo.py::_generate_once`)
// ---------------------------------------------------------------------------

/// The base wait for the next engine line, seconds (Python's `wait = 10.0`).
const WAIT_BASE_S: f64 = 10.0;
/// The heartbeat interval, seconds: a request that hears nothing for this long gets a heartbeat
/// (Python's `time.monotonic() - beat >= 10.0`). The control-line wait heartbeats at the same
/// interval (`_take_control`), so the batched path reuses this.
pub(crate) const HEARTBEAT_S: f64 = 10.0;
/// The run's silent note once the server has ended a silent engine (Python's `_mark_silent`).
pub(crate) const SILENT_NOTE: &str = "the engine and the server lost step (engine_silence_s, 0 = wait forever)";
/// How long the silent-engine path waits for the killed child (Python's `proc.wait(timeout=20)`).
pub(crate) const KILL_WAIT_S: u64 = 20;

/// How a solo run ends when it does not complete: Python's `EngineDied`, `EngineSilent` (a subclass
/// of `EngineDied`) and the `request_err` of the engine's `ERR` line.
#[derive(Debug, Clone, PartialEq)]
pub enum SoloFailure {
    /// Python's `EngineDied`: the engine is gone, its stdin pipe is gone, or it restarted mid-request.
    Died(String),
    /// Python's `EngineSilent`: the engine lost step with the server (its silence deadline passed, or
    /// the drain after a STOP never finished) and the server ended it, so the next request restarts it.
    Silent(String),
    /// The engine's `ERR` line classified by [`request_err`], or the [`RequestError::Overflow`] of a
    /// text prompt that does not fit its context (Python's `ContextOverflow` is a `ValueError`).
    Request(RequestError),
}

impl SoloFailure {
    /// The message the server shows for it (Python's `str(exception)`).
    pub fn message(&self) -> &str {
        match self {
            SoloFailure::Died(message) | SoloFailure::Silent(message) => message,
            SoloFailure::Request(request) => request.message(),
        }
    }

    /// Whether the engine itself is gone or the server ended it — Python's `EngineDied` family
    /// (`EngineSilent` is a subclass of it), which the handler words with the restart hint.
    pub fn is_engine_death(&self) -> bool {
        matches!(self, SoloFailure::Died(_) | SoloFailure::Silent(_))
    }
}

/// What a solo run yields to its consumer — Python's `yield logprob_token(...)` and `yield None`.
#[derive(Debug, Clone, PartialEq)]
pub enum SoloYield {
    /// A generated token, with the P line's logprobs when the engine sent one for it.
    Token(PickToken),
    /// A heartbeat (Python's `yield None`): a PT/PP/PL line, or ten seconds of engine silence.
    Heartbeat,
}

/// What the consumer answers a yield with — the body of Python's `for token in ...` loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SoloFlow {
    /// Read on.
    Continue,
    /// The consumer left early (Python's `break`): the run's STOP-and-drain `finally` runs.
    Stop,
}

/// The engine-side context a solo run's loop reads: the parts of `ProcessEngine` and of the request
/// `_generate_once` touches. The run it drives ([`EngineRun`]), the two seams the restart check and
/// the death message need (Python's `self._run is run` and `self.death_note()`), and the engine's
/// `can_stop`/`max_context`/`silence_s`/`text_prompt` figures.
pub struct SoloEngine<'a> {
    /// The run this request drives (Python's `self._run`, captured at the request's start).
    pub run: &'a EngineRun,
    /// Whether the captured run is still the engine's current one (Python's `self._run is run`):
    /// false once the engine has restarted, which ends the request with an [`SoloFailure::Died`].
    pub is_current: &'a dyn Fn() -> bool,
    /// What is known of why the engine ended (Python's `self.death_note()`), for the
    /// [`SoloFailure::Died`] message.
    pub death_note: &'a dyn Fn() -> String,
    /// Whether the engine can stop early (Python's `self.can_stop`, the READY line's `stop` flag).
    pub can_stop: bool,
    /// The model's `--max-context` (Python's `self.max_context`).
    pub max_context: i64,
    /// The silence allowance, seconds; `0.0` waits forever (Python's `self.silence_s`).
    pub silence_s: f64,
    /// Whether this engine takes text prompts (Python's truthy `self.info.get("text_prompt")`).
    pub text_prompt: bool,
}

/// One solo request: the prompt (ids or text), its cap, the sampling, the embeddings handle, and
/// the per-request state the run folds into. Mirrors `_generate_once`'s parameters plus the
/// per-request [`PromptProgress`]/[`RunState`] the Python `ProcessEngine` carries on `self`.
pub struct SoloRequest<'a> {
    /// The prompt's token ids (Python's `ids` when it is not a [`PromptText`]).
    pub ids: Vec<i64>,
    /// The text prompt (Python's `ids` when it IS a [`PromptText`]); `None` for an ids prompt.
    pub text: Option<&'a mut PromptText>,
    /// The answer cap (Python's `max_new`).
    pub max_new: i64,
    /// The sampling keys (Python's `sampling or {}`); `None` sends no keys.
    pub sampling: Option<&'a Sampling>,
    /// The embeddings handle (Python's `embeddings`), stringified; `Some` sends a `GENI` line.
    pub embeddings: Option<&'a str>,
    /// The per-request prompt-read state (Python's `tl.state` and the engine-level figures); the
    /// run loop resets it and folds the run's PP/PL/RESUME lines into it.
    pub progress: &'a mut PromptProgress,
    /// The per-request run stats; its `last` is what the handler reports after the run.
    pub last: &'a mut RunState,
    /// The request's timing stamps (Python's `stamps`); `admitted` is set once the engine has the prompt.
    pub stamps: Option<&'a mut HashMap<String, f64>>,
}

/// Wall-clock seconds since the UNIX epoch (Python's `time.time()`), for the request's stamps.
fn wall_clock_secs() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs_f64())
        .unwrap_or(0.0)
}

/// Python's `ProcessEngine._silent`: mark the run silent, end the child so the next request restarts
/// it, and word the [`SoloFailure::Silent`]. The child's `wait` is best-effort, as Python's
/// `except (OSError, AttributeError, subprocess.TimeoutExpired): pass` makes it.
fn silent(run: &EngineRun, what: &str) -> SoloFailure {
    {
        let mut state = run.state().lock().unwrap();
        state.silent_note = Some(SILENT_NOTE.to_string());
        state.ended = true;
    }
    if let Some(proc) = run.proc() {
        proc.kill();
        let _ = proc.wait(Duration::from_secs(KILL_WAIT_S));
    }
    SoloFailure::Silent(format!("{what}; the server ended the engine"))
}

/// Drive one solo request against the engine's run: write the prompt, read the engine's lines as
/// they come, yield the tokens and heartbeats to `emit`, and run the STOP-and-drain `finally` when
/// the request ends before its DONE. This is the IO half of `process_solo.py::_generate_once`; the
/// per-line state machine it drives is [`SoloRun::feed`].
///
/// Python's generator yields each token and the consumer's `break` closes it; here `emit` answers
/// each yield with [`SoloFlow`], and [`SoloFlow::Stop`] is the consumer leaving early — the run's
/// `finally` (STOP the engine, then drain its lines to the DONE) runs before this returns. A drain
/// that never finishes comes back as [`SoloFailure::Silent`]; Python lets that raise surface only
/// on the cancel paths (a consumer `break` lets it die with the closed generator), so callers that
/// leave early should treat it as the engine's fate, not the request's.
///
/// One piece of Python's `_generate_once` is not here: the `yield from self.generate_batched(...)`
/// dispatch for a batch engine (process_solo.py:91-94 — `generate_batched` is unported, so the
/// dispatch lands with the engine manager). The outer `generate`'s media-`supply` and "media cache
/// miss" retries are [`generate_media`] and [`generate_manifest`], reached through [`generate`].
pub fn generate_once(
    engine: &SoloEngine,
    request: SoloRequest,
    cancel: &Arc<WakeEvent>,
    stop_soon: Option<&Arc<WakeEvent>>,
    emit: &mut dyn FnMut(SoloYield) -> SoloFlow,
) -> Result<(), SoloFailure> {
    let run = engine.run;
    let is_current = engine.is_current;
    let death_note = engine.death_note;
    let can_stop = engine.can_stop;
    let max_context = engine.max_context;
    let silence_s = engine.silence_s;
    let text_prompt = engine.text_prompt;
    let SoloRequest {
        mut ids,
        mut text,
        mut max_new,
        sampling,
        embeddings,
        progress,
        last,
        mut stamps,
    } = request;
    // Python's `embeddings or ...`: an empty handle is falsy, like Python's empty string.
    let embeddings = embeddings.filter(|handle| !handle.is_empty());

    // Python: `if not self.alive(): raise EngineDied("the engine is unavailable; ...")`.
    if !run.alive() {
        return Err(SoloFailure::Died(
            "the engine is unavailable; this request was not sent".to_string(),
        ));
    }
    // Python: a text prompt this engine does not take (or one carrying embeddings) resolves to ids.
    if text.is_some() && (embeddings.is_some() || !text_prompt) {
        if let Some(text) = text.as_deref_mut() {
            let (resolved, settled) = text
                .resolve(max_new, max_context)
                .map_err(|overflow| SoloFailure::Request(RequestError::Overflow(overflow)))?;
            ids = resolved.into_iter().map(|token| token as i64).collect();
            max_new = settled;
        }
        text = None;
    }

    // Python: `self.progress = None; self._reset_read(); self.prefill_tok_s_mean = None`.
    progress.progress = None;
    progress.prefill_tok_s_mean = None;
    progress.reset_read();

    // The payload (Python's GENT for a text prompt, GEN/GENI for ids).
    let no_keys = Sampling::default();
    let sampling = sampling.unwrap_or(&no_keys);
    let payload = match text.as_deref_mut() {
        Some(text) => {
            let body = text.text.clone();
            let plain = text.byte_spans();
            let cuts = text.byte_cuts();
            build_gent_payload(max_new as u32, sampling, &body, &plain, &cuts, text.clip)
                .map_err(|message| SoloFailure::Request(RequestError::Client(message)))?
        }
        None => build_ids_payload(max_new as u32, sampling, &ids, embeddings)
            .map_err(|message| SoloFailure::Request(RequestError::Client(message)))?,
    };

    // Python: write the payload under the write lock; a gone pipe is the engine's death. The run was
    // captured above, so a restart cannot move the write off this request's child.
    run.write_stdin(&payload)
        .map_err(|_| SoloFailure::Died((death_note)()))?;
    // Python: `stamps.setdefault("admitted", time.time())` — the engine reads the prompt from here on.
    if let Some(stamps) = stamps.as_deref_mut() {
        stamps.entry("admitted".to_string()).or_insert_with(wall_clock_secs);
    }

    // The run's own state (Python's `clock`, `beat`, `soft_sent`, `lp`, the wake attaches).
    // Python's `ProgressDeadline(self.silence_s, len(ids))`: `ids` is the PromptText on the GENT
    // path (its `__len__`), else the ids list.
    let prompt_len = match text.as_ref() {
        Some(text) => text.len(),
        None => ids.len() as i64,
    };
    let mut clock = ProgressDeadline::new(silence_s, prompt_len);
    let mut beat = monotonic_secs();
    let mut soft_sent = false;
    let lines = run.lines();
    let detach_cancel = attach_wake(Some(Arc::clone(cancel)), lines);
    let detach_stop = attach_wake(stop_soon.map(Arc::clone), lines);

    let mut done = false;
    let mut outcome: Result<(), SoloFailure> = Ok(());
    {
        let mut solo = SoloRun::new(text, &mut clock, progress, last, max_context);
        'request: loop {
            // Python: `if self._run is not run` — the engine restarted under the request.
            if !(is_current)() {
                done = true;
                outcome = Err(SoloFailure::Died(
                    "the engine restarted during the request".to_string(),
                ));
                break 'request;
            }
            // Python: stop_soon sends one STOP; an engine that cannot stop early skips straight to
            // the drain below.
            if !soft_sent && stop_soon.is_some_and(|event| event.is_set()) {
                if !can_stop {
                    break 'request;
                }
                let _ = run.write_stdin("STOP\n"); // Python swallows the gone-pipe errors here
                soft_sent = true;
            }
            // Python: `if cancel.is_set(): return`.
            if cancel.is_set() {
                break 'request;
            }
            // Python: the deadline caps the wait; a passed deadline ends the request silently.
            let mut wait = WAIT_BASE_S;
            if solo.allow() > 0.0 {
                wait = wait.min(solo.deadline(0.0) - solo.now());
                if wait <= 0.0 {
                    done = true;
                    let silent_for = solo.now() - solo.progress_at();
                    outcome = Err(silent(
                        run,
                        &format!("the engine said nothing for {silent_for:.0} s during the request"),
                    ));
                    break 'request;
                }
            }
            // Python: `lines.get(timeout=min(wait, 0.5))` — the plain poll; a wake arrives at once.
            let item = match lines.get_timeout(Duration::from_secs_f64(wait.min(WAIT_CAP_S))) {
                Ok(item) => item,
                Err(QueueEmpty) => {
                    if cancel.is_set() {
                        break 'request;
                    }
                    if solo.expired(solo.now(), 0.0) {
                        // Enforce the expired deadline before another heartbeat.
                        continue;
                    }
                    let now = solo.now();
                    if now - beat >= HEARTBEAT_S {
                        beat = now;
                        if emit(SoloYield::Heartbeat) == SoloFlow::Stop {
                            break 'request;
                        }
                    }
                    continue;
                }
            };
            match item {
                // Python: `if line is _WAKE: continue`.
                QueueItem::Wake => continue,
                // Python: `if line is None: done = True; raise self._died()`.
                QueueItem::Eof => {
                    done = true;
                    outcome = Err(SoloFailure::Died((death_note)()));
                    break 'request;
                }
                QueueItem::Line(line) => {
                    // Python: `beat = time.monotonic()` — transport liveness for the heartbeat.
                    beat = solo.now();
                    // Python re-checks the cancel Event inside the T/PP/PL branches, after the state
                    // update and before the yield: `cancelled` is that check's answer.
                    let event = solo.feed(&line, cancel.is_set());
                    match event {
                        SoloLine::Token(token) => {
                            if emit(SoloYield::Token(token)) == SoloFlow::Stop {
                                break 'request;
                            }
                        }
                        SoloLine::Heartbeat => {
                            if emit(SoloYield::Heartbeat) == SoloFlow::Stop {
                                break 'request;
                            }
                        }
                        SoloLine::Done => {
                            done = true;
                            break 'request;
                        }
                        SoloLine::Err(request) => {
                            done = true;
                            outcome = Err(SoloFailure::Request(request));
                            break 'request;
                        }
                        // Python's `return` with `done` still false: the drain below runs.
                        SoloLine::Cancelled => break 'request,
                        // A P line, a RESUME line, or a line the solo path does not parse.
                        SoloLine::Silent => {}
                    }
                }
            }
        }
    }

    // Python's `finally`: detach the wakes; a request that ends before its DONE stops the engine
    // and drains its lines to the DONE, so the next request does not inherit a half-read reply.
    detach_cancel();
    detach_stop();
    if !done && (is_current)() {
        if can_stop {
            let _ = run.write_stdin("STOP\n"); // Python swallows the gone-pipe errors here
        }
        // Never wait untimed: this holds the request FIFO. With STOP the whole drain gets the
        // current allowance; without it the engine runs to max_new, so each line only has to come
        // in time.
        let drain_allow = clock.allow;
        let mut heard = monotonic_secs();
        'drain: loop {
            let left = if drain_allow > 0.0 {
                drain_allow - (monotonic_secs() - heard)
            } else {
                f64::INFINITY // Python's `timeout=None` blocks until a line arrives
            };
            let item = if left <= 0.0 {
                outcome = Err(silent(
                    run,
                    &format!(
                        "the engine did not finish the request after it was stopped (STOP) within {drain_allow:.0} s"
                    ),
                ));
                break 'drain;
            } else if left.is_infinite() {
                Ok(lines.get())
            } else {
                lines.get_timeout(Duration::from_secs_f64(left))
            };
            match item {
                Ok(QueueItem::Wake) => continue,
                // Python: `if line is None or line.startswith("ERR"): break`.
                Ok(QueueItem::Eof) => break 'drain,
                Ok(QueueItem::Line(line)) => {
                    if line.starts_with("ERR") {
                        break 'drain;
                    }
                    if line.starts_with("DONE") {
                        // Python: `self._parse_done(line)`.
                        let progress_state = progress.prompt_progress();
                        last.parse_done(&line, progress_state.cap, progress_state.prompt);
                        break 'drain;
                    }
                    if !can_stop {
                        // Without a STOP the engine runs to max_new: each line only has to come in time.
                        heard = monotonic_secs();
                    }
                }
                // Python's `queue.Empty` from the timed get is the drain's timeout; the `left <= 0`
                // check above raises before a zero-or-negative wait, so an Empty here is one too.
                Err(QueueEmpty) => {
                    outcome = Err(silent(
                        run,
                        &format!(
                            "the engine did not finish the request after it was stopped (STOP) within {drain_allow:.0} s"
                        ),
                    ));
                    break 'drain;
                }
            }
        }
    }
    outcome
}

// ---------------------------------------------------------------------------
// The media request: the re-read retry of `process_solo.py::_generate_media`
// ---------------------------------------------------------------------------

/// The engine-coupled half of `MediaFile` the media retry loop drives: the handle the GENI line
/// carries, the note that the engine read the prompt, and the re-supply of refused rows. Production
/// is `MediaFile` — its gather/pin/lock `supply` lands with p3-vision-engine; the media-retry tests
/// inject a scripted one.
pub trait MediaSupply {
    /// The embeddings handle the GENI line carries (Python's `str(media_file)` — its file path, which
    /// a re-supply rewrites).
    fn handle(&self) -> String;
    /// The engine has read this request's prompt: note its media so the next request can name it
    /// instead of carrying its rows (Python's `media.read()`).
    fn note_read(&mut self);
    /// Put the rows `error` (the engine's refusal) asks for back in the file; false when it asks for
    /// none this file lacks, so the request fails instead of being rewritten for nothing (Python's
    /// `media.supply(error)`).
    fn supply(&mut self, error: &str) -> bool;
}

/// One pass of the inner single request the media retry loop replays (Python's `self._generate_once`).
/// Production runs `generate_once` against the engine; the media-retry tests inject a scripted pass.
pub trait MediaInner {
    /// Run one pass with the prompt `ids`, cap `max_new` and `sampling`, carrying the embeddings
    /// handle `embeddings` on the GENI line (`None` sends a plain GEN), emitting tokens/heartbeats to
    /// `emit`. The `Err` is the engine error the pass ended on (Python's `except EngineError as e`).
    fn run_pass(
        &mut self,
        ids: &[i64],
        max_new: i64,
        sampling: &Sampling,
        embeddings: Option<&str>,
        emit: &mut dyn FnMut(SoloYield) -> SoloFlow,
    ) -> Result<(), SoloFailure>;
}

/// The media request of `process_solo.py::_generate_media`: a request whose prompt names pictures or
/// videos the engine may have to read again. Those the engine has read before go by name; when it has
/// to read one again (its conversation is gone) it refuses with [`MEDIA_NEEDED`], the rows are put back
/// in the file, and the request is sent again. That can happen after the first token, when the request
/// moved from the solo run to a slot: it goes on after the tokens it has, with the prompt extended to
/// them and the cap reduced by their count, so the reply continues where it left off.
///
/// `ids` and `max_new` are the request's prompt already resolved to ids — a text prompt is resolved
/// before this, as `_generate_media`'s first lines do. `sampling` gains the `_gprompt` marker when a
/// grammar is in force and the reply must continue past the tokens already generated.
pub fn generate_media(
    inner: &mut dyn MediaInner,
    media: &mut dyn MediaSupply,
    cancel: &Arc<WakeEvent>,
    mut ids: Vec<i64>,
    mut max_new: i64,
    sampling: &mut Sampling,
    emit: &mut dyn FnMut(SoloYield) -> SoloFlow,
) -> Result<(), SoloFailure> {
    let mut started = false;
    loop {
        let mut out: Vec<i64> = Vec::new();
        // Python: run one pass, collecting the tokens it emits and forwarding every yield to the
        // consumer; the first token notes the media as read.
        let result = {
            let handle = media.handle();
            let mut collect = |item: SoloYield| -> SoloFlow {
                if let SoloYield::Token(token) = &item {
                    out.push(token.id);
                    if !started {
                        started = true;
                        media.note_read();
                    }
                }
                emit(item)
            };
            inner.run_pass(&ids, max_new, sampling, Some(&handle), &mut collect)
        };
        match result {
            // The pass ran to its DONE (or the consumer left): the request is over.
            Ok(()) => return Ok(()),
            Err(failure) => {
                // Python: `except EngineError as e` — only the engine's own refusal is retried; the
                // request's faults (400s) and the engine's death propagate.
                let message = match &failure {
                    SoloFailure::Request(request) if request.is_engine() => {
                        request.message().to_string()
                    }
                    _ => return Err(failure),
                };
                if !message.starts_with(MEDIA_NEEDED) {
                    return Err(failure);
                }
                if cancel.is_set() {
                    return Ok(());
                }
                if !media.supply(&message) {
                    return Err(failure);
                }
            }
        }
        // Python: `if out:` — the reply lost its slot after some tokens. Carry on after them: the
        // prompt grows to the tokens already generated, the cap shrinks by their count, and a grammar
        // in force learns where the prompt ends and the reply starts.
        if !out.is_empty() {
            if sampling.grammar.is_some() && sampling.gprompt.is_none() {
                sampling.gprompt = Some(ids.len() as i64);
            }
            ids.extend_from_slice(&out);
            max_new -= out.len() as i64;
            if max_new < 1 {
                return Ok(());
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The request's embeddings: the `process_solo.py::generate` dispatcher
// ---------------------------------------------------------------------------

/// The engine's "media cache miss" refusal: the handle names a cached media the engine no longer has,
/// sent before the first token. Python's `str(e) != "media cache miss"`.
const MEDIA_CACHE_MISS: &str = "media cache miss";

/// What a request's `embeddings` is — Python's polymorphic `embeddings` of `process_solo.py::generate`,
/// which decides how the request is sent and whether a media re-read or a cache miss is retried:
/// `None` (a plain GEN line), an engine handle (a GENI line), a request's media file (the re-read
/// retry), or a cached handle with a verified-byte fallback (the "media cache miss" retry).
pub enum RequestEmbeddings<'a> {
    /// No embeddings: a plain GEN line (Python's `None`).
    None,
    /// An engine handle: a GENI line carrying it (Python's str handle).
    Handle(&'a str),
    /// A request's media file: the media re-read retry of [`generate_media`] (Python's `MediaFile`).
    Media(&'a mut dyn MediaSupply),
    /// A cached handle with a verified-byte fallback (Python's `MediaManifest`): try the handle, and on
    /// a [`MEDIA_CACHE_MISS`] before the first token, rewrite the bytes and retry. `legacy` is the
    /// manifest's `legacy_path`, which writes the verified bytes and hands back their path.
    Manifest {
        handle: &'a str,
        legacy: &'a mut dyn FnMut() -> Result<String, SoloFailure>,
    },
}

/// The request dispatcher of `process_solo.py::generate`: send the request once with its embeddings,
/// or run its media re-read retry ([`generate_media`]) or its "media cache miss" retry, as the
/// embeddings decide. Python's `self.net_read = None` — the engine's network-read figure — is engine
/// state the batch path owns; it is not reset here.
pub fn generate(
    inner: &mut dyn MediaInner,
    embeddings: RequestEmbeddings,
    cancel: &Arc<WakeEvent>,
    ids: Vec<i64>,
    max_new: i64,
    sampling: &mut Sampling,
    emit: &mut dyn FnMut(SoloYield) -> SoloFlow,
) -> Result<(), SoloFailure> {
    match embeddings {
        // Python: `fallback is None` — a plain request, sent once.
        RequestEmbeddings::None => inner.run_pass(&ids, max_new, sampling, None, emit),
        RequestEmbeddings::Handle(handle) => {
            inner.run_pass(&ids, max_new, sampling, Some(handle), emit)
        }
        // Python: `isinstance(embeddings, MediaFile)`.
        RequestEmbeddings::Media(media) => {
            generate_media(inner, media, cancel, ids, max_new, sampling, emit)
        }
        // Python: `embeddings` carries a `legacy_path`.
        RequestEmbeddings::Manifest { handle, legacy } => {
            generate_manifest(inner, handle, legacy, cancel, ids, max_new, sampling, emit)
        }
    }
}

/// The "media cache miss" retry of `process_solo.py::generate`: the request names a cached media the
/// engine no longer has, and — when it says so before its first token — the verified bytes are written
/// to a plain file and the request sent again carrying that path. A token already emitted, any other
/// refusal, or a set cancel ends it; the retry itself is not caught, so its failure propagates.
fn generate_manifest(
    inner: &mut dyn MediaInner,
    handle: &str,
    legacy: &mut dyn FnMut() -> Result<String, SoloFailure>,
    cancel: &Arc<WakeEvent>,
    ids: Vec<i64>,
    max_new: i64,
    sampling: &mut Sampling,
    emit: &mut dyn FnMut(SoloYield) -> SoloFlow,
) -> Result<(), SoloFailure> {
    // Python: run the first pass, noting whether any token was emitted.
    let mut emitted = false;
    let result = {
        let mut collect = |item: SoloYield| -> SoloFlow {
            if let SoloYield::Token(_) = &item {
                emitted = true;
            }
            emit(item)
        };
        inner.run_pass(&ids, max_new, sampling, Some(handle), &mut collect)
    };
    match result {
        Ok(()) => Ok(()),
        Err(failure) => {
            // Python: `except EngineError as e: if emitted or str(e) != "media cache miss": raise`.
            let message = match &failure {
                SoloFailure::Request(request) if request.is_engine() => {
                    request.message().to_string()
                }
                _ => return Err(failure),
            };
            if emitted || message != MEDIA_CACHE_MISS {
                return Err(failure);
            }
            if cancel.is_set() {
                return Ok(());
            }
            // Python: `yield from self._generate_once(ids, ..., fallback(), ...)` — the retry is not
            // caught, so its own failure propagates; rewriting the bytes can fail too.
            let legacy_handle = legacy()?;
            inner.run_pass(&ids, max_new, sampling, Some(&legacy_handle), emit)
        }
    }
}

#[cfg(test)]
mod tests {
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
}