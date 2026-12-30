#[allow(unused_imports)]
use super::*;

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
    pub(super) text: Option<&'a mut PromptText>,
    /// The run's progress deadline (the 10 s heartbeat / silence accounting).
    pub(super) clock: &'a mut ProgressDeadline,
    /// The engine-level prompt-read state (Python's `self.progress`/`prefill_tok_s_mean` and the
    /// thread-local `tl.state`).
    pub(super) progress: &'a mut PromptProgress,
    /// The per-request run stats; its `last` is what the handler reports after the run.
    pub(super) run: &'a mut RunState,
    /// The model's `--max-context`, passed to `set_counted` as the context a counted prompt must
    /// fit. Python's `self.max_context`.
    pub(super) max_context: i64,
    /// The P line of the next T line (logprobs), consumed by that T line. Python's `lp`.
    pub(super) lp: Option<(i64, f64, Vec<(i64, f64)>)>,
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
pub(super) const WAIT_BASE_S: f64 = 10.0;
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
pub(super) fn wall_clock_secs() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs_f64())
        .unwrap_or(0.0)
}

/// Python's `ProcessEngine._silent`: mark the run silent, end the child so the next request restarts
/// it, and word the [`SoloFailure::Silent`]. The child's `wait` is best-effort, as Python's
/// `except (OSError, AttributeError, subprocess.TimeoutExpired): pass` makes it.
pub(super) fn silent(run: &EngineRun, what: &str) -> SoloFailure {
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
