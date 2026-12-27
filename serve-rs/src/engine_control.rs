//! The request watchdog: a silence allowance that only genuine progress moves.
//!
//! Port of the pure half of `serve/engine/process_control.py` — [`ProgressDeadline`],
//! [`slot_progress`] and the [`DeadlinePassed`] sentinel, plus the constants they share.
//!
//! The engine keeps writing transport and progress lines while a request is not moving: PP and PL
//! carry the prompt's absolute position (`generate/adapter.cpp`: `base + n`), PT is written once per
//! request, RESUME once with the reused prefix, and a BT window always carries its tokens. Only a
//! line that moves the request *forward* moves the deadline; a queue that stays populated must not
//! postpone the expiry. `batch_progress` — the moment another slot's window ended, or a prompt read
//! moved past its high-water position — remains progress while this request waits.
//!
//! The pump's IO seam — [`LineQueue`] — is a trait: the production implementation reads the engine's
//! line channel, the tests a fixed or endless fake backlog. [`WakeEvent`] and [`attach_wake`] — the
//! cancel/stop wake mechanism — are here; the rest of the module's IO half (`EngineControl`,
//! `encode_images`/`encode_video`) lands with the engine's line loop.
#![allow(dead_code)] // TODO(p4-engine-control)

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::engine_run::{Queue, QueueItem};

/// The largest prompt chunk that earns a progress allowance.
pub const PP_CHUNK_MAX: i64 = 32768;
/// The floor prompt rate: a full chunk earns `PP_CHUNK_MAX / PP_FLOOR_TOK_S` seconds of allowance.
pub const PP_FLOOR_TOK_S: f64 = 50.0;
/// After the first chunk, a chunk may take `PP_SLACK` times the previous one's time.
pub const PP_SLACK: f64 = 3.0;
/// The longest a single line wait blocks before re-checking the deadline.
pub const WAIT_CAP_S: f64 = 0.5;

/// A settable cancellation event that notifies registered callbacks when set, so a driver blocked on
/// a line queue wakes at once instead of waiting out its poll timeout. The counterpart of Python's
/// `WakeEvent` — a `threading.Event` subclass with a callback list.
///
/// The callback list is the mechanism [`attach_wake`] uses to push a wake sentinel onto a line queue
/// when the event is set. The semantics are preserved from Python exactly:
/// - [`WakeEvent::add_callback`] registers the callback, or runs it at once when the event is already
///   set; that immediate run is NOT error-swallowed (Python lets it propagate).
/// - [`WakeEvent::set`] flips the flag and snapshots + clears the list under the lock, then runs each
///   callback OUTSIDE the lock, swallowing any panic (Python's `except Exception: pass`).
/// - [`WakeEvent::remove_callback`] drops the callback an `add_callback` id refers to. Python removes
///   the closure by identity; an id is the Rust equivalent, since `dyn Fn` has no identity.
pub struct WakeEvent {
    inner: Mutex<WakeInner>,
}

struct WakeInner {
    /// Whether [`WakeEvent::set`] has run (Python's `threading.Event` flag).
    set: bool,
    /// The id the next [`WakeEvent::add_callback`] hands out.
    next_id: u64,
    /// The registered callbacks in registration order, each keyed by the id `add_callback` returned.
    callbacks: Vec<(u64, Box<dyn Fn() + Send>)>,
}

impl WakeEvent {
    /// A new, unset event with no callbacks.
    pub fn new() -> Self {
        WakeEvent {
            inner: Mutex::new(WakeInner {
                set: false,
                next_id: 0,
                callbacks: Vec::new(),
            }),
        }
    }

    /// Whether [`WakeEvent::set`] has run (Python's `is_set()`).
    pub fn is_set(&self) -> bool {
        self.inner.lock().unwrap().set
    }

    /// Set the event and run every registered callback once (Python's `set()`). The flag flip and the
    /// snapshot happen under the lock; the callbacks run after it is released, each one's panic
    /// swallowed so one bad callback cannot stop the rest (Python's `except Exception: pass`).
    pub fn set(&self) {
        let callbacks = {
            let mut inner = self.inner.lock().unwrap();
            inner.set = true;
            std::mem::take(&mut inner.callbacks)
        };
        for (_, callback) in callbacks {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| callback()));
        }
    }

    /// Register a callback to run when the event is set, returning its id for
    /// [`WakeEvent::remove_callback`]. When the event is already set, the callback runs at once and is
    /// not registered (Python's `add_callback`); that immediate run is not error-swallowed.
    pub fn add_callback(&self, callback: impl Fn() + Send + 'static) -> u64 {
        let mut inner = self.inner.lock().unwrap();
        let already = inner.set;
        let id = inner.next_id;
        inner.next_id += 1;
        if !already {
            inner.callbacks.push((id, Box::new(callback)));
            return id;
        }
        drop(inner);
        callback();
        id
    }

    /// Drop the callback the given id refers to; an unknown id is a no-op (Python's `remove_callback`
    /// tolerates `ValueError`).
    pub fn remove_callback(&self, id: u64) {
        let mut inner = self.inner.lock().unwrap();
        if let Some(position) = inner.callbacks.iter().position(|&(known, _)| known == id) {
            // The removed callback is intentionally dropped un-called (Python's list.remove just
            // unregisters); the explicit discard acknowledges the boxed Fn the lint sees dropped.
            let _ = inner.callbacks.remove(position);
        }
    }
}

/// Connect a cancellation event to a line queue: when `event` is set, push a [`QueueItem::Wake`] onto
/// `queue` so a driver blocked in [`Queue::get`] wakes at once instead of waiting out its poll
/// timeout. Returns the detach the caller runs when the request ends (Python's `_attach_wake`); a
/// `None` event gets a no-op detach, matching Python's `ev is None` guard.
pub fn attach_wake(event: Option<Arc<WakeEvent>>, queue: &Arc<Queue>) -> Box<dyn Fn() + Send> {
    let event = match event {
        Some(event) => event,
        None => return Box::new(|| {}),
    };
    let queue = Arc::clone(queue);
    let id = event.add_callback(move || queue.put(QueueItem::Wake));
    Box::new(move || event.remove_callback(id))
}

/// The request's progress deadline passed with no genuine progress among the lines already received.
///
/// The counterpart of Python's `DeadlinePassed`: the pump raises it once a bounded drain of the
/// already-received lines is exhausted without the deadline being renewed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeadlinePassed;

/// The silence allowance of one request: only genuine progress moves its deadline.
///
/// A line the engine repeats without advancing the request (the same PP position, a PL inside the
/// same chunk, a logprob ahead of the token it belongs to) proves the transport is alive, not that
/// the request is moving. PP and PL carry the prompt's absolute position, so neither can legitimately
/// move backwards within a request: a repeated, lower or alternating position is not progress. Only
/// progress moves the deadline; `batch_progress` remains progress while this request waits.
///
/// The clock is injectable (Python's `now=` keyword): production uses [`monotonic_secs`] via
/// [`ProgressDeadline::new`], tests drive a fake clock through [`ProgressDeadline::with_clock`].
pub struct ProgressDeadline {
    /// The silence allowance when nothing has moved: `0.0` disables the deadline entirely.
    pub silence: f64,
    /// The allowance the deadline currently runs on; `wait`/`expired` treat `0.0` as "never expires".
    pub allow: f64,
    /// The moment the deadline was last renewed (a genuine progress line, or construction).
    pub progress_at: f64,
    /// The high-water prompt position from PP/RESUME lines.
    pub read: i64,
    /// The high-water `(position, total)` from PL lines; `total` is `-1` when the line carried none.
    pub live: Option<(i64, i64)>,
    /// The high-water token count from PT lines.
    pub pt: Option<i64>,
    now_fn: Box<dyn Fn() -> f64>,
}

impl ProgressDeadline {
    /// A deadline on the monotonic clock, as production builds it.
    pub fn new(silence_s: f64, prompt_len: i64) -> Self {
        Self::with_clock(silence_s, prompt_len, monotonic_secs)
    }

    /// A deadline on an injected clock.
    ///
    /// `silence_s` of `0.0` (Python's `float(silence_s or 0.0)` with a falsy value) disables the
    /// deadline: `allow` stays `0.0`, so [`ProgressDeadline::expired`] is never true and
    /// [`ProgressDeadline::wait`] always returns the cap.
    pub fn with_clock(silence_s: f64, prompt_len: i64, now: impl Fn() -> f64 + 'static) -> Self {
        let silence = silence_s;
        let allow = if silence != 0.0 {
            silence + (prompt_len.min(PP_CHUNK_MAX) as f64) / PP_FLOOR_TOK_S
        } else {
            0.0
        };
        let progress_at = now();
        Self {
            silence,
            allow,
            progress_at,
            read: 0,
            live: None,
            pt: None,
            now_fn: Box::new(now),
        }
    }

    /// Genuine progress: move the deadline, optionally re-setting the allowance.
    pub fn advance(&mut self, allow: Option<f64>) {
        self.progress_at = (self.now_fn)();
        if let Some(allow) = allow {
            self.allow = allow;
        }
    }

    /// A PP line: true and move the deadline only when it read past the high-water position.
    pub fn pp(&mut self, read: i64, rate: f64) -> bool {
        if read <= self.read {
            // repeated or lower: transport output, not progress
            return false;
        }
        let chunk = read - self.read;
        self.read = read;
        if self.silence > 0.0 && rate > 0.0 {
            let allow = self.silence.max(PP_SLACK * chunk as f64 / rate);
            self.advance(Some(allow));
        } else {
            self.advance(None);
        }
        true
    }

    /// A PL line: true and move the deadline only when its position passed the high-water one.
    pub fn live(&mut self, position: i64, total: Option<i64>) -> bool {
        if let Some(high_water) = self.live {
            if position <= high_water.0 {
                return false;
            }
        }
        self.live = Some((position, total.unwrap_or(-1)));
        self.advance(None);
        true
    }

    /// A RESUME line: the reused prefix, so the first chunk starts after it. Only a larger prefix is new.
    pub fn resume(&mut self, read: i64) -> bool {
        if read <= self.read {
            return false;
        }
        self.read = read;
        self.advance(None);
        true
    }

    /// A PT line: the engine tokenized the text. Only a larger token count is new; the same count with
    /// another `max_new` is not prompt progress, and alternating values cannot keep the request alive.
    ///
    /// `max_new` is carried for the caller's line parsing; only the token count moves the deadline.
    pub fn pt(&mut self, tokens: i64, _max_new: i64) -> bool {
        if let Some(high_water) = self.pt {
            if tokens <= high_water {
                return false;
            }
        }
        self.pt = Some(tokens);
        if self.silence > 0.0 {
            let allow = self.silence + (tokens.min(PP_CHUNK_MAX) as f64) / PP_FLOOR_TOK_S;
            self.advance(Some(allow));
        } else {
            self.advance(None);
        }
        true
    }

    /// A T line: a generated token, which is progress by definition.
    pub fn token(&mut self) -> bool {
        self.advance(Some(self.silence));
        true
    }

    /// A BT line: true and move the deadline only when the window carried at least one token.
    pub fn window(&mut self, tokens: i64) -> bool {
        if tokens <= 0 {
            return false;
        }
        self.advance(None);
        true
    }

    /// The moment this request's deadline expires, given the shared batch progress.
    pub fn deadline(&self, batch_progress: f64) -> f64 {
        self.progress_at.max(batch_progress) + self.allow
    }

    /// The clock this deadline runs on (the fake clock in tests).
    pub fn now(&self) -> f64 {
        (self.now_fn)()
    }

    /// How long to wait for the next line before re-checking the deadline: never more than `cap`, and
    /// never past the deadline. A deadline with no allowance (`allow == 0.0`) waits the whole `cap`.
    pub fn wait(&self, now: f64, batch_progress: f64, cap: f64) -> f64 {
        if self.allow == 0.0 {
            cap
        } else {
            (self.deadline(batch_progress) - now).min(cap).max(0.0)
        }
    }

    /// Whether the deadline has passed. With no allowance (`allow == 0.0`) it never has.
    pub fn expired(&self, now: f64, batch_progress: f64) -> bool {
        self.allow != 0.0 && now >= self.deadline(batch_progress)
    }
}

/// Whether a batch slot line is genuine shared progress: a token-bearing BT window or a BDONE completion.
///
/// BP carries the logprobs for a BT that follows, and an empty BT carries no tokens: neither proves a
/// slot moved, so neither refreshes the shared `batch_progress` a waiting request uses as progress.
/// The prompt read's own PP and PL lines refresh it too, from the control reader, which knows their
/// high-water positions.
pub fn slot_progress(line: &str) -> bool {
    if line.starts_with("BT ") {
        return line.split_whitespace().count() >= 3;
    }
    line.starts_with("BDONE ")
}

/// A queue that came up empty — Python's `queue.Empty`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueueEmpty;

/// The line source a [`ProgressPump`] waits on: the engine's stdout queue.
///
/// The production implementation reads the engine's line channel; the tests feed a fixed backlog and
/// an endless one. `get` blocks up to `timeout` seconds; `Ok(None)` is the engine's EOF sentinel
/// (Python's `None` in the queue), distinct from [`QueueEmpty`], which means "no line yet".
pub trait LineQueue {
    /// Block up to `timeout` seconds for the next line.
    fn get(&mut self, timeout: f64) -> Result<Option<String>, QueueEmpty>;
    /// Return the next line without blocking.
    fn get_nowait(&mut self) -> Result<Option<String>, QueueEmpty>;
}

/// What a [`ProgressPump::next`] wait produced.
#[derive(Debug)]
pub enum PumpOutcome {
    /// A line the engine sent.
    Line(String),
    /// The engine's EOF sentinel: it closed the stream.
    Eof,
    /// `_NO_LINE`: no line came before the wait, and the deadline has not passed.
    NoLine,
}

/// The line wait of a request: the deadline is enforced independently of queue fullness.
///
/// Port of Python's `ProgressPump`. `next` returns the next line, or [`PumpOutcome::NoLine`] when no
/// line came before the wait. When the deadline has passed it keeps returning lines already in the
/// queue (up to [`ProgressPump::DRAIN_LIMIT`]) so a terminal message, or a genuine-progress line that
/// was already received, is still seen; a continuous backlog of non-progress lines cannot postpone
/// the [`DeadlinePassed`] beyond that bound.
///
/// The caller calls [`ProgressPump::note_line`] when it receives a line, before handling it; a line
/// that records genuine progress extends the deadline, and `next` revalidates the live deadline
/// (including shared batch progress) before acting on the latch, so that progress clears the latch.
///
/// The deadline is **not** stored: `next` and `note_line` borrow it, because the control loop that
/// owns it mutates it (`pp`/`window`/`token`) between waits while this pump is still alive — the same
/// sharing Python has (a stored reference), expressed as a per-call borrow. The pump only ever reads
/// the deadline (`now`/`expired`/`wait`), so a shared borrow is enough, and the deadline stays usable
/// on its own — the solo path runs one without a pump.
pub struct ProgressPump<Q: LineQueue> {
    lines: Q,
    batch_progress: Box<dyn Fn() -> f64>,
    expiring: bool,
    drained: i64,
}

impl<Q: LineQueue> ProgressPump<Q> {
    /// How many already-received lines a passed deadline may drain before it raises.
    pub const DRAIN_LIMIT: i64 = 256;

    pub fn new(lines: Q, batch_progress: impl Fn() -> f64 + 'static) -> Self {
        Self {
            lines,
            batch_progress: Box::new(batch_progress),
            expiring: false,
            drained: 0,
        }
    }

    fn batch(&self) -> f64 {
        (self.batch_progress)()
    }

    /// Wait for the next line, enforcing the deadline independently of the queue's fullness.
    pub fn next(&mut self, clock: &ProgressDeadline) -> Result<PumpOutcome, DeadlinePassed> {
        loop {
            let now = clock.now();
            if self.expiring && !clock.expired(now, self.batch()) {
                // the live allowance is valid again (progress renewed it): clear the latch
                self.expiring = false;
                self.drained = 0;
            }
            if self.expiring {
                self.drained += 1;
                if self.drained > Self::DRAIN_LIMIT {
                    return Err(DeadlinePassed);
                }
                match self.lines.get_nowait() {
                    Ok(Some(line)) => return Ok(PumpOutcome::Line(line)),
                    Ok(None) => return Ok(PumpOutcome::Eof),
                    Err(QueueEmpty) => return Err(DeadlinePassed),
                }
            }
            let timeout = clock.wait(now, self.batch(), WAIT_CAP_S);
            match self.lines.get(timeout) {
                Ok(Some(line)) => return Ok(PumpOutcome::Line(line)),
                Ok(None) => return Ok(PumpOutcome::Eof),
                Err(QueueEmpty) => {
                    if clock.expired(now, self.batch()) {
                        self.expiring = true;
                        self.drained = 0;
                        continue;
                    }
                    return Ok(PumpOutcome::NoLine);
                }
            }
        }
    }

    /// When a line is received, before handling it: begin the bounded drain if the deadline passed, or
    /// clear it if the live allowance is still valid.
    pub fn note_line(&mut self, clock: &ProgressDeadline) {
        let now = clock.now();
        if clock.expired(now, self.batch()) {
            if !self.expiring {
                self.expiring = true;
                self.drained = 0;
            }
        } else {
            self.expiring = false;
            self.drained = 0;
        }
    }

    /// Whether the bounded drain is active.
    pub fn is_expiring(&self) -> bool {
        self.expiring
    }

    /// How many already-received lines the bounded drain has returned.
    pub fn drained(&self) -> i64 {
        self.drained
    }

    /// The underlying line source (its backlog/drain counters in the tests).
    pub fn lines(&self) -> &Q {
        &self.lines
    }
}

/// The monotonic clock, seconds since this server's first reading — Python's `time.monotonic`.
pub(crate) fn monotonic_secs() -> f64 {
    use std::sync::OnceLock;
    use std::time::Instant;
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64()
}

// ---------------------------------------------------------------------------
// The image/video encoder commands and reply collection
// (`process_control.py`'s `_enc_path`, `encode_images`, `encode_video`, `_encode`)
// ---------------------------------------------------------------------------

/// The default encode timeout, seconds (Python's `EngineControl.ENC_TIMEOUT_S`).
pub const ENC_TIMEOUT_S: f64 = 300.0;
/// The floor on one line wait while collecting encode replies (Python's `max(0.1, ...)`).
pub(crate) const ENC_WAIT_FLOOR_S: f64 = 0.1;
/// The prefix the engine's encoder answers with on success (Python's `"ENC OK "`).
const ENC_OK_PREFIX: &str = "ENC OK ";
/// The prefix the engine's encoder answers with on refusal (Python's `"ENC ERR"`).
const ENC_ERR_PREFIX: &str = "ENC ERR";

/// Keep simple paths and quote path fields that the engine would split.
///
/// Python's `process_control._enc_path`: a path carrying whitespace or a double quote is wrapped in
/// quotes with its backslashes doubled and quotes backslash-escaped, so the engine's whitespace line
/// split keeps it one field; a path carrying CR, LF or NUL cannot ride a line and is refused. This is
/// the engine's in-process encoder, so the refusal names *image* encoder paths — deliberately not
/// `vision.rs`'s `enc_path` (the sidecar's, whose wording differs).
pub fn enc_path(path: &Path) -> Result<String, String> {
    let text = path.to_str().ok_or("image encoder paths must be text")?;
    if text.contains('\r') || text.contains('\n') || text.contains('\0') {
        return Err("image encoder paths cannot contain CR, LF or NUL".to_string());
    }
    if !text.chars().any(|ch| ch.is_whitespace() || ch == '"') {
        return Ok(text.to_string());
    }
    let mut quoted = String::with_capacity(text.len() + 2);
    quoted.push('"');
    for ch in text.chars() {
        match ch {
            '\\' => quoted.push_str("\\\\"),
            '"' => quoted.push_str("\\\""),
            other => quoted.push(other),
        }
    }
    quoted.push('"');
    Ok(quoted)
}

/// The batch image-encoder command (Python's `encode_images` command construction).
///
/// `register` selects `ENCM ` (the engine retains the images as media handles) over `ENC `. Each job
/// contributes a space-separated `<image> <output>` field pair; a path the engine would split carries
/// its [`enc_path`] form.
pub fn encode_images_command(jobs: &[(PathBuf, PathBuf)], register: bool) -> Result<String, String> {
    let prefix = if register { "ENCM " } else { "ENC " };
    let mut fields = Vec::with_capacity(jobs.len());
    for (image, out) in jobs {
        fields.push(format!("{} {}", enc_path(image)?, enc_path(out)?));
    }
    Ok(format!("{prefix}{}", fields.join(" ")))
}

/// The video-encoder command (Python's `encode_video`).
///
/// The trailing whitespace is stripped, so an empty `words` leaves no trailing space (Python's
/// `.rstrip()`).
pub fn encode_video_command(video: &Path, out: &Path, words: &str) -> Result<String, String> {
    Ok(format!("ENCV {} {} {}", enc_path(video)?, enc_path(out)?, words)
        .trim_end()
        .to_string())
}

/// What collecting the engine's encode replies produced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EncodeOutcome {
    /// The engine answered: the encoder's `OK ...` line per job, in order — the engine's `ENC OK ...`
    /// line minus its `ENC ` prefix, matching the sidecar's `OK ...` shape.
    Replied(Vec<String>),
    /// The engine refused the encode (its `ENC ERR ...` line); carries the message.
    Refused(String),
    /// The engine died: it was not running, ended, or did not answer the command in time.
    Died(String),
}

/// One line of the engine's encoder reply, classified against the `ENC OK `/`ENC ERR` wire format.
///
/// Shared by [`collect_encode_replies`] and the production engine bridge in `engine.rs`, so the wire
/// format lives in one place. [`EncodeLine::Answer`] carries the encoder's payload — the engine's
/// `ENC OK ...` line minus its `ENC ` prefix, so the caller rebuilds the encoder's own `OK ...` line;
/// [`EncodeLine::Refusal`] carries the reason after `ENC ERR`, the generic refusal when the line
/// carried none.
pub(crate) enum EncodeLine {
    Answer(String),
    Refusal(String),
    Noise,
}

/// Classify one engine reply line (the reply matching inside Python's `EngineControl._encode`).
pub(crate) fn classify_encode_line(line: &str) -> EncodeLine {
    let line = line.trim();
    if let Some(rest) = line.strip_prefix(ENC_ERR_PREFIX) {
        // Python: `line[8:].strip() or "the engine refused it"` — the reason after the "ENC ERR "
        // prefix, the generic refusal when the line carried none.
        let reason = rest.trim();
        let reason = if reason.is_empty() { "the engine refused it" } else { reason };
        return EncodeLine::Refusal(reason.to_string());
    }
    if let Some(payload) = line.strip_prefix(ENC_OK_PREFIX) {
        // Python collects `line[4:]`: the encoder's "OK ..." line, the engine's minus "ENC ".
        return EncodeLine::Answer(payload.to_string());
    }
    EncodeLine::Noise
}

/// The reply-collection loop of Python's `EngineControl._encode`: wait for `replies` `ENC OK ` lines.
///
/// The engine's refusal (`ENC ERR`) comes back as [`EncodeOutcome::Refused`]; the engine ending (its
/// EOF sentinel) or not answering within `timeout` comes back as [`EncodeOutcome::Died`], the latter
/// first calling `retire` with the timeout's reason (Python's `_retire`: a late reply leaves the
/// command stream unsafe to reuse, so the child is ended now). A line that is neither an answer nor a
/// refusal is transport noise: ignored, unless the deadline has passed by the time it arrives, then it
/// retires too.
///
/// The alive check, the stdin write and the batch-slot control turn are the caller's (the engine's IO
/// shell); this is the pure waiting half, over the same [`LineQueue`] seam the pump uses.
pub fn collect_encode_replies<Q: LineQueue, N: Fn() -> f64, R: FnMut(String)>(
    lines: &mut Q,
    replies: usize,
    what: &str,
    timeout: f64,
    now: &N,
    retire: &mut R,
) -> EncodeOutcome {
    let deadline = now() + timeout;
    let mut got = Vec::with_capacity(replies);
    while got.len() < replies {
        let wait = (deadline - now()).max(ENC_WAIT_FLOOR_S);
        let line = match lines.get(wait) {
            Ok(Some(line)) => line,
            Ok(None) => return EncodeOutcome::Died("the engine ended".to_string()),
            Err(QueueEmpty) => {
                retire(format!("the {what} command timed out"));
                return EncodeOutcome::Died(format!(
                    "the engine did not answer the {what} command"
                ));
            }
        };
        match classify_encode_line(&line) {
            EncodeLine::Refusal(reason) => {
                return EncodeOutcome::Refused(format!("the {what} could not be read: {reason}"));
            }
            EncodeLine::Answer(payload) => got.push(format!("OK {payload}")),
            EncodeLine::Noise => {
                if now() > deadline {
                    retire(format!("the {what} command timed out"));
                    return EncodeOutcome::Died(format!(
                        "the engine did not answer the {what} command"
                    ));
                }
            }
        }
    }
    EncodeOutcome::Replied(got)
}

#[cfg(test)]
mod tests {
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
}