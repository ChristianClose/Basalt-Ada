#[allow(unused_imports)]
use super::*;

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
    pub(super) inner: Mutex<WakeInner>,
}

pub(super) struct WakeInner {
    /// Whether [`WakeEvent::set`] has run (Python's `threading.Event` flag).
    pub(super) set: bool,
    /// The id the next [`WakeEvent::add_callback`] hands out.
    pub(super) next_id: u64,
    /// The registered callbacks in registration order, each keyed by the id `add_callback` returned.
    pub(super) callbacks: Vec<(u64, Box<dyn Fn() + Send>)>,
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
    pub(super) now_fn: Box<dyn Fn() -> f64>,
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
    pub(super) lines: Q,
    pub(super) batch_progress: Box<dyn Fn() -> f64>,
    pub(super) expiring: bool,
    pub(super) drained: i64,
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

    pub(super) fn batch(&self) -> f64 {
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
    pub(super) static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64()
}
