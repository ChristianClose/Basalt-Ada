//! `EngineRun`'s reader: where each engine stdout line goes.
//!
//! Port of the routing half of `EngineRun.read_output` (`serve/engine/process_run.py`). One engine
//! process writes every line to one stdout; the reader must split that stream between the state the
//! engine refreshes as it runs (`INFO`/`CONV`/console figures), the flight recorder's and the cache
//! clearer's answers, the answers to held prompts, each batch slot's own lines (`BT`/`BP`/`BDONE`),
//! and the control lines of whichever request holds them. [`route`] makes exactly those decisions and
//! nothing else — it is pure, so the routing (its branch order, the slot-line fall-through, the fatal
//! verifier lines) is testable without the queues, the reader thread or a live engine. The reader
//! applies each [`Route`] to its destination (queues and state) and, on [`Route::Fatal`], ends the run.
//!
//! The queues ([`Queues`]), the run state ([`EngineRunState`]) and the reader loop ([`run_reader`])
//! are ported, and [`EngineRun`] is the umbrella that owns them with the child's stdin writer, write
//! lock and liveness control. TODO(p4-engine-run): the reader-thread spawn and the shutdown lifecycle
//! (`start_reader`/`release`/`_close_outputs`) land with the engine manager (`process.py`);
//! `#![allow(dead_code)]` until then.

#![allow(dead_code)] // TODO(p4-engine-run): the reader-thread spawn + shutdown lifecycle land with process.py

use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::engine_control::{monotonic_secs, QueueEmpty, slot_progress};
use crate::engine_lines::{
    conversation_facts, engine_line, info_facts, log_unparsed, AUTO_FLAGS, InfoFact, PreemptClock,
};

/// Engine lines for an unrecoverable verifier: the process may stay alive and print DONE, but must
/// take no more requests (Python `process_run.FATAL_PREFIXES`).
pub const FATAL_PREFIXES: [&str; 4] = [
    "ERR verify: timed out at layer ",
    "ERR verify batch: timed out at layer ",
    "ERR verify: an earlier window never finished",
    "ERR verify batch: an earlier window never finished",
];

/// The console's figures (`console.py`'s `LINES`): never a reply line.
pub const CONSOLE_LINES: [&str; 3] = ["XSLOT ", "XMAP ", "XGAP "];

/// Where one engine stdout line goes — the routing decisions of `EngineRun.read_output`. The reader
/// applies each to its destination; [`Route`] itself carries only what a destination needs beyond the
/// line (a fatal verifier's note, a batch slot's number).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Route {
    /// `AUTO_FLAGS` — printed once before READY, never a reply line. Drop it.
    Auto,
    /// `INFO <facts>` — a fact the engine updates as it runs. Merge the facts into the engine's info;
    /// a `preempted` fact notes the batch scheduler's preempts. Never a reply line.
    Info,
    /// A console figure (`XSLOT`/`XMAP`/`XGAP`). Feed the console. Never a reply line.
    Console,
    /// `CONV <facts>` — the conversation cache's figures. Merge them; a `restored` fact updates the
    /// conversation totals. Never a reply line.
    Conversation,
    /// `TRACE ...` — the flight recorder's answer, never a reply line. To the trace queue.
    Trace,
    /// `CACHE ...` — the answer to CACHE CLEAR, never a reply line. To the cache queue.
    Cache,
    /// A [`FATAL_PREFIXES`] line: an unrecoverable verification failure. The engine may stay alive and
    /// print DONE, but takes no more requests — end the run and terminate it. The note is what the
    /// engine logs in its absence: `unrecoverable verification failure: <message>`.
    Fatal(String),
    /// `PROMPT ...` — the answer to a held prompt, for whoever sent it. To the prompt queue.
    Prompt,
    /// `WAIT ` — a bounded heartbeat: the scheduler waits for room, not hung. Refreshes the shared
    /// batch progress so a waiting request is not kept alive by silence.
    Wait,
    /// A batch slot's own line (`BT`/`BP`/`BDONE`), for the request running in that slot. `done` marks
    /// a `BDONE`, which also releases a request that got BWAIT (the slot ended). To that slot's queue.
    Slot { slot: usize, done: bool },
    /// Anything else — a control line for the request holding the control lines.
    Control,
}

/// Decide where one engine stdout line goes (Python `EngineRun.read_output`'s routing). The line is
/// normalised (`engine_line`) first, as the reader does. `batch` is the engine's slot count: with no
/// slots there is no per-slot routing, and a slot line naming an unknown slot falls through to the
/// control lines rather than raising, exactly as Python's `slot_q[int(...)]` `IndexError` does.
///
/// The batch-progress refresh Python does for a token-bearing `BT`/`BDONE` is the reader's (it owns
/// `batch_progress` and calls `engine_control::slot_progress`); a [`Route::Slot`] or the line itself
/// tells the reader whether to refresh.
pub fn route(line: &str, batch: usize) -> Route {
    let normalized = engine_line(line);
    let line = normalized.as_str();

    if line.starts_with(AUTO_FLAGS) {
        return Route::Auto;
    }
    if line.starts_with("INFO ") {
        return Route::Info;
    }
    if CONSOLE_LINES.iter().any(|prefix| line.starts_with(prefix)) {
        return Route::Console;
    }
    if line.starts_with("CONV ") {
        return Route::Conversation;
    }
    if line.starts_with("TRACE ") {
        return Route::Trace;
    }
    if line.starts_with("CACHE ") {
        return Route::Cache;
    }
    for prefix in FATAL_PREFIXES {
        if line.starts_with(prefix) {
            // Python: `"unrecoverable verification failure: " + line[4:].strip()` — the message is the
            // line past its `ERR ` prefix, trimmed.
            let message = line.get(4..).map(str::trim).unwrap_or("");
            return Route::Fatal(format!("unrecoverable verification failure: {message}"));
        }
    }
    if line.starts_with("PROMPT ") {
        return Route::Prompt;
    }
    if line.starts_with("WAIT ") {
        return Route::Wait;
    }
    if batch > 0
        && (line.starts_with("BT ") || line.starts_with("BP ") || line.starts_with("BDONE "))
    {
        // A slot line names its slot in field 1. A missing, non-numeric or out-of-range slot falls
        // through to the control lines (Python's IndexError/ValueError). (Python's negative indexing
        // is not reproduced: the engine never names a slot below zero.)
        if let Some(slot) = line
            .split_whitespace()
            .nth(1)
            .and_then(|word| word.parse::<usize>().ok())
            .filter(|&slot| slot < batch)
        {
            return Route::Slot {
                slot,
                done: line.starts_with("BDONE "),
            };
        }
    }
    Route::Control
}

// ---------------------------------------------------------------------------
// The run's bookkeeping state (the state half of `EngineRun`)
// ---------------------------------------------------------------------------

/// The conversation cache's cumulative restore figures (Python's `EngineRun.conversation_totals`:
/// `{"restores": N, "restored_tokens": N, "restored_ms": X}`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ConversationTotals {
    pub restores: i64,
    pub restored_tokens: i64,
    pub restored_ms: f64,
}

/// The bookkeeping half of one engine launch's run: the state the reader keeps while it routes the
/// engine's stdout (Python's `EngineRun.__init__` fields and `read_output`'s state updates).
///
/// The queues (`lines`/`prompt_q`/`trace_q`/`cache_q`/`slot_q`) and the reader thread that drives
/// them are the IO half and land with the engine's line loop; this is the state a [`Route`] updates:
/// the engine's live [`INFO`](Route::Info) facts and the conversation cache's figures (plus the
/// cumulative restore totals), the preempt clock, the shared batch progress, the count of slot
/// completions, and the fatal/last-error/ended flags that end the run. [`EngineRunState::apply`] is
/// the state half of `read_output`'s body; [`EngineRunState::finish`] is its `finally` block.
pub struct EngineRunState {
    /// The engine's live facts, integers as integers (Python's `self.info`).
    pub info: HashMap<String, InfoFact>,
    /// The load status as the page reads it (Python's `self.load_status`, replaced by `note_load`).
    pub load_status: Value,
    /// The conversation cache's figures (Python's `self.conversation`).
    pub conversation: HashMap<String, Value>,
    /// The cumulative restore figures; `None` until the first `restored` (Python's
    /// `self.conversation_totals`).
    pub conversation_totals: Option<ConversationTotals>,
    /// The slot-seconds spent preempted (Python's `self.preempts`).
    pub preempts: PreemptClock,
    /// `BDONE` lines so far: a request that got BWAIT waits for the next (Python's `self.slot_ends`).
    pub slot_ends: usize,
    /// The moment a batch reply advanced while a slot or admission waited (Python's
    /// `self.batch_progress`).
    pub batch_progress: f64,
    /// The unrecoverable-verifier note (Python's `self.silent_note`).
    pub silent_note: Option<String>,
    /// Why the engine exited, when no request read it (Python's `self.last_err`).
    pub last_err: Option<String>,
    /// The output closed or a fatal line was seen: the engine is gone (Python's `self.ended`).
    pub ended: bool,
}

impl Default for EngineRunState {
    fn default() -> Self {
        Self::new(false)
    }
}

impl EngineRunState {
    /// A fresh run's state. `ended` is Python's `EngineRun(ended=...)`: whether this launch already
    /// knows the engine is gone.
    pub fn new(ended: bool) -> Self {
        Self {
            info: HashMap::new(),
            load_status: Value::Object(Default::default()),
            conversation: HashMap::new(),
            conversation_totals: None,
            preempts: PreemptClock::new(),
            slot_ends: 0,
            batch_progress: 0.0,
            silent_note: None,
            last_err: None,
            ended,
        }
    }

    /// The load status as the page reads it (Python's `EngineRun.note_load`).
    pub fn note_load(&mut self, status: Value) {
        self.load_status = status;
    }

    /// Apply one routed line's bookkeeping — the state half of `EngineRun.read_output`'s body. The
    /// queues are the reader's; this updates the state a [`Route`] implies. `batch` is the engine's
    /// slot count (with none, a slot line is not shared progress); `now` is the monotonic reading the
    /// reader stamps progress with, so tests drive a fake clock.
    ///
    /// Python's `self.console.feed(line)` for a [`Route::Console`] line is deferred: the console
    /// (`console.py`) lands with p6-util.
    pub fn apply(&mut self, route: &Route, line: &str, batch: usize, now: f64) {
        // A real slot window (a BT with tokens) or a completion (a BDONE) is shared progress; a BP
        // logprob line or an empty BT is not, so a waiting request cannot be kept alive by them.
        if batch > 0 && slot_progress(line) {
            self.batch_progress = now;
        }
        match route {
            Route::Info => {
                let facts = info_facts(line);
                for (key, fact) in &facts {
                    self.info.insert(key.clone(), fact.clone());
                }
                // Python: `preempts.note(facts["preempted"])`, and note does `max(0, int(...))`.
                // info_facts already typed the fact, so the engine's integer is an `Int`; a `Text`
                // fact would raise in Python's `int()` and end the run there — it is skipped here.
                if let Some(InfoFact::Int(preempted)) =
                    facts.iter().find(|(key, _)| key == "preempted").map(|(_, fact)| fact)
                {
                    self.preempts.note_at(*preempted, now);
                }
            }
            Route::Conversation => {
                let facts = conversation_facts(line);
                for (key, value) in &facts {
                    self.conversation.insert(key.clone(), value.clone());
                }
                if let Some((_, restored)) = facts.iter().find(|(key, _)| key == "restored") {
                    let mut totals = self.conversation_totals.take().unwrap_or_default();
                    totals.restores += 1;
                    totals.restored_tokens += restored.as_i64().unwrap_or(0);
                    let restored_ms = facts
                        .iter()
                        .find(|(key, _)| key == "restored_ms")
                        .and_then(|(_, value)| value.as_f64())
                        .unwrap_or(0.0);
                    totals.restored_ms += restored_ms;
                    self.conversation_totals = Some(totals);
                }
            }
            Route::Fatal(note) => {
                self.silent_note = Some(note.clone());
                self.ended = true;
            }
            Route::Wait => {
                self.batch_progress = now;
            }
            Route::Slot { done: true, .. } => {
                // A request that waits for KV room asks again (the reader notifies the slot cv).
                self.slot_ends += 1;
            }
            Route::Console => {}
            _ => {}
        }
    }

    /// The engine's output closed (Python's `read_output` `finally` block): the run has ended.
    /// `last_line` is the last line read, if any — an `ERR` line is the reason no request read it.
    pub fn finish(&mut self, last_line: Option<&str>) {
        self.ended = true;
        if let Some(line) = last_line {
            if line.starts_with("ERR") {
                // Python: `line[4:].strip()` — the text past the `ERR ` prefix.
                self.last_err = Some(line.get(4..).map(str::trim).unwrap_or("").to_string());
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The line queues and the reader loop (the IO half of `EngineRun`)
// ---------------------------------------------------------------------------

/// One item a [`Queue`] carries — the three states Python's `lines` queue holds. A reply line (a
/// `str`) and the end-of-output sentinel (`None`) are answers; the wake sentinel (`_WAKE`, Python's
/// `process_control._WAKE`) is not — it carries no line, it only wakes a blocked [`Queue::get`] so
/// its consumer re-checks its cancel/stop flag. All three are items in FIFO order, and all are
/// distinct from an empty queue, which blocks (or yields [`QueueEmpty`]) instead.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QueueItem {
    /// A reply line (Python's `str` item).
    Line(String),
    /// The wake sentinel (Python's `_WAKE`): a consumer's cancel/stop was set, so a blocked
    /// [`Queue::get`] returns this and the consumer re-checks. Carries no line.
    Wake,
    /// The end-of-output sentinel (Python's `None` item): the engine's output closed.
    Eof,
}

/// A thread-safe line queue mirroring Python's `queue.Queue`: [`Queue::put`] pushes a [`QueueItem`] —
/// a line, the [`Wake`](QueueItem::Wake) sentinel or the [`Eof`](QueueItem::Eof) sentinel — and
/// [`Queue::get`] blocks for the next item. The reader thread produces; the requests consume. The
/// [`Eof`](QueueItem::Eof) sentinel is the engine's EOF, distinct from an empty queue.
#[derive(Default)]
pub struct Queue {
    items: Mutex<VecDeque<QueueItem>>,
    available: Condvar,
}

impl Queue {
    pub fn new() -> Self {
        Self::default()
    }

    /// Push an item (Python's `q.put(item)`).
    pub fn put(&self, item: QueueItem) {
        self.items.lock().unwrap().push_back(item);
        self.available.notify_one();
    }

    /// Push a reply line (Python's `q.put(line)`).
    pub fn put_line(&self, line: impl Into<String>) {
        self.put(QueueItem::Line(line.into()));
    }

    /// Push the end-of-output sentinel (Python's `q.put(None)`).
    pub fn put_eof(&self) {
        self.put(QueueItem::Eof);
    }

    /// Push the wake sentinel (Python's `q.put(_WAKE)`): wakes a blocked [`Queue::get`] so its
    /// consumer re-checks its cancel/stop flag. Carries no line.
    pub fn wake(&self) {
        self.put(QueueItem::Wake);
    }

    /// Block for the next item (Python's `q.get()`).
    pub fn get(&self) -> QueueItem {
        let mut items = self.items.lock().unwrap();
        loop {
            if let Some(item) = items.pop_front() {
                return item;
            }
            items = self.available.wait(items).unwrap();
        }
    }

    /// The next item without blocking (Python's `q.get_nowait()`); [`QueueEmpty`] when there is none.
    pub fn get_nowait(&self) -> Result<QueueItem, QueueEmpty> {
        self.items.lock().unwrap().pop_front().ok_or(QueueEmpty)
    }

    /// Block up to `timeout` for the next item (Python's `q.get(timeout=...)`); [`QueueEmpty`] when
    /// the wait runs out with the queue still empty.
    pub fn get_timeout(&self, timeout: Duration) -> Result<QueueItem, QueueEmpty> {
        let mut items = self.items.lock().unwrap();
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(item) = items.pop_front() {
                return Ok(item);
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(QueueEmpty);
            }
            let (guard, _) = self.available.wait_timeout(items, deadline - now).unwrap();
            items = guard;
        }
    }
}

/// The five line queues of one engine launch (Python's `EngineRun` queues): the control lines of
/// whichever request holds them, the engine's answers to held prompts, the flight recorder's and the
/// cache clearer's answers, and each batch slot's own lines.
pub struct Queues {
    pub lines: Arc<Queue>,
    pub prompt_q: Arc<Queue>,
    pub trace_q: Arc<Queue>,
    pub cache_q: Arc<Queue>,
    /// One queue per batch slot (Python's `slot_q = [queue.Queue() for _ in range(batch)]`).
    pub slot_q: Vec<Arc<Queue>>,
}

impl Queues {
    /// The queues of an engine launch with `slots` batch slots.
    pub fn new(slots: usize) -> Self {
        Self {
            lines: Arc::new(Queue::new()),
            prompt_q: Arc::new(Queue::new()),
            trace_q: Arc::new(Queue::new()),
            cache_q: Arc::new(Queue::new()),
            slot_q: (0..slots).map(|_| Arc::new(Queue::new())).collect(),
        }
    }
}

/// What reading the engine's output produced (Python's `read_output`): the last line it read and
/// whether a fatal verifier line ended the run.
pub struct ReaderOutcome {
    pub last_line: Option<String>,
    pub fatal: bool,
}

/// The reader loop (Python's `EngineRun.read_output`): route each line of the engine's output, apply
/// its state to `state`, and push it to its queue. A fatal verifier line calls `terminate` (the
/// engine may stay alive but takes no more requests) and stops before publishing the trailing DONE.
/// When the output closes — or the line iterator ends on a broken pipe, Python's `OSError`/`ValueError`
/// — the state is finished and the [`Eof`](QueueItem::Eof) sentinel is published to every queue, so
/// a waiting request wakes.
///
/// The real reader feeds this the child's stdout (`lines().map_while(Result::ok)`); tests feed a fixed
/// list. `log` receives the lines the server does not parse, as it came (Python's `log_unparsed`).
pub fn run_reader<I: Iterator<Item = String>>(
    lines: I,
    queues: &Queues,
    state: &Mutex<EngineRunState>,
    log: &mut Option<Box<dyn Write>>,
    terminate: &mut impl FnMut(),
) -> ReaderOutcome {
    let batch = queues.slot_q.len();
    let mut last_line: Option<String> = None;
    let mut fatal = false;
    for raw in lines {
        let line = engine_line(&raw);
        log_unparsed(&line, log.as_deref_mut());
        last_line = Some(line.clone());
        let routed = route(&line, batch);
        state.lock().unwrap().apply(&routed, &line, batch, monotonic_secs());
        match &routed {
            Route::Trace => queues.trace_q.put_line(line.clone()),
            Route::Cache => queues.cache_q.put_line(line.clone()),
            Route::Prompt => queues.prompt_q.put_line(line.clone()),
            Route::Slot { slot, .. } => queues.slot_q[*slot].put_line(line.clone()),
            Route::Control => queues.lines.put_line(line.clone()),
            // Auto/Info/Console/Conversation/Wait/Fatal update state only; they are not replies.
            _ => {}
        }
        if let Route::Fatal(_) = &routed {
            terminate();
            fatal = true;
            break; // publish EOF, never the trailing DONE
        }
    }
    // Python's `finally`: the run has ended; publish EOF to every queue.
    state.lock().unwrap().finish(last_line.as_deref());
    queues.lines.put_eof();
    queues.prompt_q.put_eof();
    queues.trace_q.put_eof();
    queues.cache_q.put_eof();
    for q in &queues.slot_q {
        q.put_eof();
    }
    ReaderOutcome { last_line, fatal }
}

// ---------------------------------------------------------------------------
// The run itself: one engine launch's child state (the `EngineRun` umbrella)
// ---------------------------------------------------------------------------

/// The engine child's liveness and shutdown — the part of Python's `proc` the run queries while it
/// serves requests. The child's stdin is carried by the [`EngineRun`] (under its write lock); this is
/// "is it still up" (Python's `proc.poll() is None`) and "end it" (Python's `proc.terminate()`). The
/// real child is a `std::process::Child` the engine manager (`process.py`) wires at launch; tests use
/// a fake.
pub trait EngineProc {
    /// The child has not exited (Python's `proc.poll() is None`).
    fn alive(&self) -> bool;
    /// Ask the child to end (Python's `proc.terminate()`); a second call changes nothing.
    fn terminate(&self);
    /// End the child immediately (Python's `proc.kill()`, a SIGKILL); a second call changes nothing.
    fn kill(&self);
    /// Wait for the child to exit, at most `timeout` (Python's `proc.wait(timeout=...)`); `true`
    /// when it exited in time.
    fn wait(&self, timeout: Duration) -> bool;
}

/// One engine launch's child state — the single source of truth `ProcessEngine` delegates to through
/// its `_run` fields. `serve/engine/process.py`'s `_run_field` turns `engine.proc`/`.wlock`/`.lines`/
/// the queues/`.ended` into reads of `engine._run`, so every request and the reader touch the run,
/// never the process directly. The run owns the bookkeeping state ([`EngineRunState`]), the five line
/// queues ([`Queues`]), the write lock that serialises the engine's stdin (Python's `run.wlock`), the
/// child's stdin writer and its liveness control ([`EngineProc`]).
///
/// A request's line loop ([`crate::engine_solo`]) consumes [`EngineRun::lines`],
/// [`EngineRun::write_stdin`] and [`EngineRun::alive`]; the reader fills the queues. The
/// reader-thread spawn and the shutdown lifecycle (`start_reader`/`release`/`_close_outputs`) land
/// with the engine manager (`process.py`).
pub struct EngineRun {
    /// The bookkeeping state the reader updates (Python's `EngineRun` `info`/`conversation`/...).
    state: Mutex<EngineRunState>,
    /// The five line queues (Python's `EngineRun` `lines`/`prompt_q`/`trace_q`/`cache_q`/`slot_q`).
    queues: Queues,
    /// Serialises the engine's stdin (Python's `run.wlock`).
    wlock: Mutex<()>,
    /// The child's stdin, attached at launch; `None` between a restart's close and the next start.
    stdin: Option<Mutex<Box<dyn Write + Send>>>,
    /// The child's liveness control, attached at launch (Python's `run.proc`). The `Send + Sync`
    /// bounds let a run be shared with the reader task that fills its queues: an `Arc<EngineRun>`
    /// held across an `await` needs `EngineRun: Send + Sync`, and every `EngineProc` is one.
    proc: Option<Box<dyn EngineProc + Send + Sync>>,
}

impl EngineRun {
    /// A fresh run for a launch with `slots` batch slots (Python's `EngineRun(ended=...)`). The child
    /// is attached at launch with [`EngineRun::attach`].
    pub fn new(ended: bool, slots: usize) -> Self {
        Self {
            state: Mutex::new(EngineRunState::new(ended)),
            queues: Queues::new(slots),
            wlock: Mutex::new(()),
            stdin: None,
            proc: None,
        }
    }

    /// Attach the child's stdin writer and liveness control (Python sets `run.proc` at launch; an
    /// adapter that supplies a running process directly does the same).
    pub fn attach(&mut self, stdin: Box<dyn Write + Send>, proc: Box<dyn EngineProc + Send + Sync>) {
        self.stdin = Some(Mutex::new(stdin));
        self.proc = Some(proc);
    }

    /// The control-line queue the current request reads (Python's `run.lines`). The `Arc` lets the
    /// request's IO half (engine_solo.rs `generate_once`) share the queue with the wakes the
    /// cancel/stop events attach to it.
    pub fn lines(&self) -> &Arc<Queue> {
        &self.queues.lines
    }

    /// Every line queue of this launch (Python's `run.prompt_q`/`.trace_q`/`.cache_q`/`.slot_q`).
    pub fn queues(&self) -> &Queues {
        &self.queues
    }

    /// The bookkeeping state (Python's `EngineRun` `info`/`conversation`/`slot_ends`/... fields).
    pub fn state(&self) -> &Mutex<EngineRunState> {
        &self.state
    }

    /// The write lock (Python's `run.wlock`).
    pub fn wlock(&self) -> &Mutex<()> {
        &self.wlock
    }

    /// Write `payload` to the engine's stdin and flush it, holding the write lock (Python's
    /// `with wlock: proc.stdin.write(payload); proc.stdin.flush()`). An `Err` — a gone pipe or a child
    /// that was never attached — is the engine's death: the caller raises `EngineDied` (Python's
    /// `except (OSError, ValueError, AttributeError): raise self._died()`).
    pub fn write_stdin(&self, payload: &str) -> std::io::Result<()> {
        let _wlock = self.wlock.lock().unwrap();
        let stdin = self.stdin.as_ref().ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::BrokenPipe, "the engine's stdin is gone")
        })?;
        let mut stdin = stdin.lock().unwrap();
        stdin.write_all(payload.as_bytes())?;
        stdin.flush()
    }

    /// The child's liveness control, attached at launch (Python's `run.proc`): whether it is up, and
    /// the [`EngineProc::kill`]/[`EngineProc::wait`] the silent-engine path ends it with.
    pub fn proc(&self) -> Option<&dyn EngineProc> {
        self.proc.as_deref().map(|proc| {
            let proc: &dyn EngineProc = proc;
            proc
        })
    }

    /// Whether the engine can take a request (Python's `ProcessEngine.alive`): a child is attached,
    /// this launch has not ended, and the child has not exited.
    pub fn alive(&self) -> bool {
        let child_up = self.proc.as_ref().map_or(false, |proc| proc.alive());
        child_up && !self.state.lock().unwrap().ended
    }
}

#[cfg(test)]
#[path = "../test/test_engine_run.rs"]
mod tests;
