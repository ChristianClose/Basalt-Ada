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
mod tests {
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
}