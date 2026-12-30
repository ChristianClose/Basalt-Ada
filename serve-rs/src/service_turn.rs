//! A request's wait for its turn: the VRAM resize queue and the single-stream FIFO, with
//! keep-alives — the faithful Rust port of `serve/service_turn.py` (`ServiceTurn`).
//!
//! Python's `ServiceTurn` methods are generators: `_vram_gate` and `_wait_turn` `yield ("ping",
//! None)` keep-alives while they wait, and `_wait_turn` yields from `_vram_gate`. The Rust ports take
//! the keep-alive as a callback — `keepalive` answers whether the consumer is still there, and
//! `false` stands in for Python's `GeneratorExit` out of the `yield` — and the wait ends in a
//! [`TurnWait`]:
//! * [`TurnWait::Acquired`] carries the FIFO hold the request registered (Python's
//!   `turn.callback(self.fifo.release)` on its `ExitStack`); dropping the guard gives the turn
//!   back, exactly as Python's `with turn:` closing the stack releases the FIFO. A batch engine has
//!   no FIFO, so its requests hold `None` (Python's `with turn:` closing an empty stack).
//! * [`TurnWait::Cancelled`] is Python's `return False` after the cancellation unqueued the request
//!   and closed the turn (releasing the FIFO when the cancellation won after the acquire).
//! * [`TurnWait::Closed`] is Python's `GeneratorExit` out of the ping: the consumer closed us while
//!   queued; the request is unqueued and the caller ends it.
//!
//! Python's tests drive these through the `Service.run` generator (`test_engine_restart.py`'s
//! `StatusHandover` swaps in a slow-releasing FIFO and aborts the first request); the mirrors here
//! pin the queue semantics the source specifies, with the keep-alive period shortened through the
//! `_beat` seams.
//!
//! Deviations from Python, all documented at the site:
//! * `cancel` is Python's `threading.Event`; the methods take its `is_set()` answer as a predicate
//!   (the established `service_finish` convention), read at the same moments Python reads it.
//! * Python's `threading.Lock` wakes its waiters in an unspecified order; the [`Fifo`] Condvar
//!   wakes them the same way (neither side promises fairness).
//! * `vram_queued` is Python's dict-or-None under the condition's lock; here the queued resize is
//!   an owned `Map` clone behind the mutex (the resize route sets it; the gate waits on it).
#![allow(dead_code)] // staged module: the Service.run generator that consumes these is not ported yet.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use serde_json::{Map, Value};

use crate::service_core::{CoreTokenizer, EngineFacts, ServiceCore, QUEUE_BEAT_S};
use crate::text::{ControlSource, DetokSource};

/// Python's `self.fifo = threading.Lock()`: the single turn of a single-stream engine. The
/// requests that share it wait for their turn in turn (Python's `_wait_turn`).
#[derive(Debug, Default)]
pub struct Fifo {
    held: Mutex<bool>,
    cv: Condvar,
}

impl Fifo {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Python's `fifo.acquire(timeout=...)`: take the turn, waiting up to `timeout` for it.
    pub fn acquire_timeout(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut guard = self.held.lock().unwrap();
        loop {
            if !*guard {
                *guard = true;
                return true;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            let (next, result) = self
                .cv
                .wait_timeout(guard, remaining)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard = next;
            if result.timed_out() && *guard {
                return false;
            }
        }
    }

    /// Python's `fifo.acquire(blocking=False)`: take the turn without waiting.
    pub fn try_acquire(&self) -> bool {
        let mut held = self.held.lock().unwrap();
        if *held {
            false
        } else {
            *held = true;
            true
        }
    }

    /// Python's `fifo.release()`: give the turn back and wake a waiter.
    pub fn release(&self) {
        let mut held = self.held.lock().unwrap();
        *held = false;
        drop(held);
        self.cv.notify_one();
    }
}

/// The FIFO hold a waiting request registers when it takes the turn (Python's
/// `turn.callback(self.fifo.release)` on the request's `ExitStack`): dropping the guard gives the
/// turn back, exactly as Python's `with turn:` closing the stack releases the FIFO. A batch engine
/// has no FIFO, so its requests hold `None`.
#[derive(Debug, Default)]
pub struct FifoGuard {
    fifo: Option<Arc<Fifo>>,
}

impl FifoGuard {
    fn new(fifo: Arc<Fifo>) -> Self {
        Self { fifo: Some(fifo) }
    }
}

impl Drop for FifoGuard {
    fn drop(&mut self) {
        if let Some(fifo) = &self.fifo {
            fifo.release();
        }
    }
}

/// Python's `self.vram_cv` (a `threading.Condition`) guarding `self.vram_queued`: a request waits
/// here while a VRAM resize is queued (Python's `_vram_gate`).
#[derive(Default)]
pub struct VramQueue {
    /// The queued resize, as a shared cell: Python's `vram_queued` is one dict object the resize
    /// route holds (`mine`) AND the queue holds, so the worker's `_apply_vram` writes its
    /// `error`/`result` into the very dict `vram()` reads back when it finds the queue empty. The
    /// `Arc<Mutex<..>>` is that identity; [`Self::clear_job`] clears the queue only while it still
    /// holds this exact cell (Python's `if self.vram_queued is job`).
    queued: Mutex<Option<Arc<Mutex<Map<String, Value>>>>>,
    /// Python's `self.vram_applied` (`service_core.py:333`): the last applied resize,
    /// `{"reserve_mib": N, "at": int(time.time())}`, and Python's `self.vram_error`
    /// (`service_core.py:335`): the last resize's error, `None` when it succeeded or none ran.
    /// Python guards all three figures under the one `vram_cv` Condition; here `queued`'s mutex is
    /// held across [`Self::wait`]'s Condvar waits, so the two records get their own mutexes — the
    /// worker's writes must not block a request waiting for its turn.
    applied: Mutex<Option<Map<String, Value>>>,
    error: Mutex<Option<String>>,
    /// Python's `self.vram_worker` (None when no worker runs): the `_vram_worker` slot, taken by
    /// [`Self::take_worker`] and released by [`Self::stop_worker`].
    worker: AtomicBool,
    cv: Condvar,
}

impl VramQueue {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// The queued resize, if one is waiting to be applied (Python's `vram_queued`).
    pub fn queued(&self) -> Option<Map<String, Value>> {
        self.queued
            .lock()
            .unwrap()
            .as_ref()
            .map(|job| job.lock().unwrap().clone())
    }

    /// The last applied resize (Python's `self.vram_applied`), `None` when none has been applied.
    pub fn applied(&self) -> Option<Map<String, Value>> {
        self.applied.lock().unwrap().clone()
    }

    /// Record the last applied resize (Python's `_vram_worker` writing `self.vram_applied`).
    pub fn set_applied(&self, value: Option<Map<String, Value>>) {
        *self.applied.lock().unwrap() = value;
    }

    /// The last resize's error (Python's `self.vram_error`), `None` when it succeeded or none ran.
    pub fn error(&self) -> Option<String> {
        self.error.lock().unwrap().clone()
    }

    /// Record the last resize's error (Python's `_vram_worker` writing `self.vram_error`).
    pub fn set_error(&self, value: Option<String>) {
        *self.error.lock().unwrap() = value;
    }

    /// Set or clear the queued resize and wake the waiting requests (Python's
    /// `self.vram_queued = ...` under `with self.vram_cv`, then `vram_cv.notify_all()`).
    pub fn set(&self, value: Option<Map<String, Value>>) {
        *self.queued.lock().unwrap() = value.map(|map| Arc::new(Mutex::new(map)));
        self.cv.notify_all();
    }

    /// Queue the shared job cell (Python's `self.vram_queued = mine` under `with self.vram_cv`,
    /// where `mine` is the dict the resize route keeps) and wake the waiting requests. Returns
    /// whether a job was already queued — Python's `replaced = self.vram_queued is not None`, read
    /// under the same hold of the queue's lock.
    pub fn set_job(&self, job: Arc<Mutex<Map<String, Value>>>) -> bool {
        let mut queued = self.queued.lock().unwrap();
        let replaced = queued.is_some();
        *queued = Some(job);
        drop(queued);
        self.cv.notify_all();
        replaced
    }

    /// The queued job cell, without taking it (Python's `job = self.vram_queued` under
    /// `with self.vram_cv`): the resize route's own cell once queued, so its `error`/`result`
    /// writes are the queue's.
    pub fn peek_job(&self) -> Option<Arc<Mutex<Map<String, Value>>>> {
        self.queued.lock().unwrap().clone()
    }

    /// Clear the queue when it still holds this exact cell (Python's
    /// `if self.vram_queued is job: self.vram_queued = None` + `notify_all`): a newer resize that
    /// replaced it stays queued. `true` when this cell was the queued one.
    pub fn clear_job(&self, job: &Arc<Mutex<Map<String, Value>>>) -> bool {
        let mut queued = self.queued.lock().unwrap();
        let held = queued
            .as_ref()
            .is_some_and(|held| Arc::ptr_eq(held, job));
        if held {
            *queued = None;
        }
        drop(queued);
        if held {
            self.cv.notify_all();
        }
        held
    }

    /// Python's `if self.vram_worker is None: self.vram_worker = Thread(...)`: take the worker
    /// slot. `true` when this caller must start the worker (none ran); `false` when one is alive.
    pub fn take_worker(&self) -> bool {
        !self.worker.swap(true, Ordering::SeqCst)
    }

    /// Python's `self.vram_worker = None` (the `_vram_worker`'s `finally`).
    pub fn stop_worker(&self) {
        self.worker.store(false, Ordering::SeqCst);
    }

    /// Python's `self.vram_cv.wait(timeout=...)`: wait up to `timeout` for the queue to empty, then
    /// answer with what it holds.
    fn wait(&self, timeout: Duration) -> Option<Map<String, Value>> {
        let deadline = Instant::now() + timeout;
        let mut guard = self.queued.lock().unwrap();
        loop {
            if guard.is_none() {
                return None;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            let (next, result) = self
                .cv
                .wait_timeout(guard, remaining)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard = next;
            if result.timed_out() && guard.is_some() {
                return guard.as_ref().map(|job| job.lock().unwrap().clone());
            }
        }
    }
}

/// How a request's wait for the VRAM gate ended.
#[derive(Debug)]
pub enum GateEnd {
    /// The queue emptied: the request may go on to the FIFO.
    Open,
    /// Cancelled while queued (Python's `_vram_gate` returning False).
    Cancelled,
    /// The consumer closed us at a ping (Python's `GeneratorExit`).
    Closed,
}

/// How a request's wait for its turn ended (Python's `_wait_turn` returning True/False, or raising
/// `GeneratorExit`).
#[derive(Debug)]
pub enum TurnWait {
    /// The request holds the engine's turn. The guard gives it back on drop (Python's
    /// `turn.callback(self.fifo.release)` + `with turn:`); `None` for a batch engine, whose slots
    /// run requests concurrently and have no FIFO.
    Acquired(Option<FifoGuard>),
    /// Cancelled while queued: already unqueued, the FIFO — when the cancellation won after the
    /// acquire — released (Python's `turn.close()` + `_unqueue` + `return False`).
    Cancelled,
    /// The consumer closed us at a ping: unqueued, the caller ends the request (Python's
    /// `GeneratorExit` out of the `yield`).
    Closed,
}

impl<T: CoreTokenizer + ControlSource + DetokSource> ServiceCore<T> {
    /// Python's `ServiceTurn._vram_gate`: a request waits here while a resize is queued, with
    /// keep-alives. `keepalive` answers whether the consumer is still there (Python's
    /// `yield "ping", None`: `false` is its `GeneratorExit`).
    pub fn vram_gate(&self, cancel: &dyn Fn() -> bool, keepalive: &mut dyn FnMut() -> bool) -> GateEnd {
        self.vram_gate_beat(cancel, keepalive, Duration::from_secs_f64(QUEUE_BEAT_S))
    }

    /// [`ServiceCore::vram_gate`] with the keep-alive period (Python's `QUEUE_BEAT_S`); the
    /// `_beat` seam shortens it for the tests.
    fn vram_gate_beat(
        &self,
        cancel: &dyn Fn() -> bool,
        keepalive: &mut dyn FnMut() -> bool,
        beat: Duration,
    ) -> GateEnd {
        vram_gate_on(&self.vram_cv, cancel, keepalive, beat)
    }

    /// Python's `ServiceTurn._unqueue`: the request is no longer waiting.
    pub fn unqueue(&mut self, wait_key: usize) {
        let lock = self.status_lock.clone();
        let _guard = lock.lock().unwrap();
        // The server's queue loses one (Python's `self.status["queued"] -= 1`, always the
        // service's; `waiting.pop(id(wait_key), None)` takes the request's own row).
        {
            let mut status = self.status.lock().unwrap();
            status.queued -= 1;
        }
        self.waiting.remove(&wait_key);
    }

    /// Python's `ServiceTurn._wait_turn`: wait for the request's turn, with keep-alives; the FIFO's
    /// release is registered on the returned guard. `false`/`GeneratorExit` map to
    /// [`TurnWait::Cancelled`]/[`TurnWait::Closed`], both already unqueued.
    pub fn wait_turn(
        &mut self,
        cancel: &dyn Fn() -> bool,
        wait_key: usize,
        keepalive: &mut dyn FnMut() -> bool,
    ) -> TurnWait {
        self.wait_turn_beat(cancel, wait_key, keepalive, Duration::from_secs_f64(QUEUE_BEAT_S))
    }

    /// [`ServiceCore::wait_turn`] with the keep-alive period (Python's `QUEUE_BEAT_S`); the
    /// `_beat` seam shortens it for the tests.
    fn wait_turn_beat(
        &mut self,
        cancel: &dyn Fn() -> bool,
        wait_key: usize,
        keepalive: &mut dyn FnMut() -> bool,
        beat: Duration,
    ) -> TurnWait {
        let vram_cv = Arc::clone(&self.vram_cv);
        let fifo = Arc::clone(&self.fifo);
        let engine = Arc::clone(&self.engine);
        wait_turn_on(
            &vram_cv,
            &fifo,
            &*engine,
            wait_key,
            cancel,
            keepalive,
            beat,
            &mut |key: usize| self.unqueue(key),
        )
    }
}

/// Python's `ServiceTurn._vram_gate` over an explicit [`VramQueue`]: the lock-free shape the raw
/// run's turn wait uses (hang suspect 2 — the turn wait must not hold the core's mutex, or a
/// running generation's settle could never re-take it to give the FIFO turn back). The method's
/// [`ServiceCore::vram_gate_beat`] delegates here.
fn vram_gate_on(
    vram_cv: &VramQueue,
    cancel: &dyn Fn() -> bool,
    keepalive: &mut dyn FnMut() -> bool,
    beat: Duration,
) -> GateEnd {
    loop {
        // Python checks the queue under the condition, waits, then checks again; only between
        // the checks does it read the cancel and send the keep-alive.
        if vram_cv.queued().is_none() {
            return GateEnd::Open;
        }
        let _ = vram_cv.wait(beat);
        if vram_cv.queued().is_none() {
            return GateEnd::Open;
        }
        if cancel() {
            return GateEnd::Cancelled;
        }
        if !keepalive() {
            return GateEnd::Closed;
        }
    }
}

/// Python's `ServiceTurn._wait_turn` over an explicit state: the lock-free shape the raw run
/// uses to wait for its turn without holding the core's mutex (hang suspect 2 — a status reader
/// must not queue behind a request waiting for the FIFO, and a second request's turn wait must
/// be able to poll while a first request generates). `unqueue` is called on the
/// Cancelled/Closed paths exactly where the method's `self.unqueue` was; its caller re-locks the
/// core briefly for it. [`ServiceCore::wait_turn_beat`] delegates here.
pub fn wait_turn_on(
    vram_cv: &VramQueue,
    fifo: &Arc<Fifo>,
    engine: &dyn EngineFacts,
    wait_key: usize,
    cancel: &dyn Fn() -> bool,
    keepalive: &mut dyn FnMut() -> bool,
    beat: Duration,
    unqueue: &mut dyn FnMut(usize),
) -> TurnWait {
    match vram_gate_on(vram_cv, cancel, keepalive, beat) {
        GateEnd::Open => {}
        GateEnd::Cancelled => {
            unqueue(wait_key);
            return TurnWait::Cancelled;
        }
        GateEnd::Closed => {
            unqueue(wait_key);
            return TurnWait::Closed;
        }
    }
    // Batch slots run requests concurrently, so no FIFO.
    if engine.batch() > 0 {
        return TurnWait::Acquired(None);
    }
    // A request waiting for the single turn sends a keep-alive now and then, so a client with
    // a stream idle timeout does not abort a healthy queued request; one that left while
    // queued gives its place up.
    let mut got = false;
    let mut guard: Option<FifoGuard> = None;
    while !got && !cancel() {
        if fifo.acquire_timeout(beat) {
            got = true;
            guard = Some(FifoGuard::new(Arc::clone(fifo)));
        } else if cancel() {
            break;
        } else if !keepalive() {
            // Python's GeneratorExit out of the ping: the consumer closed us; no longer queued.
            unqueue(wait_key);
            return TurnWait::Closed;
        }
    }
    if !got || cancel() {
        // Cancellation may win while the FIFO is acquired: the guard's drop releases it
        // (Python's `turn.close()` running the registered release).
        drop(guard);
        unqueue(wait_key);
        return TurnWait::Cancelled;
    }
    TurnWait::Acquired(guard)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::Qwen4;
    use crate::service_core::EngineFacts;
    use crate::text::ByteTokenizer;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A scripted engine: its slot count is set per test.
    struct ScriptedEngine {
        batch: u64,
    }
    impl EngineFacts for ScriptedEngine {
        fn max_context(&self) -> u64 {
            4096
        }
        fn batch(&self) -> u64 {
            self.batch
        }
    }

    fn core(batch: u64) -> ServiceCore<ByteTokenizer> {
        let eng: Arc<dyn EngineFacts> = Arc::new(ScriptedEngine { batch });
        ServiceCore::new(eng, ByteTokenizer, Box::new(Qwen4::new()), "m", None)
    }

    const FAST: Duration = Duration::from_millis(20);

    /// Register a waiting request the way `run` does before it waits (Python's
    /// `self.status["queued"] += 1; self.waiting[id(wait_key)] = {...}`).
    fn queued_request(c: &mut ServiceCore<ByteTokenizer>, key: usize) {
        {
            let lock = c.status_lock.clone();
            let _guard = lock.lock().unwrap();
            c.status.lock().unwrap().queued += 1;
            c.waiting.insert(
                key,
                crate::service_finish::WaitingRow {
                    api: "openai".to_string(),
                    model: "m".to_string(),
                    prompt_tokens: 4,
                    started: 0.0,
                    live: None,
                },
            );
        }
    }

    // ─── Fifo ────────────────────────────────────────────────────────────────

    #[test]
    fn the_fifo_holds_one_turn_and_release_wakes_a_waiter() {
        let fifo = Fifo::new();
        assert!(fifo.try_acquire());
        assert!(!fifo.try_acquire()); // Python's acquire(blocking=False)
        assert!(!fifo.acquire_timeout(FAST)); // times out while held
        let waiter = fifo.clone();
        let t = std::thread::spawn(move || waiter.acquire_timeout(Duration::from_secs(5)));
        std::thread::sleep(FAST);
        fifo.release();
        assert!(t.join().unwrap()); // the waiter got the turn
        assert!(!fifo.try_acquire()); // and holds it
    }

    // ─── vram_gate ───────────────────────────────────────────────────────────

    #[test]
    fn the_vram_gate_opens_when_no_resize_is_queued() {
        let c = core(0);
        assert!(matches!(
            c.vram_gate_beat(&|| false, &mut || true, FAST),
            GateEnd::Open
        ));
    }

    #[test]
    fn a_queued_resize_holds_the_gate_until_it_is_cleared() {
        let c = core(0);
        let mut resize = Map::new();
        resize.insert("reserve_mib".into(), serde_json::json!(2048));
        c.vram_cv.set(Some(resize));
        // The clearer thread holds only the queue (ServiceCore is not Send: the dialect box), so
        // the gate itself waits on this thread — the same wake-on-clear the resize route drives.
        let cv = c.vram_cv.clone();
        let clearer = std::thread::spawn(move || {
            std::thread::sleep(FAST * 2);
            cv.set(None);
        });
        // The resize is applied: the gate wakes and opens without waiting out its beat.
        assert!(matches!(c.vram_gate_beat(&|| false, &mut || true, FAST), GateEnd::Open));
        clearer.join().unwrap();
    }

    #[test]
    fn a_cancelled_request_leaves_the_vram_gate_and_a_left_one_closes_it() {
        let c = core(0);
        let mut resize = Map::new();
        resize.insert("reserve_mib".into(), serde_json::json!(2048));
        c.vram_cv.set(Some(resize));
        // Cancelled while queued: the gate answers after its beat, as Python's does.
        assert!(matches!(
            c.vram_gate_beat(&|| true, &mut || true, FAST),
            GateEnd::Cancelled
        ));
        // The consumer left at the ping: the gate answers Closed.
        assert!(matches!(
            c.vram_gate_beat(&|| false, &mut || false, FAST),
            GateEnd::Closed
        ));
    }

    // ─── unqueue ─────────────────────────────────────────────────────────────

    #[test]
    fn unqueueing_takes_the_request_out_of_the_waiting_rows() {
        let mut c = core(0);
        queued_request(&mut c, 7);
        queued_request(&mut c, 8);
        assert_eq!(c.status.lock().unwrap().queued, 2);
        c.unqueue(7);
        assert_eq!(c.status.lock().unwrap().queued, 1);
        assert_eq!(c.waiting.len(), 1);
        assert!(c.waiting.contains_key(&8));
        // An unknown key still loses the server's queue count (Python's unconditional `-=`).
        c.unqueue(99);
        assert_eq!(c.status.lock().unwrap().queued, 0);
    }

    // ─── wait_turn ───────────────────────────────────────────────────────────

    #[test]
    fn a_batch_engine_takes_the_turn_without_a_fifo() {
        let mut c = core(1); // batch slots: no FIFO
        queued_request(&mut c, 7);
        match c.wait_turn_beat(&|| false, 7, &mut || true, FAST) {
            TurnWait::Acquired(guard) => {
                assert!(guard.is_none()); // Python's `with turn:` closing an empty stack
                // The queue count survives: `_start_request` takes the request out (Python's).
                assert_eq!(c.status.lock().unwrap().queued, 1);
            }
            other => panic!("expected the turn, got {other:?}"),
        }
    }

    #[test]
    fn a_single_stream_takes_the_turn_and_dropping_the_guard_gives_it_back() {
        let mut c = core(0);
        queued_request(&mut c, 7);
        let guard = match c.wait_turn_beat(&|| false, 7, &mut || true, FAST) {
            TurnWait::Acquired(guard) => {
                assert!(guard.is_some());
                guard
            }
            other => panic!("expected the turn, got {other:?}"),
        };
        assert!(!c.fifo.try_acquire()); // the request holds the turn
        // The guard's drop is the turn's release (Python's `with turn:` closing the stack).
        drop(guard);
        assert!(c.fifo.try_acquire());
    }

    #[test]
    fn a_cancelled_request_gives_up_its_place() {
        let mut c = core(0);
        queued_request(&mut c, 7);
        // Cancellation before the acquire: the loop never runs (Python's `while not got and
        // not cancel.is_set()`), and the request is unqueued.
        assert!(matches!(
            c.wait_turn_beat(&|| true, 7, &mut || true, FAST),
            TurnWait::Cancelled
        ));
        assert_eq!(c.status.lock().unwrap().queued, 0);
        assert!(c.waiting.is_empty());
        assert!(c.fifo.try_acquire()); // the FIFO was never taken
    }

    #[test]
    fn a_consumer_that_left_while_queued_is_unqueued() {
        let mut c = core(0);
        c.fifo.try_acquire(); // another request holds the turn
        queued_request(&mut c, 7);
        // The acquire times out and the keep-alive finds the consumer gone: Closed, unqueued.
        assert!(matches!(
            c.wait_turn_beat(&|| false, 7, &mut || false, FAST),
            TurnWait::Closed
        ));
        assert_eq!(c.status.lock().unwrap().queued, 0);
        assert!(c.waiting.is_empty());
    }

    #[test]
    fn cancellation_winning_after_the_acquire_releases_the_fifo() {
        let mut c = core(0);
        queued_request(&mut c, 7);
        // The cancel predicate answers false at the loop head and true at the final check:
        // the acquire succeeds, then the cancellation wins (Python's "cancellation may win
        // while the FIFO is acquired" — `turn.close()` releases it).
        let calls = AtomicUsize::new(0);
        let cancel = || {
            let n = calls.fetch_add(1, Ordering::SeqCst) + 1;
            n >= 2
        };
        assert!(matches!(
            c.wait_turn_beat(&cancel, 7, &mut || true, FAST),
            TurnWait::Cancelled
        ));
        assert_eq!(c.status.lock().unwrap().queued, 0);
        assert!(c.fifo.try_acquire()); // the guard's drop released the turn
    }

    /// Handoff 5.3: a streaming request that queues at the service level and whose client then
    /// leaves must give up its place. The chat routes carry the run's `cancel` in a stream wrapper
    /// around the SSE body (`handler_raw::CancelOnStream`), so dropping the body — the only signal
    /// that the consumer is gone, the handler future having already completed — sets the cancel,
    /// and the queued turn wait notices it on its next beat instead of holding the place until the
    /// first token.
    #[test]
    fn dropping_the_stream_while_queued_leaves_the_request() {
        let mut c = core(0); // single-stream engine: the FIFO serialises turns
        assert!(c.fifo.try_acquire()); // another request holds the turn
        queued_request(&mut c, 7); // this one has to queue behind it

        // The SSE body, exactly as the chat routes wrap it, carrying the run's cancel.
        let cancel = Arc::new(crate::engine_control::WakeEvent::new());
        let (_tx, rx) = tokio::sync::mpsc::unbounded_channel::<u32>();
        let stream = crate::handler_raw::CancelOnStream::new(
            tokio_stream::wrappers::UnboundedReceiverStream::new(rx),
            &cancel,
        );

        // The client leaves a moment later — on another thread, while the request waits. Dropping
        // the body sets the run's cancel.
        let leaver = std::thread::spawn(move || {
            std::thread::sleep(FAST / 4);
            drop(stream);
        });

        // The queued request's turn wait sees the cancel arrive mid-wait and gives up its place
        // (Python's GeneratorExit reaching the queue wait's keep-alive). The keep-alive is a test
        // safety valve: the real one is always true and the cancel wins before the first is sent,
        // but if the stream drop ever stops setting the cancel the wait would spin forever, so the
        // valve ends it as Closed and the regression fails loudly instead of hanging the suite.
        let pings = AtomicUsize::new(0);
        let result = c.wait_turn_beat(
            &|| cancel.is_set(),
            7,
            &mut || pings.fetch_add(1, Ordering::SeqCst) < 50,
            FAST,
        );
        leaver.join().unwrap();

        assert!(
            matches!(result, TurnWait::Cancelled),
            "the dropped stream should have cancelled the queued request, got {result:?}"
        );
        assert_eq!(c.status.lock().unwrap().queued, 0);
        assert!(c.waiting.is_empty());
    }

    /// The other half of the cancel wire: a stream that RAN TO ITS END must not cancel its own
    /// finished run. The wrapper disarms its guard when it sees `Poll::Ready(None)` (the worker
    /// closed the channel), so dropping the completed response body afterwards — which happens on
    /// every successful streaming reply — leaves the run's cancel alone.
    #[test]
    fn a_stream_that_ran_to_its_end_does_not_cancel_its_run() {
        let cancel = Arc::new(crate::engine_control::WakeEvent::new());
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<u32>();
        let mut stream = crate::handler_raw::CancelOnStream::new(
            tokio_stream::wrappers::UnboundedReceiverStream::new(rx),
            &cancel,
        );
        tx.send(7).unwrap();
        drop(tx); // the worker closed the channel: the run finished

        let waker = std::task::Waker::noop();
        let mut cx = std::task::Context::from_waker(&waker);
        // Drain the buffered item, then read the closed channel's end: Ready(None) disarms the
        // guard.
        assert!(matches!(
            futures_core::Stream::poll_next(std::pin::Pin::new(&mut stream), &mut cx),
            std::task::Poll::Ready(Some(7))
        ));
        assert!(matches!(
            futures_core::Stream::poll_next(std::pin::Pin::new(&mut stream), &mut cx),
            std::task::Poll::Ready(None)
        ));

        // Dropping the completed body must NOT set the cancel: the run finished, the client did
        // not leave mid-generation.
        drop(stream);
        assert!(
            !cancel.is_set(),
            "a stream that ran to its end cancelled its own run"
        );
    }
}