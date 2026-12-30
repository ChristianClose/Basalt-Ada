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
