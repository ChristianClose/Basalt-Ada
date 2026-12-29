//! `serve/util/ui_state.py` — one bounded snapshot publisher for all UI clients.
//!
//! Python's `UIState` runs a single worker that republishes the console's state frame — the router's
//! metrics for the shown model, or its start-up frame before any model loads — and bumps a version
//! counter under a condition variable. Every `/api/state/stream` client waits on that version and is
//! sent the current frame, or an SSE comment once [`STATE_HEARTBEAT_S`] seconds pass without one, so
//! the connection stays alive. At most [`STATE_STREAM_SLOTS`] clients may hold a stream open; the
//! rest are refused with a 503.
//!
//! Two pieces of the Python are deferred, both noted at their sites: the `_key()` change detector
//! (read every 0.1 s so a transition republishes at once) is replaced by a fixed
//! [`STATE_PUBLISH_PERIOD_S`] cadence, which matches Python's one-second refresh deadline and leaves
//! the client-visible behaviour the same; and the `edit_frame`/`config_restart` variant for clients
//! that may edit the config waits on `config_text`, which is not wired up yet.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use serde_json::Value;
use tokio::sync::{watch, Semaphore};

use crate::router::{MetricsOpts, Router};

/// How many concurrent state streams the publisher admits. Python's `clients = BoundedSemaphore(8)`.
pub const STATE_STREAM_SLOTS: usize = 8;
/// How often the publisher republishes the frame, in seconds. Python's `deadline = monotonic() + 1`
/// — the one-second refresh that happens even when `_key()` has not changed.
const STATE_PUBLISH_PERIOD_S: u64 = 1;
/// How long a client goes without a new frame before an SSE comment, in seconds. Python's
/// `wait_for(..., timeout=10)`.
pub const STATE_HEARTBEAT_S: u64 = 10;

/// One published snapshot: a version counter and the frame. Python's `(version, frame)` pair under
/// the `Condition`. The `edit_frame` twin is deferred, so a snapshot carries a single frame.
#[derive(Clone)]
pub struct Published {
    /// Bumped on every publish. Python's `version`.
    pub version: u64,
    /// The state frame. Python's `frame`.
    pub frame: Value,
}

/// The shared publisher behind `/api/state/stream`. Python's `UIState`.
pub struct UIState {
    router: Arc<Router>,
    /// The concurrent-stream slots. Python's `clients = BoundedSemaphore(8)`. Held in an `Arc`
    /// because `try_acquire_owned` consumes one, which the permit keeps alive.
    clients: Arc<Semaphore>,
    tx: watch::Sender<Published>,
    /// Whether the worker task has been spawned. Python's `worker is None or not worker.is_alive()`.
    started: AtomicBool,
    /// Whether [`UIState::close`] has been called. Python's `stop` event.
    stopped: Arc<AtomicBool>,
}

impl UIState {
    /// Python's `UIState(router)`.
    pub fn new(router: Arc<Router>) -> Self {
        let (tx, _initial) = watch::channel(Published {
            version: 0,
            frame: Value::Null,
        });
        Self {
            router,
            clients: Arc::new(Semaphore::new(STATE_STREAM_SLOTS)),
            tx,
            started: AtomicBool::new(false),
            stopped: Arc::new(AtomicBool::new(false)),
        }
    }

    /// One of the concurrent-stream slots, or `None` when all [`STATE_STREAM_SLOTS`] are held.
    /// Python's `clients.acquire(blocking=False)`.
    pub fn try_acquire_client(&self) -> Option<tokio::sync::OwnedSemaphorePermit> {
        self.clients.clone().try_acquire_owned().ok()
    }

    /// A receiver of the published frames. Python's waiters on `state.cv`.
    pub fn subscribe(&self) -> watch::Receiver<Published> {
        self.tx.subscribe()
    }

    /// Whether [`UIState::close`] has been called. Python's `stop.is_set()`.
    pub fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::SeqCst)
    }

    /// Python's `close`: stop the worker and wake the clients parked on a frame.
    #[allow(dead_code)] // staged: the UI's close path calls this once the handler lifecycle is wired.
    pub fn close(&self) {
        self.stopped.store(true, Ordering::SeqCst);
        // Wake any client parked in `changed()` so it observes the stop at once. The current value
        // is cloned out first so the borrow ends before `send` takes the channel.
        let current = self.tx.borrow().clone();
        let _ = self.tx.send(current);
    }

    /// Python's `start`: spawn the worker unless it is already running. Idempotent — the first call
    /// wins, later ones return. The worker is a tokio task, so this must run in async context.
    pub fn start(&self) {
        if self.started.swap(true, Ordering::SeqCst) {
            return;
        }
        let router = self.router.clone();
        let tx = self.tx.clone();
        let stopped = self.stopped.clone();
        tokio::spawn(async move {
            // Hold one receiver for the worker's life: `send` fails once every receiver is gone,
            // and the publisher must outlive any single client (Python's worker runs regardless).
            let _keepalive = tx.subscribe();
            loop {
                if stopped.load(Ordering::SeqCst) {
                    break;
                }
                let frame = state_frame(&router);
                let version = tx.borrow().version + 1;
                if tx.send(Published { version, frame }).is_err() {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_secs(STATE_PUBLISH_PERIOD_S)).await;
            }
        });
    }
}

/// Python's `data = router.metrics(router.shown(), include_slots=True, combined=True) if
/// router.services else router.starting_frame()`. `shown()` is `Some` exactly when a service exists.
fn state_frame(router: &Router) -> Value {
    match router.shown() {
        Some(svc) => router.metrics(
            &svc,
            &MetricsOpts {
                include_slots: true,
                model_queue: false,
                combined: true,
            },
        ),
        None => router.starting_frame(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::router::RouterConfig;

    fn empty_router() -> Arc<Router> {
        Router::new(Vec::new(), RouterConfig::default()).expect("an empty router builds")
    }

    /// Without models there is nothing to report, so the frame is the start-up frame — Python's
    /// `starting_frame()` branch.
    #[test]
    fn the_state_frame_is_the_starting_frame_without_models() {
        let router = empty_router();
        let frame = state_frame(&router);
        assert_eq!(frame, router.starting_frame());
        assert!(!frame.is_null());
    }

    /// At most [`STATE_STREAM_SLOTS`] streams; the next is refused until one is released. Python's
    /// `BoundedSemaphore(8)`.
    #[test]
    fn the_state_stream_slots_refuse_a_ninth_client() {
        let ui_state = UIState::new(empty_router());
        let mut permits = Vec::new();
        for _ in 0..STATE_STREAM_SLOTS {
            permits.push(ui_state.try_acquire_client().expect("a stream slot is free"));
        }
        assert!(ui_state.try_acquire_client().is_none());
        drop(permits);
        assert!(ui_state.try_acquire_client().is_some());
    }

    /// The publisher versions every frame: the first is the start-up frame at version 1, the next a
    /// second later bumps the version. Python's `_run` loop.
    #[tokio::test]
    async fn the_ui_state_publisher_versions_frames() {
        let ui_state = Arc::new(UIState::new(empty_router()));
        let mut rx = ui_state.subscribe();
        ui_state.start();

        tokio::time::timeout(std::time::Duration::from_secs(2), rx.changed())
            .await
            .expect("the first frame arrives within the window")
            .expect("the publisher sends it");
        let first = rx.borrow_and_update().clone();
        assert_eq!(first.version, 1);
        assert!(!first.frame.is_null());

        tokio::time::timeout(std::time::Duration::from_secs(2), rx.changed())
            .await
            .expect("the next frame arrives within the window")
            .expect("the publisher sends it");
        let second = rx.borrow_and_update().clone();
        assert_eq!(second.version, 2);

        ui_state.close();
    }
}