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
