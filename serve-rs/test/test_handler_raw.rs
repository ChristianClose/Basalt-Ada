mod run_tests {
    use super::super::run_unless_dropped;
    use crate::engine_control::WakeEvent;
    use std::sync::mpsc;
    use std::sync::Arc;
    use std::time::Duration;

    #[tokio::test]
    async fn a_finished_run_returns_its_value_and_leaves_cancel_alone() {
        let cancel = Arc::new(WakeEvent::new());
        let value = run_unless_dropped(&cancel, || 7).await.expect("the run finishes");
        assert_eq!(value, 7);
        assert!(!cancel.is_set(), "a run that finished was not cancelled");
    }

    /// The run stands in for a generation that only ends when cancelled: dropping the awaiting
    /// future (the disconnect) must set `cancel`, which ends it. The outcome goes over a channel
    /// with a timeout so a regression fails instead of hanging.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn dropping_the_future_cancels_the_run() {
        let cancel = Arc::new(WakeEvent::new());
        let (done_tx, done_rx) = mpsc::channel();
        let seen = Arc::clone(&cancel);
        let waiting = run_unless_dropped(&cancel, move || {
            let mut beats = 0;
            while !seen.is_set() && beats < 400 {
                std::thread::sleep(Duration::from_millis(10));
                beats += 1;
            }
            let _ = done_tx.send(seen.is_set());
        });
        // The client leaves: the timeout drops the future mid-run.
        assert!(tokio::time::timeout(Duration::from_millis(100), waiting).await.is_err());
        let cancelled = done_rx
            .recv_timeout(Duration::from_secs(3))
            .expect("the run ended after the drop");
        assert!(cancelled, "it ended because cancel was set, not because it ran out of beats");
    }
}

mod blocking_tests {
    use super::super::blocking;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    /// On one worker thread, bare blocking work starves every other task; `blocking` must not.
    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    async fn blocking_work_does_not_starve_the_runtime() {
        let ticks = Arc::new(AtomicUsize::new(0));
        let ticker = Arc::clone(&ticks);
        tokio::spawn(async move {
            loop {
                ticker.fetch_add(1, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        });
        let seen = Arc::clone(&ticks);
        let advanced = tokio::spawn(async move {
            let before = seen.load(Ordering::SeqCst);
            blocking(|| std::thread::sleep(Duration::from_millis(300)));
            seen.load(Ordering::SeqCst) - before
        })
        .await
        .unwrap();
        assert!(advanced >= 5, "the ticker ran {advanced} times while the work blocked");
    }

    /// A current-thread runtime cannot `block_in_place`; the work must run in place, not panic.
    #[tokio::test]
    async fn blocking_runs_in_place_on_a_current_thread_runtime() {
        assert_eq!(blocking(|| 7), 7);
    }

    #[test]
    fn blocking_runs_with_no_runtime_at_all() {
        assert_eq!(blocking(|| 7), 7);
    }
}

mod queue_wait_tests {
    use super::super::*;
    use crate::router::RouterConfig;
    use std::sync::mpsc;
    use std::time::Duration;

    /// A minimal unit, as the other handler modules' tests carry: every seam at its default. A
    /// lone unmanaged model is loaded from the start, so no swap is needed.
    struct TestUnit;

    impl RouterUnit for TestUnit {
        fn model(&self) -> String {
            "m".to_string()
        }
        fn gpu_indices(&self) -> Option<Vec<i64>> {
            None
        }
        fn gpu_index(&self) -> Option<i64> {
            None
        }
        fn vision_card(&self) -> Option<i64> {
            None
        }
        fn reading(&self) -> usize {
            0
        }
        fn expected_slots(&self) -> Option<usize> {
            None
        }
        fn batch(&self) -> usize {
            0
        }
        fn load(&self) -> Result<(), ServerFailure> {
            Ok(())
        }
        fn stop(&self) {}
    }

    /// A router over one loaded model with one slot and a bounded queue (a bound is what makes a
    /// second generation wait for the slot): the first turn is granted, the second is queued
    /// behind it. Returns (router, granted turn, queued turn).
    fn queued_behind_a_granted_turn() -> (Arc<Router>, Arc<Turn>, Arc<Turn>) {
        let unit: Arc<dyn RouterUnit> = Arc::new(TestUnit);
        let config = RouterConfig { max_queue: 8, ..RouterConfig::default() };
        let router = Router::new(vec![unit.clone()], config).expect("one model builds a router");
        let opts = JoinOpts { generation: true, ..JoinOpts::default() };
        let first = router.join(&unit, &opts);
        assert!(
            matches!(router.wait(&first, Some(0.0)), Ok(true)),
            "the first turn takes the free slot"
        );
        let queued = router.join(&unit, &opts);
        assert!(
            matches!(router.wait(&queued, Some(0.0)), Ok(false)),
            "the second turn queues behind the first"
        );
        (router, first, queued)
    }

    /// `wait_for_turn_until` on its own thread; the outcome arrives on the channel.
    fn wait_on_a_thread(
        router: &Arc<Router>,
        turn: &Arc<Turn>,
        gone: &Arc<AtomicBool>,
    ) -> mpsc::Receiver<Result<(), ServerFailure>> {
        let (sender, receiver) = mpsc::channel();
        let (router, turn, gone) = (Arc::clone(router), Arc::clone(turn), Arc::clone(gone));
        std::thread::spawn(move || {
            let outcome = wait_for_turn_until(&router, &turn, &gone);
            let _ = sender.send(outcome);
        });
        receiver
    }

    #[test]
    fn set_on_drop_sets_its_flag_only_when_dropped() {
        let flag = Arc::new(AtomicBool::new(false));
        let guard = SetOnDrop(Arc::clone(&flag));
        assert!(!flag.load(Ordering::SeqCst), "creating the guard leaves the flag alone");
        let moved = guard; // a move is not a drop
        assert!(!flag.load(Ordering::SeqCst), "moving the guard leaves the flag alone");
        drop(moved);
        assert!(flag.load(Ordering::SeqCst), "dropping the guard sets the flag");
    }

    #[test]
    fn a_queued_turn_gives_up_with_client_gone_once_the_flag_is_set() {
        // The flag set mid-wait: the queued turn leaves with ClientGone within a poll beat.
        let (router, first, queued) = queued_behind_a_granted_turn();
        let gone = Arc::new(AtomicBool::new(false));
        let outcome = wait_on_a_thread(&router, &queued, &gone);
        assert!(
            outcome.recv_timeout(Duration::from_millis(100)).is_err(),
            "the queued turn is still waiting while the flag is clear"
        );
        gone.store(true, Ordering::SeqCst);
        let outcome = outcome
            .recv_timeout(Duration::from_secs(2))
            .expect("the wait ended within a poll beat of the flag being set");
        assert!(
            matches!(outcome, Err(ServerFailure::ClientGone(_))),
            "the wait ends with ClientGone"
        );
        router.leave(&queued);
        router.leave(&first);
        router.stop();

        // The flag set before the wait starts: it gives up at once, without waiting a beat.
        let (router, first, queued) = queued_behind_a_granted_turn();
        let gone = Arc::new(AtomicBool::new(true));
        let outcome = wait_on_a_thread(&router, &queued, &gone)
            .recv_timeout(Duration::from_millis(400))
            .expect("a flag already set ends the wait before its first beat");
        assert!(matches!(outcome, Err(ServerFailure::ClientGone(_))));
        router.leave(&queued);
        router.leave(&first);
        router.stop();

        // The flag never set: the turn waits until the first one leaves, then gets its turn.
        let (router, first, queued) = queued_behind_a_granted_turn();
        let gone = Arc::new(AtomicBool::new(false));
        let outcome = wait_on_a_thread(&router, &queued, &gone);
        assert!(outcome.recv_timeout(Duration::from_millis(100)).is_err());
        router.leave(&first);
        let outcome = outcome
            .recv_timeout(Duration::from_secs(2))
            .expect("the queued turn is granted once the slot frees");
        assert!(outcome.is_ok(), "a clear flag lets the queued turn through");
        router.leave(&queued);
        router.stop();
    }

    /// The blocking pool is capped at one thread. An async queue wait must not occupy it: a probe
    /// submitted while the wait is still queued has to run, or waiters alone would exhaust the pool
    /// (handoff 5.2 option 2). Under the old `spawn_blocking` design the wait held the pool's only
    /// thread for its whole duration, so this probe would time out.
    #[test]
    fn an_async_queue_wait_does_not_occupy_a_blocking_thread() {
        let (router, first, queued) = queued_behind_a_granted_turn();
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .max_blocking_threads(1)
            .enable_all()
            .build()
            .expect("a runtime builds");
        // A failed assertion must not unwind through the runtime's drop, which would wait on the
        // very thread this test is about; catch it, shut the runtime down on a clock, clean up,
        // re-raise.
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            runtime.block_on(async {
                // The wait, queued behind the granted turn, kept alive while the probe runs.
                let waiter = {
                    let (router, queued) = (Arc::clone(&router), Arc::clone(&queued));
                    tokio::spawn(async move { wait_for_turn_async(&router, &queued).await })
                };
                // Let the wait get going, so under the old design its thread hold is in place
                // before the probe is submitted.
                tokio::time::sleep(Duration::from_millis(50)).await;
                let probed = tokio::time::timeout(
                    Duration::from_millis(500),
                    tokio::task::spawn_blocking(|| 7),
                )
                .await
                .expect(
                    "the probe ran while the async wait was still queued: the wait must not hold \
                     the blocking pool's only thread",
                )
                .expect("the probe ran without panicking");
                assert_eq!(probed, 7);
                // Happy path: cancel the wait; the leaves below clear the queue.
                waiter.abort();
                let _ = waiter.await;
            })
        }));
        // Under the old design this abort drops the wait's future, whose drop-guard frees the
        // blocking thread; under the new one there was never a thread to free.
        runtime.shutdown_timeout(Duration::from_secs(2));
        router.leave(&queued);
        router.leave(&first);
        router.stop();
        if let Err(panic) = outcome {
            std::panic::resume_unwind(panic);
        }
    }
}

mod disconnect_tests {
    use super::super::*;
    use crate::router::RouterConfig;
    use std::time::Duration;

    /// A unit whose raw run blocks until its cancel is set — the shape a real generation takes once
    /// a reply is under way. It flags when it starts and when it ends, and records whether it saw
    /// the cancel, so a handler test can drive it without channels: the unit must be `Send + Sync`,
    /// and `std::sync::mpsc::Sender` is not `Sync`.
    struct CancelUnit {
        entered: Arc<AtomicBool>,
        saw_cancel: Arc<AtomicBool>,
        done: Arc<AtomicBool>,
    }

    impl RouterUnit for CancelUnit {
        fn model(&self) -> String {
            "m".to_string()
        }
        fn gpu_indices(&self) -> Option<Vec<i64>> {
            None
        }
        fn gpu_index(&self) -> Option<i64> {
            None
        }
        fn vision_card(&self) -> Option<i64> {
            None
        }
        fn reading(&self) -> usize {
            0
        }
        fn expected_slots(&self) -> Option<usize> {
            None
        }
        fn batch(&self) -> usize {
            0
        }
        fn load(&self) -> Result<(), ServerFailure> {
            Ok(())
        }
        fn stop(&self) {}
        fn run_raw(
            &self,
            args: RawRunArgs,
            emit: &mut dyn FnMut(RawItem) -> ServiceFlow,
        ) -> Result<(), SoloFailure> {
            self.entered.store(true, Ordering::SeqCst);
            // A real generation ends at its next cancel check; this one checks every 10 ms and gives
            // up after 400 beats (4 s) so a regression fails instead of hanging.
            let mut beats = 0;
            while !args.cancel.is_set() && beats < 400 {
                std::thread::sleep(Duration::from_millis(10));
                beats += 1;
            }
            self.saw_cancel.store(args.cancel.is_set(), Ordering::SeqCst);
            let _ = emit(RawItem::Done(RawDone {
                finish: if args.cancel.is_set() {
                    "cancel".to_string()
                } else {
                    "length".to_string()
                },
                completion_tokens: 0,
                reused: 0,
                timings: None,
                prompt_tokens: 0,
                stop_sequence: None,
            }));
            self.done.store(true, Ordering::SeqCst);
            Ok(())
        }
    }

    /// The disconnect at the handler level. The `/completions` handler runs the generation on the
    /// blocking pool through [`run_unless_dropped`]; a client that leaves drops the handler future,
    /// which sets the run's cancel and ends it, and the run's [`TurnGuard`] then releases the model's
    /// turn for the next request. Replace the `run_unless_dropped(...)` call with the old inline
    /// `blocking(...)` and nothing sets the cancel on the drop: the run never sees it, and this test
    /// fails. (The sibling `wait_for_turn_async` call sites are covered by `queue_wait_tests`.)
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn dropping_the_completions_handler_cancels_the_run_and_releases_its_turn() {
        let entered = Arc::new(AtomicBool::new(false));
        let saw_cancel = Arc::new(AtomicBool::new(false));
        let done = Arc::new(AtomicBool::new(false));
        let unit: Arc<dyn RouterUnit> = Arc::new(CancelUnit {
            entered: Arc::clone(&entered),
            saw_cancel: Arc::clone(&saw_cancel),
            done: Arc::clone(&done),
        });

        let config = RouterConfig {
            max_queue: 8,
            ..RouterConfig::default()
        };
        let router = Router::new(vec![Arc::clone(&unit)], config).expect("one model builds a router");
        let state = Arc::new(AppState {
            models: vec![crate::ModelInfo {
                name: "m".into(),
            }],
            engines: Arc::new(std::sync::Mutex::new(Vec::new())),
            tokenizers: vec![],
            router: Arc::clone(&router),
            grammar: crate::GrammarOptions::default(),
            api_key: String::new(),
            cors_origins: Vec::new(),
            host_names: Vec::new(),
            session_headers: Vec::new(),
            logs: Arc::new(crate::logbuf::LogBuffer::new()),
            ui_state: std::sync::OnceLock::new(),
            config_text: None,
            settings_view: None,
            health_loading_503: false,
        });

        // The handler, wrapped in the timeout that stands in for the client leaving: it drops the
        // handler future 100 ms in, as a disconnecting client does.
        let handle = tokio::spawn(async move {
            tokio::time::timeout(
                Duration::from_millis(100),
                completions(
                    State(state),
                    HeaderMap::new(),
                    Bytes::from(r#"{"model":"m","prompt":"hi"}"#),
                ),
            )
            .await
        });

        // Wait for the handler to take the model's turn and enter the run.
        let mut waited = 0;
        while !entered.load(Ordering::SeqCst) && waited < 600 {
            tokio::time::sleep(Duration::from_millis(5)).await;
            waited += 1;
        }
        assert!(
            entered.load(Ordering::SeqCst),
            "the handler enters the run within 3 s"
        );

        // The next request's turn queues behind the one the handler holds.
        let next_turn = router.join(
            &unit,
            &JoinOpts {
                generation: true,
                ..JoinOpts::default()
            },
        );
        assert!(
            matches!(router.wait(&next_turn, Some(0.0)), Ok(false)),
            "the next turn queues behind the handler's turn"
        );

        // The client leaves: the timeout drops the handler, which must cancel the run.
        let outcome = handle.await.expect("the handler task finishes");
        assert!(
            outcome.is_err(),
            "the handler future was dropped by the timeout (the disconnect)"
        );

        // The run ends because the cancel was set, not because it ran out of beats.
        let mut waited = 0;
        while !done.load(Ordering::SeqCst) && waited < 600 {
            tokio::time::sleep(Duration::from_millis(5)).await;
            waited += 1;
        }
        assert!(done.load(Ordering::SeqCst), "the run ended after the drop");
        assert!(
            saw_cancel.load(Ordering::SeqCst),
            "the run ended because cancel was set, not because it ran out of beats"
        );

        // The cancelled run released the model's turn: the queued next turn got it.
        let mut granted = false;
        let mut waited = 0;
        while waited < 600 {
            if matches!(router.wait(&next_turn, Some(0.0)), Ok(true)) {
                granted = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
            waited += 1;
        }
        router.leave(&next_turn);
        router.stop();
        assert!(
            granted,
            "the cancelled run released the turn for the next request"
        );
    }

    /// The same disconnect at the kobold/horde generate path (handoff 5.4). `kobold_generate_core`
    /// used to be a synchronous function wrapped in `blocking(...)`, so a client that left could not
    /// stop the generation: `block_in_place` ran it to completion and the model's turn stayed held
    /// until the whole reply was written. It now runs the generation through `run_unless_dropped`
    /// exactly like `/v1/completions`, so dropping this handler future sets the run's cancel and
    /// releases the turn. Replace that call with the old inline `blocking(...)` and nothing sets the
    /// cancel on the drop: the run never sees it, and this test fails.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn dropping_the_kobold_handler_cancels_the_run_and_releases_its_turn() {
        let entered = Arc::new(AtomicBool::new(false));
        let saw_cancel = Arc::new(AtomicBool::new(false));
        let done = Arc::new(AtomicBool::new(false));
        let unit: Arc<dyn RouterUnit> = Arc::new(CancelUnit {
            entered: Arc::clone(&entered),
            saw_cancel: Arc::clone(&saw_cancel),
            done: Arc::clone(&done),
        });

        let config = RouterConfig {
            max_queue: 8,
            ..RouterConfig::default()
        };
        let router = Router::new(vec![Arc::clone(&unit)], config).expect("one model builds a router");
        let state = Arc::new(AppState {
            models: vec![crate::ModelInfo {
                name: "m".into(),
            }],
            engines: Arc::new(std::sync::Mutex::new(Vec::new())),
            tokenizers: vec![],
            router: Arc::clone(&router),
            grammar: crate::GrammarOptions::default(),
            api_key: String::new(),
            cors_origins: Vec::new(),
            host_names: Vec::new(),
            session_headers: Vec::new(),
            logs: Arc::new(crate::logbuf::LogBuffer::new()),
            ui_state: std::sync::OnceLock::new(),
            config_text: None,
            settings_view: None,
            health_loading_503: false,
        });

        // The handler, wrapped in the timeout that stands in for the client leaving: it drops the
        // handler future 100 ms in, as a disconnecting horde worker does.
        let handle = tokio::spawn(async move {
            tokio::time::timeout(
                Duration::from_millis(100),
                kobold_generate(
                    State(state),
                    HeaderMap::new(),
                    Bytes::from(r#"{"model":"m","prompt":"hi"}"#),
                ),
            )
            .await
        });

        // Wait for the handler to take the model's turn and enter the run.
        let mut waited = 0;
        while !entered.load(Ordering::SeqCst) && waited < 600 {
            tokio::time::sleep(Duration::from_millis(5)).await;
            waited += 1;
        }
        assert!(
            entered.load(Ordering::SeqCst),
            "the handler enters the run within 3 s"
        );

        // The next request's turn queues behind the one the handler holds.
        let next_turn = router.join(
            &unit,
            &JoinOpts {
                generation: true,
                ..JoinOpts::default()
            },
        );
        assert!(
            matches!(router.wait(&next_turn, Some(0.0)), Ok(false)),
            "the next turn queues behind the handler's turn"
        );

        // The client leaves: the timeout drops the handler, which must cancel the run.
        let outcome = handle.await.expect("the handler task finishes");
        assert!(
            outcome.is_err(),
            "the handler future was dropped by the timeout (the disconnect)"
        );

        // The run ends because the cancel was set, not because it ran out of beats.
        let mut waited = 0;
        while !done.load(Ordering::SeqCst) && waited < 600 {
            tokio::time::sleep(Duration::from_millis(5)).await;
            waited += 1;
        }
        assert!(done.load(Ordering::SeqCst), "the run ended after the drop");
        assert!(
            saw_cancel.load(Ordering::SeqCst),
            "the run ended because cancel was set, not because it ran out of beats"
        );

        // The cancelled run released the model's turn: the queued next turn got it.
        let mut granted = false;
        let mut waited = 0;
        while waited < 600 {
            if matches!(router.wait(&next_turn, Some(0.0)), Ok(true)) {
                granted = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
            waited += 1;
        }
        router.leave(&next_turn);
        router.stop();
        assert!(
            granted,
            "the cancelled kobold run released the turn for the next request"
        );
    }

    #[tokio::test]
    async fn raw_routes_reject_disabled_or_invalid_grammar() {
        let unit: Arc<dyn RouterUnit> = Arc::new(CancelUnit {
            entered: Arc::new(AtomicBool::new(false)),
            saw_cancel: Arc::new(AtomicBool::new(false)),
            done: Arc::new(AtomicBool::new(false)),
        });
        let router = Router::new(vec![Arc::clone(&unit)], RouterConfig::default())
            .expect("one model builds a router");
        let state = Arc::new(AppState {
            models: vec![crate::ModelInfo { name: "m".into() }],
            engines: Arc::new(std::sync::Mutex::new(Vec::new())),
            tokenizers: vec![],
            router: Arc::clone(&router),
            grammar: crate::GrammarOptions { gbnf: false, engine: true, ..crate::GrammarOptions::default() },
            api_key: String::new(),
            cors_origins: Vec::new(),
            host_names: Vec::new(),
            session_headers: Vec::new(),
            logs: Arc::new(crate::logbuf::LogBuffer::new()),
            ui_state: std::sync::OnceLock::new(),
            config_text: None,
            settings_view: None,
            health_loading_503: false,
        });

        let r1 = completions(
            State(Arc::clone(&state)),
            HeaderMap::new(),
            Bytes::from(r#"{"model":"m","prompt":"hi","grammar":"root ::= \"a\""}"#),
        )
        .await;
        assert_eq!(r1.status(), StatusCode::BAD_REQUEST);

        let r2 = kobold_generate(
            State(Arc::clone(&state)),
            HeaderMap::new(),
            Bytes::from(r#"{"model":"m","prompt":"hi","grammar":"root ::= \"a\""}"#),
        )
        .await;
        assert_eq!(r2.status(), StatusCode::BAD_REQUEST);
        router.stop();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn raw_streams_emit_incrementally_and_cancel_on_body_drop() {
        struct StreamUnit {
            saw_cancel: Arc<AtomicBool>,
            done: Arc<AtomicBool>,
        }
        impl RouterUnit for StreamUnit {
            fn model(&self) -> String { "m".to_string() }
            fn gpu_indices(&self) -> Option<Vec<i64>> { None }
            fn gpu_index(&self) -> Option<i64> { None }
            fn vision_card(&self) -> Option<i64> { None }
            fn reading(&self) -> usize { 0 }
            fn expected_slots(&self) -> Option<usize> { None }
            fn batch(&self) -> usize { 0 }
            fn load(&self) -> Result<(), ServerFailure> { Ok(()) }
            fn stop(&self) {}
            fn run_raw(
                &self,
                args: RawRunArgs,
                emit: &mut dyn FnMut(RawItem) -> ServiceFlow,
            ) -> Result<(), SoloFailure> {
                if matches!(emit(RawItem::Piece("hi".to_string())), ServiceFlow::Stop) {
                    self.saw_cancel.store(true, Ordering::SeqCst);
                    self.done.store(true, Ordering::SeqCst);
                    return Ok(());
                }
                let mut beats = 0;
                while !args.cancel.is_set() && beats < 400 {
                    std::thread::sleep(Duration::from_millis(10));
                    beats += 1;
                }
                self.saw_cancel.store(args.cancel.is_set(), Ordering::SeqCst);
                let _ = emit(RawItem::Done(RawDone {
                    finish: "cancel".to_string(),
                    completion_tokens: 1,
                    reused: 0,
                    timings: None,
                    prompt_tokens: 1,
                    stop_sequence: None,
                }));
                self.done.store(true, Ordering::SeqCst);
                Ok(())
            }
        }

        for is_kobold in [false, true] {
            let saw_cancel = Arc::new(AtomicBool::new(false));
            let done = Arc::new(AtomicBool::new(false));
            let unit: Arc<dyn RouterUnit> = Arc::new(StreamUnit {
                saw_cancel: Arc::clone(&saw_cancel),
                done: Arc::clone(&done),
            });
            let router = Router::new(vec![Arc::clone(&unit)], RouterConfig { max_queue: 8, ..RouterConfig::default() })
                .expect("router builds");
            let state = Arc::new(AppState {
                models: vec![crate::ModelInfo { name: "m".into() }],
                engines: Arc::new(std::sync::Mutex::new(Vec::new())),
                tokenizers: vec![],
                router: Arc::clone(&router),
                grammar: crate::GrammarOptions::default(),
                api_key: String::new(),
                cors_origins: Vec::new(),
                host_names: Vec::new(),
                session_headers: Vec::new(),
                logs: Arc::new(crate::logbuf::LogBuffer::new()),
                ui_state: std::sync::OnceLock::new(),
                config_text: None,
                settings_view: None,
                health_loading_503: false,
            });
            let resp = if is_kobold {
                kobold_generate_stream(
                    State(state),
                    HeaderMap::new(),
                    Bytes::from(r#"{"model":"m","prompt":"hi"}"#),
                )
                .await
            } else {
                completions(
                    State(state),
                    HeaderMap::new(),
                    Bytes::from(r#"{"model":"m","prompt":"hi","stream":true}"#),
                )
                .await
            };
            assert_eq!(resp.status(), StatusCode::OK);
            let mut body_stream = resp.into_body().into_data_stream();
            // First chunk must arrive while run_raw is STILL blocked waiting on cancel!
            let frame = tokio::time::timeout(Duration::from_secs(2), async {
                std::future::poll_fn(|cx| {
                    futures_core::Stream::poll_next(std::pin::Pin::new(&mut body_stream), cx)
                })
                .await
            })
            .await
            .expect("first SSE frame arrives before generation completes")
            .expect("stream has a frame")
            .expect("frame ok");
            let text = std::str::from_utf8(&frame).unwrap();
            assert!(text.contains("hi"), "chunk carries token: {text:?}");
            assert!(!done.load(Ordering::SeqCst), "stream emitted incrementally before run finished");

            drop(body_stream);
            let mut waited = 0;
            while !done.load(Ordering::SeqCst) && waited < 400 {
                tokio::time::sleep(Duration::from_millis(10)).await;
                waited += 1;
            }
            assert!(done.load(Ordering::SeqCst));
            assert!(saw_cancel.load(Ordering::SeqCst), "dropping SSE body cancels the run");
            router.stop();
        }
    }
}

mod tests {
    use super::super::*;
    use std::collections::HashMap;

    #[test]
    fn completions_prompt_takes_a_string() {
        assert_eq!(completions_prompt(&json!({ "prompt": "hi" })).unwrap(), "hi");
    }

    #[test]
    fn completions_prompt_takes_a_list_of_exactly_one() {
        assert_eq!(completions_prompt(&json!({ "prompt": ["hi"] })).unwrap(), "hi");
    }

    #[test]
    fn completions_prompt_refuses_a_list_of_more_than_one() {
        let error = completions_prompt(&json!({ "prompt": ["a", "b"] })).unwrap_err();
        assert!(error.contains("exactly one prompt"), "{error}");
    }

    #[test]
    fn completions_prompt_refuses_a_list_holding_a_non_string() {
        let error = completions_prompt(&json!({ "prompt": ["a", 2] })).unwrap_err();
        assert!(error.contains("a string or a list of strings"), "{error}");
    }

    #[test]
    fn completions_prompt_refuses_anything_that_is_not_a_string() {
        for prompt in [json!(5), json!(true), json!(null), json!({}), json!([1, 2, 3])] {
            let error = completions_prompt(&json!({ "prompt": prompt })).unwrap_err();
            assert!(error.contains("a string or a list of strings"), "{prompt} gave {error}");
        }
        // An absent prompt is the same 400.
        assert!(completions_prompt(&json!({}))
            .unwrap_err()
            .contains("a string or a list of strings"));
    }

    #[test]
    fn kobold_prompt_takes_a_string() {
        assert_eq!(kobold_prompt(&json!({ "prompt": "hi" })).unwrap(), "hi");
        assert_eq!(kobold_prompt(&json!({ "prompt": "" })).unwrap(), "");
    }

    #[test]
    fn kobold_prompt_refuses_anything_that_is_not_a_string() {
        for prompt in [json!(5), json!(true), json!(null), json!({}), json!(["a"])] {
            let error = kobold_prompt(&json!({ "prompt": prompt })).unwrap_err();
            assert!(error.contains("a string"), "{prompt} gave {error}");
        }
        // An absent prompt is the same 400.
        assert!(kobold_prompt(&json!({})).unwrap_err().contains("a string"));
    }

    #[test]
    fn kobold_stop_sequence_absent_or_null_is_none() {
        assert!(kobold_stop_sequence(&json!({})).unwrap().is_none());
        assert!(kobold_stop_sequence(&json!({ "stop_sequence": null }))
            .unwrap()
            .is_none());
    }

    #[test]
    fn kobold_stop_sequence_empty_list_is_none() {
        assert!(kobold_stop_sequence(&json!({ "stop_sequence": [] }))
            .unwrap()
            .is_none());
    }

    #[test]
    fn kobold_stop_sequence_takes_a_list_of_strings() {
        let stop = kobold_stop_sequence(&json!({ "stop_sequence": ["a", "b"] }))
            .unwrap()
            .expect("a non-empty list carries a stop");
        assert_eq!(stop, json!(["a", "b"]));
    }

    #[test]
    fn kobold_stop_sequence_refuses_a_non_string_entry() {
        let error = kobold_stop_sequence(&json!({ "stop_sequence": ["a", 2] })).unwrap_err();
        assert!(error.contains("a list of strings"), "{error}");
        let error = kobold_stop_sequence(&json!({ "stop_sequence": 5 })).unwrap_err();
        assert!(error.contains("a list of strings"), "{error}");
    }

    #[test]
    fn kobold_keep_stop_is_true_only_for_an_explicit_false() {
        assert!(kobold_keep_stop(&json!({ "trim_stop": false })).unwrap());
        assert!(!kobold_keep_stop(&json!({ "trim_stop": true })).unwrap());
        // Absent and null read as "not false" — the stop string is trimmed.
        assert!(!kobold_keep_stop(&json!({})).unwrap());
        assert!(!kobold_keep_stop(&json!({ "trim_stop": null })).unwrap());
        let error = kobold_keep_stop(&json!({ "trim_stop": 5 })).unwrap_err();
        assert!(error.contains("trim_stop"), "{error}");
    }

    #[test]
    fn the_session_id_reads_the_session_headers_then_the_body() {
        let request = json!({});
        let mut headers = HeaderMap::new();
        assert_eq!(session_id_from(&headers, &request, &[]), None);
        headers.insert("x-session-id", HeaderValue::from_static("   "));
        assert_eq!(
            session_id_from(&headers, &request, &[]),
            None,
            "a blank header names no session"
        );
        headers.insert("x-grok-conv-id", HeaderValue::from_static(" grok-1 "));
        assert_eq!(
            session_id_from(&headers, &request, &[]).as_deref(),
            Some("grok-1"),
            "the header value is stripped"
        );
        // tinyllb's order wins over the later headers.
        headers.insert("x-opencode-session", HeaderValue::from_static("first"));
        assert_eq!(
            session_id_from(&headers, &request, &[]).as_deref(),
            Some("first"),
            "the earlier header wins"
        );
        // The body's own field answers when no header does, verbatim.
        let headers = HeaderMap::new();
        let request = json!({ "session_id": " body-1 " });
        assert_eq!(
            session_id_from(&headers, &request, &[]).as_deref(),
            Some(" body-1 "),
            "the body's value is not stripped"
        );
        let request = json!({ "session_id": "" });
        assert_eq!(
            session_id_from(&headers, &request, &[]),
            None,
            "a blank body field names no session"
        );
        let request = json!({ "session_id": 7 });
        assert_eq!(
            session_id_from(&headers, &request, &[]),
            None,
            "a non-string body field names no session"
        );
    }

    /// handler.py:183: the configured extras are read first, and a built-in an extra repeats drops
    /// out of the order — the extra's header wins over the built-in it repeats.
    #[test]
    fn the_configured_session_headers_come_first_and_replace_their_builtins() {
        let extras: Vec<String> = ["x-flow", "x-session-id"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let mut headers = HeaderMap::new();
        // The extra names no session here; the built-in it repeats does — the extra's own value
        // would win, so give the repeated built-in a value the extra does not carry.
        headers.insert("x-session-id", HeaderValue::from_static("builtin"));
        headers.insert("x-flow", HeaderValue::from_static(" flow-1 "));
        assert_eq!(
            session_id_from(&headers, &json!({}), &extras).as_deref(),
            Some("flow-1"),
            "the earlier extra wins, stripped"
        );
        // With the extra's header blank, the order falls through to the built-ins — the repeated
        // one is gone from the list but its header is still read at its built-in position.
        headers.insert("x-flow", HeaderValue::from_static("  "));
        assert_eq!(
            session_id_from(&headers, &json!({}), &extras).as_deref(),
            Some("builtin"),
            "a blank extra falls through to the built-in list"
        );
        // An extra that is not a built-in is read before every built-in.
        headers.insert("x-opencode-session-id", HeaderValue::from_static("later"));
        headers.insert("x-flow", HeaderValue::from_static("first"));
        assert_eq!(
            session_id_from(&headers, &json!({}), &extras).as_deref(),
            Some("first"),
            "the extra precedes the built-in list"
        );
        // The body still answers when no header does, extras included.
        let headers = HeaderMap::new();
        assert_eq!(
            session_id_from(&headers, &json!({ "session_id": "b" }), &extras).as_deref(),
            Some("b")
        );
    }

    #[test]
    fn the_pin_session_reads_its_header() {
        let mut headers = HeaderMap::new();
        assert!(!pin_session_from(&headers));
        headers.insert("x-session-conversations", HeaderValue::from_static("0"));
        assert!(!pin_session_from(&headers));
        headers.insert("x-session-conversations", HeaderValue::from_static("1"));
        assert!(pin_session_from(&headers));
        headers.insert("x-session-conversations", HeaderValue::from_static(" 1 "));
        assert!(pin_session_from(&headers), "the value is stripped");
        headers.insert("x-session-conversations", HeaderValue::from_static("true"));
        assert!(!pin_session_from(&headers), "only the exact 1 pins");
    }

    #[test]
    fn the_client_request_id_is_stripped_and_capped() {
        let mut headers = HeaderMap::new();
        assert_eq!(client_request_id_from(&headers), None);
        headers.insert("x-client-request-id", HeaderValue::from_static("  "));
        assert_eq!(client_request_id_from(&headers), None);
        headers.insert("x-client-request-id", HeaderValue::from_static(" req-1 "));
        assert_eq!(client_request_id_from(&headers).as_deref(), Some("req-1"));
        let long = "x".repeat(300);
        headers.insert(
            "x-client-request-id",
            HeaderValue::try_from(long.as_str()).expect("a header value"),
        );
        assert_eq!(
            client_request_id_from(&headers).map(|id| id.len()),
            Some(256),
            "the id is kept to 256 characters"
        );
    }

    #[test]
    fn the_queue_full_is_a_429_with_the_rate_limit_shape() {
        let (status, error, retry) =
            server_failure_parts(&ServerFailure::QueueFull("full".into()), false);
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
        assert!(retry, "the queue refusals carry Retry-After");
        assert_eq!(error["message"], "full");
        assert_eq!(error["type"], "rate_limit_error");
        assert_eq!(error["code"], "rate_limit_exceeded");
        assert!(error["param"].is_null(), "Python's error body carries param");
    }

    #[test]
    fn the_queue_timeout_and_busy_and_paused_answer_their_statuses() {
        let (status, error, retry) =
            server_failure_parts(&ServerFailure::QueueTimeout("waited".into()), false);
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(retry);
        assert_eq!(error["type"], "server_error");
        assert_eq!(error["code"], "queue_timeout");

        let (status, error, retry) =
            server_failure_parts(&ServerFailure::ModelBusy("busy".into()), false);
        assert_eq!(status, StatusCode::CONFLICT);
        assert!(!retry);
        assert_eq!(error["type"], "model_busy");
        assert_eq!(error["message"], "busy");

        let (status, _error, retry) =
            server_failure_parts(&ServerFailure::ServerPaused("paused".into()), false);
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(retry, "the pause's refusal carries Retry-After");
    }

    #[test]
    fn the_engine_death_carries_the_restart_hint() {
        let (status, error, retry) =
            server_failure_parts(&ServerFailure::EngineDied("the engine died".into()), false);
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(!retry);
        assert_eq!(
            error["message"], "the engine died; the next request restarts it",
            "the hint applies while the server runs"
        );
        // EngineStartError and EngineSilent are engine deaths too (Python's subclasses).
        let (_status, error, _retry) =
            server_failure_parts(&ServerFailure::EngineSilent("the engine went silent".into()), false);
        assert_eq!(
            error["message"],
            "the engine went silent; the next request restarts it"
        );
        // While stopping, the death carries no hint (Python's `_died`).
        let (_status, error, _retry) =
            server_failure_parts(&ServerFailure::EngineDied("the engine died".into()), true);
        assert_eq!(error["message"], "the engine died");
    }

    #[test]
    fn the_lifecycle_answers_carry_their_retry_after() {
        let response = server_failure_response(&ServerFailure::QueueFull("f".into()), false);
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert!(
            response.headers().contains_key(header::RETRY_AFTER),
            "the 429 carries Retry-After"
        );
        let response = server_failure_response(&ServerFailure::ModelBusy("b".into()), false);
        assert_eq!(response.status(), StatusCode::CONFLICT);
        assert!(
            !response.headers().contains_key(header::RETRY_AFTER),
            "the 409 carries none"
        );
    }

    /// The 256 byte-alphabet tokens (so any text BPE-encodes byte-by-byte) plus `<|im_end|>` as a type-3
    /// CONTROL token (id 256). No merges: ordinary text is one id per byte-alphabet character, which keeps
    /// the expectations exact. vocab_size = 257.
    fn test_tokenizer() -> Tokenizer {
        use crate::tokenizer::byte_to_unicode;
        let mut tokens: Vec<String> = (0u32..256).map(|b| byte_to_unicode(b as u8).to_string()).collect();
        tokens.push("<|im_end|>".to_string());
        let mut types = vec![1u8; 256];
        types.push(3); // <|im_end|> is CONTROL
        let mut vocab: HashMap<String, u32> = HashMap::new();
        for (i, t) in tokens.iter().enumerate() {
            vocab.insert(t.clone(), i as u32);
        }
        Tokenizer::from_full(vocab, types, &[], "qwen35").expect("builds")
    }

    #[test]
    fn tokenize_encodes_content() {
        let tk = test_tokenizer();
        let value = tokenize_core(&tk, &json!({ "content": "ab" })).expect("ok");
        assert_eq!(value["tokens"], json!([97, 98])); // 'a' and 'b' are byte ids 97 and 98
    }

    #[test]
    fn tokenize_parse_special_defaults_true_so_a_control_token_is_one_id() {
        let tk = test_tokenizer();
        let value = tokenize_core(&tk, &json!({ "content": "<|im_end|>" })).expect("ok");
        assert_eq!(value["tokens"], json!([256]));
    }

    #[test]
    fn tokenize_parse_special_false_reads_a_control_token_as_text() {
        let tk = test_tokenizer();
        // With parse_special false, <|im_end|> is ordinary text: < | i m _ e n d | > as byte-alphabet ids,
        // never the single control id 256.
        let value = tokenize_core(&tk, &json!({ "content": "<|im_end|>", "parse_special": false })).expect("ok");
        assert_ne!(value["tokens"], json!([256]));
    }

    #[test]
    fn tokenize_needs_a_string_content() {
        let tk = test_tokenizer();
        let (status, message) = tokenize_core(&tk, &json!({ "content": 5 })).unwrap_err();
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(message, "content: a string");
    }

    #[test]
    fn tokenize_missing_content_is_a_string_error() {
        let tk = test_tokenizer();
        let (status, message) = tokenize_core(&tk, &json!({})).unwrap_err();
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(message, "content: a string");
    }

    #[test]
    fn tokenize_rejects_a_non_bool_parse_special() {
        let tk = test_tokenizer();
        let (status, message) =
            tokenize_core(&tk, &json!({ "content": "a", "parse_special": "yes" })).unwrap_err();
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(message, "parse_special: true or false");
    }

    #[test]
    fn detokenize_decodes_ids() {
        let tk = test_tokenizer();
        let value = detokenize_core(&tk, &json!({ "tokens": [97, 98] })).expect("ok");
        assert_eq!(value["content"], json!("ab"));
    }

    #[test]
    fn detokenize_needs_a_list_of_ids() {
        let tk = test_tokenizer();
        let (status, message) = detokenize_core(&tk, &json!({ "tokens": "ab" })).unwrap_err();
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(message, "tokens: a list of token ids");
    }

    #[test]
    fn detokenize_rejects_a_bool_id() {
        let tk = test_tokenizer();
        let (status, message) = detokenize_core(&tk, &json!({ "tokens": [true] })).unwrap_err();
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(message, "tokens: a list of token ids");
    }

    #[test]
    fn detokenize_rejects_a_negative_id() {
        let tk = test_tokenizer();
        let (status, message) = detokenize_core(&tk, &json!({ "tokens": [-1] })).unwrap_err();
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(message, "tokens: a list of token ids");
    }

    #[test]
    fn detokenize_rejects_an_out_of_vocabulary_id() {
        let tk = test_tokenizer(); // vocab_size = 257
        let (status, message) = detokenize_core(&tk, &json!({ "tokens": [300] })).unwrap_err();
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(message, "tokens: an id outside the model's vocabulary");
    }

    #[test]
    fn tokencount_counts_a_prompt() {
        let tk = test_tokenizer();
        let value = tokencount_core(&tk, &json!({ "prompt": "ab" })).expect("ok");
        // 'a' and 'b' are byte-alphabet tokens, one id each, so the count is two.
        assert_eq!(value["results"][0]["value"], json!(2));
    }

    #[test]
    fn tokencount_of_an_empty_prompt_is_zero() {
        let tk = test_tokenizer();
        let value = tokencount_core(&tk, &json!({ "prompt": "" })).expect("ok");
        assert_eq!(value["results"][0]["value"], json!(0));
    }

    #[test]
    fn tokencount_needs_a_string_prompt() {
        let tk = test_tokenizer();
        let (status, message) = tokencount_core(&tk, &json!({ "prompt": 5 })).unwrap_err();
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(message, "prompt: a string");
    }

    #[test]
    fn tokencount_missing_prompt_is_a_string_error() {
        let tk = test_tokenizer();
        let (status, message) = tokencount_core(&tk, &json!({})).unwrap_err();
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(message, "prompt: a string");
    }
}

mod sampling_tests {
    use super::super::*;
    use serde_json::json;

    fn f(value: &Value) -> f64 {
        value.as_f64().unwrap_or_else(|| panic!("expected a number, got {value}"))
    }

    #[test]
    fn the_standard_raw_keys_reach_the_engine() {
        let req = json!({ "temperature": 0.7, "top_p": 0.9, "top_k": 40, "seed": 7 });
        let s = sampling_from_raw(&req, false, true).expect("a plain sampling dict is accepted");
        assert_eq!(s["temperature"], json!(0.7));
        assert_eq!(s["top_p"], json!(0.9));
        assert_eq!(s["top_k"], json!(40));
        assert_eq!(s["seed"], json!(7));
    }

    #[test]
    fn an_absent_or_null_key_reads_as_absent() {
        let req = json!({ "temperature": null, "top_p": 0.9 });
        let s = sampling_from_raw(&req, false, true).expect("ok");
        assert!(s.get("temperature").is_none(), "a null temperature reads as absent");
        assert_eq!(s["top_p"], json!(0.9));
    }

    #[test]
    fn the_kobold_aliases_map_onto_the_engine_names() {
        let req = json!({ "rep_pen": 1.1, "rep_pen_range": 512, "sampler_seed": 7 });
        let s = sampling_from_raw(&req, true, true).expect("ok");
        assert_eq!(s["repetition_penalty"], json!(1.1));
        assert_eq!(s["penalty_last_n"], json!(512));
        assert_eq!(s["seed"], json!(7));
    }

    #[test]
    fn a_repetition_range_of_zero_is_the_whole_window() {
        let req = json!({ "rep_pen": 1.1, "rep_pen_range": 0 });
        let s = sampling_from_raw(&req, true, true).expect("ok");
        assert_eq!(s["penalty_last_n"], json!(PENALTY_WINDOW_MAX));
    }

    #[test]
    fn a_zero_range_over_a_rep_pen_of_one_is_not_promoted() {
        // A rep_pen of 1.0 repeats nothing, so the zero range stays a zero window rather than the max.
        let req = json!({ "rep_pen": 1.0, "rep_pen_range": 0 });
        let s = sampling_from_raw(&req, true, true).expect("ok");
        assert_eq!(s["penalty_last_n"], json!(0));
    }

    #[test]
    fn a_bool_range_is_not_a_zero_range() {
        // rep_pen_range false is a bool, not the number zero: it rides through as penalty_last_n and
        // checked_sampling refuses a bool there.
        let req = json!({ "rep_pen": 1.1, "rep_pen_range": false });
        assert!(sampling_from_raw(&req, true, true).is_err(), "a bool penalty_last_n is refused");
    }

    #[test]
    fn a_dynatemp_range_expands_around_the_temperature() {
        let req = json!({ "temperature": 0.7, "dynatemp_range": 0.3 });
        let s = sampling_from_raw(&req, true, true).expect("ok");
        assert!((f(&s["dynatemp_min"]) - 0.4).abs() < 1e-9);
        assert!((f(&s["dynatemp_max"]) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn a_dynatemp_range_keeps_a_zero_temperature_at_zero() {
        let req = json!({ "temperature": 0, "dynatemp_range": 0.2 });
        let s = sampling_from_raw(&req, true, true).expect("ok");
        assert_eq!(f(&s["dynatemp_min"]), 0.0);
        assert!((f(&s["dynatemp_max"]) - 0.2).abs() < 1e-9);
    }

    #[test]
    fn a_dynatemp_range_without_a_temperature_reads_it_as_one() {
        let req = json!({ "dynatemp_range": 0.3 });
        let s = sampling_from_raw(&req, true, true).expect("ok");
        assert!((f(&s["dynatemp_min"]) - 0.7).abs() < 1e-9);
        assert!((f(&s["dynatemp_max"]) - 1.3).abs() < 1e-9);
    }

    #[test]
    fn a_bad_temperature_is_refused_even_with_a_dynatemp_range() {
        for bad in [json!("hot"), json!({}), json!([1]), json!(true)] {
            let req = json!({ "temperature": bad, "dynatemp_range": 0.2 });
            assert!(
                sampling_from_raw(&req, true, true).is_err(),
                "temperature {bad} is refused"
            );
        }
    }

    #[test]
    fn a_dynatemp_min_above_the_max_is_refused() {
        let req = json!({ "dynatemp_min": 0.9, "dynatemp_max": 0.2 });
        let err = sampling_from_raw(&req, false, true).unwrap_err();
        assert_eq!(err, "dynatemp_min must not exceed dynatemp_max");
    }

    #[test]
    fn a_more_sampler_without_the_flag_is_refused() {
        let req = json!({ "top_a": 0.2 });
        let err = sampling_from_raw(&req, false, false).unwrap_err();
        assert_eq!(err, "top_a: start the server with --more-samplers on");
        // With the flag on, the sampler rides through.
        let s = sampling_from_raw(&req, false, true).expect("ok");
        assert_eq!(s["top_a"], json!(0.2));
    }

    #[test]
    fn the_default_sampler_order_is_accepted_either_way_rounded() {
        // Both field names read, and both the enum and the names order are the default.
        for field in ["samplers_order", "sampler_order"] {
            let req = json!({ field: [6, 0, 1, 3, 4, 2, 5] });
            assert!(sampling_from_raw(&req, true, true).is_ok(), "{field} enum order");
            let req = json!({ field: ["rep_pen", "top_k", "top_a", "tfs", "typical", "top_p", "temp"] });
            assert!(sampling_from_raw(&req, true, true).is_ok(), "{field} names order");
        }
    }

    #[test]
    fn another_sampler_order_is_refused() {
        let req = json!({ "sampler_order": [0, 6, 1, 3, 4, 2, 5] });
        let err = sampling_from_raw(&req, true, true).unwrap_err();
        assert!(err.contains("samplers_order"), "the refusal names samplers_order: {err}");
    }

    #[test]
    fn mirostat_above_zero_is_refused_and_zero_is_not() {
        for value in [1, 2, 3] {
            let req = json!({ "mirostat": value });
            assert!(sampling_from_raw(&req, true, true).is_err(), "mirostat {value} is refused");
        }
        let req = json!({ "mirostat": 0 });
        assert!(sampling_from_raw(&req, true, true).is_ok(), "mirostat 0 is not");
    }
}
