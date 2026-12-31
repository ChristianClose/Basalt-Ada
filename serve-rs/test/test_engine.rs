use super::*;
use tokio::process::Command;

fn fact(key: &str, value: &str) -> (String, String) {
    (key.to_string(), value.to_string())
}

#[test]
fn parse_line_classifies_info_facts() {
    assert_eq!(
        parse_line("INFO batch_slots=4 kv_room=123"),
        EngineLine::Info(vec![fact("batch_slots", "4"), fact("kv_room", "123")])
    );
}

#[test]
fn parse_line_reads_ready_with_and_without_the_stop_token() {
    assert_eq!(
        parse_line("READY 262144 stop"),
        EngineLine::Ready {
            context: 262144,
            can_stop: true
        }
    );
    assert_eq!(
        parse_line("READY 131072"),
        EngineLine::Ready {
            context: 131072,
            can_stop: false
        }
    );
}

#[test]
fn parse_line_reads_video_and_passes_other_lines_through() {
    assert_eq!(parse_line("VIDEO present"), EngineLine::Video("present".to_string()));
    assert_eq!(parse_line("T 42"), EngineLine::Other("T 42".to_string()));
}

#[tokio::test]
async fn wait_for_ready_collects_facts_then_reports_ready() {
    let (sender, mut receiver) = mpsc::channel::<EngineLine>(8);
    sender
        .send(EngineLine::Info(vec![fact("batch_slots", "4")]))
        .await
        .unwrap();
    sender.send(EngineLine::Video("present".to_string())).await.unwrap();
    sender
        .send(EngineLine::Ready {
            context: 262144,
            can_stop: true,
        })
        .await
        .unwrap();

    let (context, can_stop, info) = wait_for_ready(&mut receiver).await.unwrap();
    assert_eq!(context, 262144);
    assert!(can_stop);
    assert_eq!(info.get("batch_slots").map(String::as_str), Some("4"));
    assert_eq!(info.get("video").map(String::as_str), Some("present"));
}

#[tokio::test]
async fn wait_for_ready_rejects_a_zero_context() {
    let (sender, mut receiver) = mpsc::channel::<EngineLine>(8);
    sender
        .send(EngineLine::Ready {
            context: 0,
            can_stop: false,
        })
        .await
        .unwrap();
    assert!(wait_for_ready(&mut receiver).await.is_err());
}

#[tokio::test]
async fn wait_for_ready_fails_when_the_engine_exits_first() {
    let (sender, mut receiver) = mpsc::channel::<EngineLine>(8);
    sender.send(EngineLine::Eof).await.unwrap();
    assert!(wait_for_ready(&mut receiver).await.is_err());
}

// -- Review fixes: ending the engine from async code, and a shared run that outlives its engine --

/// A `sleep` child behind the same handle the production engine's `EngineChildProc` uses.
fn sleeper_proc() -> EngineChildProc {
    let child = Command::new("sleep")
        .arg("30")
        .spawn()
        .expect("spawn a sleep to stand in for the engine");
    EngineChildProc {
        child: Arc::new(Mutex::new(Some(child))),
    }
}

/// Waits (bounded) until the child has exited, locking it only for the instant of each poll so a
/// pending kill task can take the lock in between.
async fn child_exits(proc: &EngineChildProc) -> bool {
    for _ in 0..200 {
        if proc
            .child
            .lock()
            .await
            .as_mut()
            .expect("test child present")
            .try_wait()
            .expect("poll the child")
            .is_some()
        {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    false
}

/// The feeders end a wedged engine from async tasks. `terminate` used to `Handle::block_on`,
/// which panics inside a runtime ("cannot start a runtime from within a runtime").
#[tokio::test]
async fn terminating_the_child_from_an_async_task_does_not_panic() {
    let proc = sleeper_proc();
    proc.terminate();
    assert!(child_exits(&proc).await, "the child was ended");
}

/// A held child lock (a `wait` in flight) must not make `terminate` block or panic: the kill
/// lands as soon as the lock frees.
#[tokio::test]
async fn terminating_a_child_whose_lock_is_held_kills_it_once_free() {
    let proc = sleeper_proc();
    let held = proc.child.lock().await;
    proc.terminate(); // returns at once even though the lock is taken
    drop(held);
    assert!(child_exits(&proc).await, "the deferred kill landed");
}

/// A batched engine's shared run dies with the engine's stdout (its feeder exits on EOF and the
/// run is marked ended). After a restart the next request must get a fresh run with a live
/// feeder, not the dead one, whose queues would only ever hand back EOF.
#[tokio::test]
async fn a_batched_engine_builds_a_fresh_shared_run_after_its_feeder_ended() {
    let info = HashMap::from([("batch_slots".to_string(), "2".to_string())]);
    let (engine, sender) = engine_with(info).await;
    let first = engine.batch_run();
    assert!(
        Arc::ptr_eq(&first, &engine.batch_run()),
        "a live run is shared, not rebuilt"
    );

    sender.send(EngineLine::Eof).await.unwrap(); // the engine's stdout closes
    for _ in 0..200 {
        if first.state().lock().unwrap().ended {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(first.state().lock().unwrap().ended, "the feeder marked its run over");

    let fresh = engine.batch_run();
    assert!(!Arc::ptr_eq(&first, &fresh), "a dead run is replaced");
    assert!(!fresh.state().lock().unwrap().ended);
}

// -- The vision encoder's view of the engine (p4-engine-control's IO half) --

/// An `Engine` standing in for a real one: a `sleep` child to own the stdin/child handles and keep
/// `alive` true, and a channel the test feeds the encoder's replies through. The sender is handed
/// back so the test keeps the channel open while the encode reads it.
async fn engine_with(info: HashMap<String, String>) -> (Engine, mpsc::Sender<EngineLine>) {
    let mut child = Command::new("sleep")
        .arg("30")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .expect("spawn a sleep to stand in for the engine");
    let stdin = child.stdin.take().expect("the sleep's stdin");
    let (sender, receiver) = mpsc::channel::<EngineLine>(8);
    let batch = batch_from_info(&info);
    let engine = Engine {
        request_lock: Arc::new(Mutex::new(())),
        stdin: Arc::new(Mutex::new(Some(stdin))),
        stdout_rx: Arc::new(Mutex::new(Some(receiver))),
        child: Arc::new(Mutex::new(Some(child))),
        max_context: Arc::new(AtomicU64::new(0)),
        can_stop: Arc::new(AtomicBool::new(false)),
        info: Arc::new(std::sync::Mutex::new(info)),
        known_ctx: Arc::new(AtomicU64::new(0)),
        spawn: Arc::new(SpawnConfig {
            engine_bin: PathBuf::from("sleep"),
            args: Vec::new(),
            cwd: None,
            log: None,
            env: None,
        }),
        logs: Arc::new(crate::logbuf::LogBuffer::new()),
        sleep_lock: Arc::new(std::sync::Mutex::new(())),
        asleep: Arc::new(AtomicBool::new(false)),
        parked: Arc::new(std::sync::Mutex::new(None)),
        restore_s: Arc::new(AtomicU64::new(0.0f64.to_bits())),
        silent_note: Arc::new(std::sync::Mutex::new(None)),
        ended: Arc::new(AtomicBool::new(false)),
        unloaded: Arc::new(AtomicBool::new(false)),
        run_figs: Arc::new(std::sync::Mutex::new(RunFigures::default())),
        load_status: Arc::new(std::sync::Mutex::new(Map::new())),
        restart_retry_s: Arc::new(AtomicU64::new(RESTART_RETRY_S.to_bits())),
        gen: Arc::new(AtomicU64::new(1)),
        console: Arc::new(ConsoleLines::new()),
        slots: Arc::new(std::sync::Mutex::new(SlotState::new(batch, 1))),
        slots_cv: Arc::new(Condvar::new()),
        ctl: Arc::new(Ctl::new()),
        prompt_lock: Arc::new(std::sync::Mutex::new(())),
        slot_drafts: Arc::new(std::sync::Mutex::new(HashMap::new())),
        shared_run: Arc::new(std::sync::Mutex::new(None)),
        rt: Arc::new(tokio::runtime::Handle::current()),
    };
    (engine, sender)
}

/// The engine's stderr feed: every line the engine writes to stderr lands in the ring as `eng`,
/// and the pump ends when the pipe closes. Python's `err_pump` + `ProcessEngine.stderr_sink`.
#[tokio::test]
async fn the_engine_stderr_pump_feeds_the_ring_as_eng() {
    let logs = Arc::new(crate::logbuf::LogBuffer::new());
    let (mut writer, reader) = tokio::io::duplex(64);
    spawn_stderr_pump(reader, logs.clone());
    writer.write_all(b"loading weights\nready to decode\n").await.unwrap();
    drop(writer); // closing the pipe ends the pump
    let mut last = 0;
    for _ in 0..200 {
        last = logs.since(0, 10).1;
        if last == 2 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(last, 2);
    let (lines, _) = logs.since(0, 10);
    assert_eq!(lines[0].src, "eng");
    assert_eq!(lines[0].msg, "loading weights");
    assert_eq!(lines[1].msg, "ready to decode");
}

/// A line that is not valid UTF-8 must not kill the stderr pump: the bad line is recorded with
/// replacement characters — Python launches the engine with `errors="replace"`
/// (serve/engine/process.py's `popen(..., errors="replace")`) — and later lines still reach the
/// ring. Review item 17: `.lines()` returned `Err` on a non-UTF-8 line and the `Err(_) => break`
/// ended the pump for the rest of the engine's life, so one stray byte (a partial multi-byte
/// character, binary progress output) lost every stderr line after it.
#[tokio::test]
async fn a_line_of_invalid_utf8_does_not_kill_the_stderr_pump() {
    let logs = Arc::new(crate::logbuf::LogBuffer::new());
    let (mut writer, reader) = tokio::io::duplex(64);
    spawn_stderr_pump(reader, logs.clone());
    // A valid line, then a line with invalid UTF-8 bytes (0xFF and 0xFE are not valid UTF-8
    // start bytes), then another valid line. The pump must deliver all three.
    writer.write_all(b"before\n\xff\xfe bad\nafter\n").await.unwrap();
    drop(writer); // closing the pipe ends the pump
    let mut last = 0;
    for _ in 0..200 {
        last = logs.since(0, 10).1;
        if last == 3 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(last, 3, "the pump died on the invalid-UTF-8 line");
    let (lines, _) = logs.since(0, 10);
    assert_eq!(lines[0].msg, "before");
    assert!(
        lines[1].msg.contains('\u{fffd}'),
        "the bad line should be recorded with replacement characters, got {:?}",
        lines[1].msg
    );
    assert_eq!(lines[2].msg, "after", "the line after the bad one must survive");
}

/// The production engine seam: the facts the resident `Engine` states. `ServiceCore` reads them
/// through `EngineFacts` (Python's `getattr(engine, ...)` reads); `known_ctx` is `max_context`
/// (serve/engine/process.py sets `self.known_ctx = self.max_context`), and `batch`/`info` come
/// from the engine's start-up facts. An engine that states no `batch_slots` reports no slots.
#[tokio::test]
async fn the_engine_reports_its_facts_through_the_service_seam() {
    let stand_in = |max_context: u64, info: HashMap<String, String>| -> Engine {
        let mut child = Command::new("sleep")
            .arg("30")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .spawn()
            .expect("spawn a sleep to stand in for the engine");
        let stdin = child.stdin.take().expect("the sleep's stdin");
        let (_sender, receiver) = mpsc::channel::<EngineLine>(8);
        let batch = batch_from_info(&info);
        Engine {
            request_lock: Arc::new(Mutex::new(())),
            stdin: Arc::new(Mutex::new(Some(stdin))),
            stdout_rx: Arc::new(Mutex::new(Some(receiver))),
            child: Arc::new(Mutex::new(Some(child))),
            max_context: Arc::new(AtomicU64::new(max_context)),
            can_stop: Arc::new(AtomicBool::new(false)),
            info: Arc::new(std::sync::Mutex::new(info)),
            known_ctx: Arc::new(AtomicU64::new(max_context)),
            spawn: Arc::new(SpawnConfig {
                engine_bin: PathBuf::from("sleep"),
                args: Vec::new(),
                cwd: None,
                log: None,
                env: None,
            }),
            logs: Arc::new(crate::logbuf::LogBuffer::new()),
            sleep_lock: Arc::new(std::sync::Mutex::new(())),
            asleep: Arc::new(AtomicBool::new(false)),
            parked: Arc::new(std::sync::Mutex::new(None)),
            restore_s: Arc::new(AtomicU64::new(0.0f64.to_bits())),
            silent_note: Arc::new(std::sync::Mutex::new(None)),
            ended: Arc::new(AtomicBool::new(false)),
            unloaded: Arc::new(AtomicBool::new(false)),
            run_figs: Arc::new(std::sync::Mutex::new(RunFigures::default())),
            load_status: Arc::new(std::sync::Mutex::new(Map::new())),
            restart_retry_s: Arc::new(AtomicU64::new(RESTART_RETRY_S.to_bits())),
            gen: Arc::new(AtomicU64::new(1)),
            console: Arc::new(ConsoleLines::new()),
            slots: Arc::new(std::sync::Mutex::new(SlotState::new(batch, 1))),
            slots_cv: Arc::new(Condvar::new()),
            ctl: Arc::new(Ctl::new()),
            prompt_lock: Arc::new(std::sync::Mutex::new(())),
            slot_drafts: Arc::new(std::sync::Mutex::new(HashMap::new())),
            shared_run: Arc::new(std::sync::Mutex::new(None)),
            rt: Arc::new(tokio::runtime::Handle::current()),
        }
    };

    let engine = stand_in(
        4096,
        HashMap::from([
            ("batch_slots".to_string(), "4".to_string()),
            ("eos_ids".to_string(), "1,2,3".to_string()),
        ]),
    );
    let seam: &dyn EngineFacts = &engine;
    assert_eq!(seam.max_context(), 4096);
    assert_eq!(seam.known_ctx(), 4096); // process.py: known_ctx = max_context
    assert_eq!(seam.batch(), 4); // the batch_slots INFO fact
    let info = seam.info().expect("the engine always carries an info dict");
    assert_eq!(info.get("batch_slots").and_then(Value::as_str), Some("4"));
    assert_eq!(info.get("eos_ids").and_then(Value::as_str), Some("1,2,3"));

    let bare = stand_in(2048, HashMap::new());
    let seam: &dyn EngineFacts = &bare;
    assert_eq!(seam.max_context(), 2048);
    assert_eq!(seam.known_ctx(), 2048);
    assert_eq!(seam.batch(), 0);
    assert_eq!(seam.info().expect("an info dict").len(), 0);
}

/// The telemetry sampler's and the VRAM worker's threads are bare — they carry no tokio runtime
/// context. `alive` is the seam they reach through `loaded`, so it must answer from them: it
/// blocks on the runtime `start` captured, not on a worker it does not have. The bug this stands
/// against — `alive` calling `Handle::current()` on such a thread — panicked and poisoned the
/// service's core mutex, turning every later request into a 500.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn alive_answers_from_a_thread_that_carries_no_runtime() {
    let engine = engine_with(HashMap::new()).await.0;
    // A thread that is none of the runtime's workers — exactly the telemetry sampler's position.
    let probe = std::thread::spawn(move || EngineFacts::alive(&engine));
    assert_eq!(probe.join().expect("the probe thread returns"), Some(true));
}

/// The same crossing for the engine's control commands. The VRAM worker's thread is bare, and it
/// reaches `control_command` through `apply_vram`; `block_in_place` and `Handle::current()` both
/// panic off a runtime worker, which poisoned the service's core mutex and took every later
/// request with it. The engine answers the command, figures and all.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_control_command_answers_from_a_thread_that_carries_no_runtime() {
    let (engine, sender) = engine_with(HashMap::new()).await;
    // A solo engine reads its reply off the stdout channel directly, so the answer is queued here
    // for the worker to collect.
    sender
        .send(EngineLine::Other("VRAM vram_free_mib=4096".to_string()))
        .await
        .unwrap();
    let probe = std::thread::spawn(move || EngineFacts::vram(&engine, Some(2048)));
    let reply = probe
        .join()
        .expect("the worker thread returns rather than panicking")
        .expect("the engine answers the VRAM command");
    assert_eq!(
        reply.get("vram_free_mib").and_then(Value::as_i64),
        Some(4096)
    );
}

/// The same crossing for `pid`, which the sleep's RAM check and `held_mib` read from a thread the
/// server did not spawn as a runtime worker.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pid_answers_from_a_thread_that_carries_no_runtime() {
    let engine = engine_with(HashMap::new()).await.0;
    let probe = std::thread::spawn(move || EngineFacts::pid(&engine));
    assert!(
        probe.join().expect("the probe thread returns").is_some(),
        "a running engine has a pid"
    );
}

/// The same crossing for the generate bridge. `generate_blocking` reaches the engine's pipes
/// through `Handle::current()` of its own accord, so a bare thread has to carry the runtime's
/// context for those calls to resolve — entering it is what [`Engine::block_on_server`] does.
/// Without that, the bridge panics on the caller's thread instead of serving the tokens.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_generate_bridge_serves_tokens_from_a_thread_that_carries_no_runtime() {
    let double = engine_double();
    let engine = start(&double, &[], None, None, Arc::new(crate::logbuf::LogBuffer::new()), None)
        .await
        .expect("the engine double starts and reports READY");

    // The thread that is none of the runtime's workers, exactly the VRAM worker's position. The
    // pass is built inside it: `EnginePass`'s text variant carries a `&mut PromptText`, whose
    // boxed tokenizer is not `Send`, so the pass cannot cross the thread boundary itself.
    let probe = {
        let engine = engine.clone();
        std::thread::spawn(move || {
            let cancel = Arc::new(crate::engine_control::WakeEvent::new());
            let ids = [1u32, 2, 3];
            let mut pass = EnginePass {
                prompt: PassPrompt::Ids(&ids),
                cap: 8,
                sampling: None,
                cancel: &cancel,
                stop_soon: None,
                embeddings: None,
                session: None,
                stamps: None,
                pin_session: false,
            };
            let mut tokens: Vec<i64> = Vec::new();
            let mut emit = |item: SoloYield| -> SoloFlow {
                if let SoloYield::Token(token) = item {
                    tokens.push(token.id);
                }
                SoloFlow::Continue
            };
            let result = EngineFacts::generate(&engine, &mut pass, &mut emit);
            (result.is_ok(), tokens)
        })
    };
    let (served, tokens) = probe
        .join()
        .expect("the worker thread returns rather than panicking");
    assert!(served, "the generate bridge failed from a bare thread");
    assert_eq!(tokens, vec![65, 66], "the engine's tokens come out through the seam");

    engine.shutdown().await;
}

/// The reply loop over the engine's real channel: each `ENC OK` becomes the encoder's `OK` line,
/// in order. Driven by calling `encode_async` directly — the synchronous `encode_images` wraps it
/// in a `block_on` that needs a thread not driving the runtime (the blocking-thread test below).
#[tokio::test]
async fn the_engine_encoder_collects_the_answers() {
    let (engine, sender) = engine_with(HashMap::new()).await;
    sender
        .send(EngineLine::Other("ENC OK 3 2 2 5".to_string()))
        .await
        .unwrap();
    sender
        .send(EngineLine::Other("ENC OK 7 2 2 9".to_string()))
        .await
        .unwrap();
    let outcome = engine
        .encode_async(
            "ENC /tmp/a.img /tmp/a.part /tmp/b.img /tmp/b.part",
            2,
            "image",
            5.0,
        )
        .await;
    assert_eq!(
        outcome,
        EncodeOutcome::Replied(vec![
            "OK 3 2 2 5".to_string(),
            "OK 7 2 2 9".to_string()
        ])
    );
    let _ = engine.child.lock().await.as_mut().unwrap().start_kill();
}

#[tokio::test]
async fn the_engine_encoder_reports_the_refusal() {
    let (engine, sender) = engine_with(HashMap::new()).await;
    sender
        .send(EngineLine::Other("ENC ERR the image is corrupt".to_string()))
        .await
        .unwrap();
    let outcome = engine
        .encode_async("ENC /tmp/a.img /tmp/a.part", 1, "image", 5.0)
        .await;
    assert_eq!(
        outcome,
        EncodeOutcome::Refused(
            "the image could not be read: the image is corrupt".to_string()
        )
    );
    let _ = engine.child.lock().await.as_mut().unwrap().start_kill();
}

#[tokio::test]
async fn the_engine_hears_the_engine_end() {
    let (engine, sender) = engine_with(HashMap::new()).await;
    sender.send(EngineLine::Eof).await.unwrap();
    let outcome = engine
        .encode_async("ENC /tmp/a.img /tmp/a.part", 1, "image", 5.0)
        .await;
    assert_eq!(outcome, EncodeOutcome::Died("the engine ended".to_string()));
    let _ = engine.child.lock().await.as_mut().unwrap().start_kill();
}

#[tokio::test]
async fn the_gone_engine_is_not_running() {
    let (engine, _sender) = engine_with(HashMap::new()).await;
    {
        let mut guard = engine.child.lock().await;
        let child = guard.as_mut().unwrap();
        let _ = child.start_kill();
        let _ = child.wait().await; // reap, so "not running" is deterministic
    }
    let outcome = engine
        .encode_async("ENC /tmp/a.img /tmp/a.part", 1, "image", 5.0)
        .await;
    assert_eq!(
        outcome,
        EncodeOutcome::Died("the engine is not running".to_string())
    );
}

/// A silent engine is retired: the wait times out, the child is ended, and the encode reports the
/// engine did not answer. A short timeout keeps the test quick.
#[tokio::test]
async fn the_silent_engine_is_retired() {
    let (engine, _sender) = engine_with(HashMap::new()).await;
    let outcome = engine
        .encode_async("ENC /tmp/a.img /tmp/a.part", 1, "image", 0.3)
        .await;
    assert_eq!(
        outcome,
        EncodeOutcome::Died("the engine did not answer the image command".to_string())
    );
}

/// The production path: the synchronous `encode_images` drives its `block_on` from a blocking
/// thread, which is where the service pipeline will run `Vision` — a `block_on` on a runtime
/// worker would panic with "cannot start a runtime from within a runtime".
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_engine_encoder_over_a_blocking_thread() {
    let (engine, sender) = engine_with(HashMap::new()).await;
    sender
        .send(EngineLine::Other("ENC OK 3 2 2 5".to_string()))
        .await
        .unwrap();
    let jobs = vec![(PathBuf::from("/tmp/a.img"), PathBuf::from("/tmp/a.part"))];
    let mut encoder = engine.clone();
    let lines = tokio::task::spawn_blocking(move || encoder.encode_images(&jobs, false))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(lines, vec!["OK 3 2 2 5".to_string()]);
    let _ = engine.child.lock().await.as_mut().unwrap().start_kill();
}

/// The video path end to end: the `ENCV` command, its single `ENC OK` reply, and the pop that turns
/// the one reply into the answer line. Driven from a blocking thread, as the service pipeline will.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_engine_video_encoder_returns_its_one_answer() {
    let (engine, sender) = engine_with(HashMap::new()).await;
    sender
        .send(EngineLine::Other("ENC OK 3 3 2 12".to_string()))
        .await
        .unwrap();
    let video = PathBuf::from("/tmp/a.mp4");
    let out = PathBuf::from("/tmp/a.part");
    let mut encoder = engine.clone();
    let line = tokio::task::spawn_blocking(move || encoder.encode_video(&video, &out, ""))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(line, "OK 3 3 2 12".to_string());
    let _ = engine.child.lock().await.as_mut().unwrap().start_kill();
}

#[tokio::test]
async fn the_engine_reports_its_media_and_video_capabilities() {
    let mut info = HashMap::new();
    info.insert("media_cache".to_string(), "1".to_string());
    info.insert("video".to_string(), "present".to_string());
    let (engine, _sender) = engine_with(info).await;
    assert!(engine.registers_media());
    assert_eq!(engine.video_state().as_deref(), Some("present"));
    // A missing media_cache does not register, and a missing video line is None.
    let (bare, _bare_sender) = engine_with(HashMap::new()).await;
    assert!(!bare.registers_media());
    assert_eq!(bare.video_state(), None);
    let _ = engine.child.lock().await.as_mut().unwrap().start_kill();
    let _ = bare.child.lock().await.as_mut().unwrap().start_kill();
}

/// The production `Engine` serves a completion through the `EngineFacts::generate` seam: a real
/// child process — a python3 double that speaks the start-up handshake and the GEN reply protocol —
/// is driven through `generate`, and the tokens it replies with come out as `SoloYield::Token`s.
/// This is what the scripted doubles (ReplayEngine, RawReplayEngine) never proved: the PRODUCTION
/// engine over a real process, not a recorded script. It runs on a runtime worker — the shape the
/// service pipeline uses — where `block_in_place` inside `generate` carries the blocking bridge
/// while the lifetime reader and the per-request feeder drive the engine on the other workers.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_production_engine_serves_tokens_through_the_generate_bridge() {
    let double = engine_double();
    let engine = start(&double, &[], None, None, Arc::new(crate::logbuf::LogBuffer::new()), None)
        .await
        .expect("the engine double starts and reports READY");

    // An ids prompt: the double answers the GEN it reads with two tokens and a DONE.
    let cancel = Arc::new(crate::engine_control::WakeEvent::new());
    let ids = [1u32, 2, 3];
    let mut pass = EnginePass {
        prompt: PassPrompt::Ids(&ids),
        cap: 8,
        sampling: None,
        cancel: &cancel,
        stop_soon: None,
        embeddings: None,
        session: None,
        stamps: None,
        pin_session: false,
    };

    let mut tokens: Vec<i64> = Vec::new();
    let mut emit = |item: SoloYield| -> SoloFlow {
        if let SoloYield::Token(token) = item {
            tokens.push(token.id);
        }
        SoloFlow::Continue
    };

    // The trait method, not the inherent `Engine::generate(payload)` (the async request path's).
    let result = EngineFacts::generate(&engine, &mut pass, &mut emit);
    assert!(result.is_ok(), "the generate bridge failed: {result:?}");
    assert_eq!(tokens, vec![65, 66], "the engine's tokens come out through the seam");

    engine.shutdown().await;
}

/// The batched path's DoD: the production `Engine` over a batch-capable python3 double serves
/// `REQUESTS` concurrent requests through the `EngineFacts::generate` seam. Every request is
/// admitted to a batch slot; every slot is held while the others are admitted and released when
/// its request ends; every request's tokens come back to its own request; and the run's window
/// figures fill from the double's `BT` lines. This is what the replay doubles (all
/// `batch_slots=0`) never proved: the batched path over a real process, driven concurrently.
///
/// The double reports `batch_slots=REQUESTS` and `continuous=1` — a continuous-batching engine,
/// so no request ever falls back to a solo `GEN` and every request takes a slot — and it gates
/// its first batch window until every slot holds a request. The gate is what makes the test
/// exact: the windows prove all `REQUESTS` ran at once, and since a request resets the run
/// figures at its start, the gate guarantees every reset preceded the first counted window —
/// the window totals below are exact, not racy.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn the_production_engine_batches_concurrent_requests_through_the_generate_bridge() {
    // The concurrent requests and the batch slots: the smallest shape that proves real
    // batching — every request holds a slot while the others are admitted. The runtime gets
    // eight workers: each request's blocking bridge carries one worker (block_in_place), while
    // the lifetime reader, the slot watcher and this test need workers of their own.
    const REQUESTS: usize = 3;
    // The answer cap each request asks for — the BGEN `left` the double serves.
    const CAP: i64 = 8;
    // The engine's stop token: the double ends every reply with it, and the test expects it
    // back as the request's last token.
    const STOP_TOKEN: i64 = 257;
    // Request i's prompt ids are [MARKER + i, MARKER + i + 1]. The double's reply is a
    // deterministic function of the prompt's first id — [REPLY_BASE * m + 1, REPLY_BASE * m +
    // 2, STOP_TOKEN] — so the requests' tokens are tellable apart and provably each its own.
    const MARKER: u32 = 1;
    const REPLY_BASE: i64 = 100;
    // The batch windows each request's slot serves after its admission: the reply is three
    // tokens — one at the admission, the other two as one-token windows.
    const WINDOWS_PER_REQUEST: i64 = 2;
    const WINDOW_TOKENS: i64 = 1;
    // How long the slot watcher waits for every slot to be busy at once, and its polling pace.
    const ALL_BUSY_TIMEOUT: Duration = Duration::from_secs(10);
    const ALL_BUSY_POLL: Duration = Duration::from_millis(5);

    let (double, log_path) = batch_double(REQUESTS, REPLY_BASE, STOP_TOKEN);
    let engine = start(&double, &[], None, None, Arc::new(crate::logbuf::LogBuffer::new()), None)
        .await
        .expect("the batch-capable engine double starts and reports READY");
    assert_eq!(
        engine.batch(),
        REQUESTS,
        "the engine took the batch slots the double reported"
    );

    // The slot watcher observes the held SlotState while the requests run: every slot busy at
    // once is the batch holding them together.
    let slots = Arc::clone(&engine.slots);
    let watcher = tokio::spawn(async move {
        let deadline = tokio::time::Instant::now() + ALL_BUSY_TIMEOUT;
        while tokio::time::Instant::now() < deadline {
            let busy = slots
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .busy
                .iter()
                .filter(|&&held| held)
                .count();
            if busy == REQUESTS {
                return true;
            }
            tokio::time::sleep(ALL_BUSY_POLL).await;
        }
        false
    });

    // The concurrent requests: each drives the generate seam on its own runtime worker and
    // collects its own tokens.
    let mut handles = Vec::new();
    for i in 0..REQUESTS {
        let engine = engine.clone();
        handles.push(tokio::spawn(async move {
            let cancel = Arc::new(crate::engine_control::WakeEvent::new());
            let ids = [MARKER + i as u32, MARKER + i as u32 + 1];
            let mut pass = EnginePass {
                prompt: PassPrompt::Ids(&ids),
                cap: CAP,
                sampling: None,
                cancel: &cancel,
                stop_soon: None,
                embeddings: None,
                session: None,
                stamps: None,
                pin_session: false,
            };
            let mut tokens: Vec<i64> = Vec::new();
            let mut emit = |item: SoloYield| -> SoloFlow {
                if let SoloYield::Token(token) = item {
                    tokens.push(token.id);
                }
                SoloFlow::Continue
            };
            let result = EngineFacts::generate(&engine, &mut pass, &mut emit);
            (result, tokens)
        }));
    }

    // Every request's tokens come back to its own request — the batch routed them per-request.
    for (i, handle) in handles.into_iter().enumerate() {
        let (result, tokens) = handle.await.expect("the request task does not panic");
        assert!(result.is_ok(), "request {i} failed: {result:?}");
        let base = (MARKER + i as u32) as i64;
        assert_eq!(
            tokens,
            vec![base * REPLY_BASE + 1, base * REPLY_BASE + 2, STOP_TOKEN],
            "request {i}'s tokens come back through its own seam"
        );
    }
    assert!(
        watcher.await.expect("the slot watcher does not panic"),
        "every slot was busy at once: the batch held all {REQUESTS} requests together"
    );

    // The held SlotState reflects the run: every slot released when its request ended, and
    // every one keeps the conversation it served for the next turn. The batched run is shared
    // across the concurrent requests and persists.
    {
        let state = engine.slots.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        assert!(
            state.busy.iter().all(|&busy| !busy),
            "every slot was released when its request ended"
        );
        assert!(
            state.held.iter().all(|&held| held > 0),
            "every slot holds its conversation for the next turn"
        );
        assert!(
            state.used.iter().all(|&used| used > 0.0),
            "every slot recorded when it last ran"
        );
    }
    assert!(
        engine
            .shared_run
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_some(),
        "the batched run is shared across the concurrent requests"
    );

    // The window figures fill from the double's BT lines: every request's slot served
    // WINDOWS_PER_REQUEST one-token windows, and the double's gate guarantees every request
    // started — resetting the figures — before the first window counted, so the totals are
    // exact.
    let windows = REQUESTS as i64 * WINDOWS_PER_REQUEST;
    assert_eq!(
        EngineFacts::window_stats(&engine),
        Some((windows, windows * WINDOW_TOKENS)),
        "the BT windows filled the run figures"
    );

    // The double's log: every request was admitted to a slot, each admission while the slots
    // before it held requests (the holds overlapped), and the first batch window covered every
    // slot at once (the batch ran them together).
    let log = std::fs::read_to_string(&log_path).expect("the batch double wrote its log");
    let admitted: Vec<Vec<&str>> = log
        .lines()
        .filter(|line| line.starts_with("BGEN "))
        .map(|line| line.split(' ').collect())
        .collect();
    assert_eq!(
        admitted.len(),
        REQUESTS,
        "every request was admitted to a batch slot: {log}"
    );
    let holds: Vec<usize> = admitted
        .iter()
        .map(|fields| fields[3].parse().expect("the logged active count"))
        .collect();
    assert_eq!(
        holds,
        (0..REQUESTS).collect::<Vec<_>>(),
        "each request was admitted while the slots before it held requests: {log}"
    );
    let first_window: Option<std::collections::HashSet<usize>> = log
        .lines()
        .find(|line| line.starts_with("WINDOW "))
        .map(|line| {
            line.split(' ')
                .skip(1)
                .map(|slot| slot.parse().expect("the logged slot"))
                .collect()
        });
    assert_eq!(
        first_window,
        Some((0..REQUESTS).collect::<std::collections::HashSet<_>>()),
        "the first batch window covered every slot at once: {log}"
    );

    engine.shutdown().await;
}

/// A batch-capable python3 engine double: it reports `batch_slots=REQUESTS` and
/// `continuous=1` at start-up, holds every `PROMPTI` prompt, and serves each `BGEN` admission
/// inside a slot — one `T` token plus the admission's `DONE`, then `BADM` (the slot continues),
/// then the rest of the reply as batch windows: `BT` lines interleaved across every occupied
/// slot, one token each, ending with the stop token and the slot's `BDONE`. It is the exact
/// line protocol `generate_batched` sends and expects, mirrored from the `FAKE_BATCH` engine in
/// `serve/tests/test_parallel.py`.
///
/// The double gates its first window until every slot holds a request, so the windows prove the
/// batch ran all `REQUESTS` at once. It logs to a per-call file: one
/// `BGEN <slot> <prompt tokens> <slots active>` line per admission (the active count when the
/// admission ran — how the test proves the holds overlapped) and one `WINDOW <slots>` line per
/// batch window. Like `control_double`, the name is unique per call: tests run in parallel, and
/// a reused name can hit ETXTBSY while a child of a previous run still holds it.
fn batch_double(requests: usize, reply_base: i64, stop_token: i64) -> (PathBuf, PathBuf) {
    static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let count = COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let stem = format!("basalt_batch_double_{}_{count}", std::process::id());
    let path = std::env::temp_dir().join(format!("{stem}.py"));
    let log_path = std::env::temp_dir().join(format!("{stem}.log"));
    // The script's dict literals double their braces: the script is a format! template.
    let script = format!(
        r#"#!/usr/bin/env python3
# A batch-capable engine double for the batched path's DoD test. It reports
# batch_slots=SLOTS and continuous=1 at start-up, holds every PROMPTI prompt, and serves each
# BGEN admission inside a slot: one T token plus the admission's DONE, then BADM (the slot
# continues), then the rest of the reply as batch windows -- BT lines interleaved across every
# occupied slot, one token each, ending with the stop token and the slot's BDONE.
#
# The GATE: the first window waits until every slot holds a request, so the windows prove the
# batch ran all SLOTS requests at once -- and that every request had started (and reset the run
# figures) before any window counted.
#
# It logs one "BGEN <slot> <prompt tokens> <slots active>" line per admission (the active count
# when the admission ran) and one "WINDOW <slots>" line per batch window, to LOG_PATH.
import os
import queue
import sys
import threading
import time

SLOTS = {slots}
STEP = 0.02
GATE_S = 5.0
STOP = {stop}
REPLY_BASE = {reply_base}
LOG_PATH = "{log}"

lines = queue.Queue()
prompts = {{}}
held_slot = {{}}
active = {{}}
gate_until = 0.0
lock = threading.Lock()
log = open(LOG_PATH, "w")


def note(text):
    with lock:
        log.write(text + "\n")
        log.flush()


def emit(*words):
    with lock:
        print(" ".join(str(w) for w in words), flush=True)


def reader():
    hseq = 0
    for raw in sys.stdin:
        line = raw.strip()
        if line.startswith("PROMPTI"):
            parts = line.split()
            ids = [int(x) for x in parts[1].split(",") if x] if len(parts) > 1 else []
            hseq += 1
            with lock:
                prompts[hseq] = ids
            emit("PROMPT", hseq, len(ids))
        elif line:
            lines.put(line)
    lines.put(None)


def reply(ids):
    # A deterministic function of the prompt: marker m answers with
    # [REPLY_BASE * m + 1, REPLY_BASE * m + 2, STOP] -- the test tells the requests apart by it.
    base = ids[0] if ids else 0
    return [REPLY_BASE * base + 1, REPLY_BASE * base + 2, STOP]


def window():
    note("WINDOW " + " ".join(str(b) for b in sorted(active)))
    for b in sorted(active):
        toks, produced, max_new = active[b][0], active[b][1], active[b][2]
        t = toks.pop(0) if toks else STOP
        produced += 1
        emit("BT", b, t)
        if t == STOP or produced >= max_new:
            fin = "stop" if t == STOP else "length"
            emit("BDONE", b, produced, fin, "1.0")
            held_slot[b] = active[b][3] + active[b][4][: produced - 1]
            del active[b]
        else:
            active[b][1] = produced


threading.Thread(target=reader, daemon=True).start()
emit("INFO", "batch_slots=%d" % SLOTS, "continuous=1")
emit("READY", "4096", "stop")

while True:
    try:
        line = lines.get(timeout=STEP if active else None)
    except queue.Empty:
        line = ""
    if line is None or line == "QUIT":
        break
    if not line:
        if active:
            if len(active) < SLOTS and time.monotonic() < gate_until:
                continue
            window()
        continue
    if line.startswith("BGEN "):
        f = line.split()
        slot = int(f[1])
        max_new = int(f[2])
        ids = prompts.get(int(f[-1][1:]), [])
        toks = reply(ids)
        note("BGEN %d %d %d" % (slot, len(ids), len(active)))
        if not active:
            gate_until = time.monotonic() + GATE_S
        emit("T", toks[0])
        emit("DONE", 1, len(ids), "0.0", "1.0", "length", 0, 0, 0)
        active[slot] = [toks[1:], 1, max_new, ids, toks]
        emit("BADM", slot, 1)
    elif line.startswith("PMATCH "):
        h = line.split()[1]
        emit(
            "PMATCH",
            h,
            " ".join("0:%d" % len(held_slot.get(b, [])) for b in range(SLOTS)),
        )
    elif line.startswith("BSTOP "):
        b = int(line.split()[1])
        if b in active:
            active[b][2] = 0
    elif line.startswith("PFREE "):
        with lock:
            prompts.pop(int(line.split()[1]), None)
    elif line.startswith("BYIELD") or line in ("STOP", "STATS"):
        pass
    else:
        emit("ERR", "unknown", line[:20])

sys.stdout.flush()
os._exit(0)
"#,
        slots = requests,
        stop = stop_token,
        reply_base = reply_base,
        log = log_path.display(),
    );
    std::fs::write(&path, script).expect("writes the batch-capable engine double");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
            .expect("makes the batch double executable");
    }
    (path, log_path)
}

/// A python3 engine double written to a temp executable: it reports the start-up handshake (an INFO
/// fact, then READY with a context and the stop token), reads the one request line the service
/// writes, then streams two tokens and a DONE — the exact line shapes `SoloRun::feed` parses. It is
/// python3 rather than a shell script because `sh`'s `printf` block-buffers into a pipe, while
/// python3 with `flush=True` pushes every line to the reader as it is written.
fn engine_double() -> std::path::PathBuf {
    let path = std::env::temp_dir().join("basalt_generate_bridge_double.py");
    std::fs::write(
        &path,
        "#!/usr/bin/env python3\n\
             import sys\n\
             print(\"INFO batch_slots=0\", flush=True)\n\
             print(\"READY 4096 stop\", flush=True)\n\
             sys.stdin.readline()\n\
             print(\"T 65\", flush=True)\n\
             print(\"T 66\", flush=True)\n\
             print(\"DONE 2 140 1.0 1.0 length 0 0 99\", flush=True)\n",
    )
    .expect("writes the engine double");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
            .expect("makes the engine double executable");
    }
    path
}

/// A python3 engine double that speaks the start-up handshake and then answers the control
/// commands the production engine's control seams send: TRIM/VRAM reply with their figures,
/// SLEEP/WAKE with the VRAM family's reply shape, TRACE with a dump path, CACHE CLEAR with the
/// emptied-cache figures, and it loops so several commands can be driven in one test. It
/// initialises CUDA best-effort at start-up: a child that called `cuInit` is checkpointable, so
/// the sleep/wake seam can drive the real driver over it (a machine without libcuda keeps the
/// double alive and its sleep degrades, exactly as Python's does). As with `engine_double`,
/// python3 with `flush=True` pushes every line to the reader as it is written.
fn control_double() -> std::path::PathBuf {
    // A unique file per call: tests run in parallel, and rewriting a script another test is
    // exec'ing fails with ETXTBSY ("Text file busy", os error 26); the process id keeps the
    // name unique across runs too, so a child of a previous run still holding the old file
    // cannot make this run's exec of the reused name fail the same way.
    static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let count = COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let path = std::env::temp_dir()
        .join(format!("basalt_control_double_{}_{count}.py", std::process::id()));
    std::fs::write(
        &path,
        r#"#!/usr/bin/env python3
import ctypes
import sys
# Best-effort CUDA init: the sleep/wake seam checkpoints this process with the real driver, and a
# child that never called cuInit reads CUDA_ERROR_NOT_INITIALIZED. A machine without libcuda keeps
# the double alive; its sleep degrades, exactly as Python's does.
try:
    _cuda = ctypes.CDLL("libcuda.so.1")
    _cuda.cuInit(0)
except (OSError, AttributeError):
    pass
print("INFO batch_slots=0", flush=True)
print("READY 4096 stop", flush=True)
while True:
    line = sys.stdin.readline()
    if not line:
        break
    line = line.strip()
    if line.startswith("TRIM"):
        print("TRIM before_mib=1024 after_mib=2048", flush=True)
    elif line.startswith("VRAM"):
        print("VRAM expert_slots=8 vram_free_mib=512", flush=True)
    elif line in ("SLEEP", "WAKE"):
        # Python's `_vram_command("SLEEP"/"WAKE")` reads the VRAM family's reply shape.
        print("VRAM expert_slots=8 vram_free_mib=512", flush=True)
    elif line == "TRACE":
        print("TRACE path=/tmp/basalt-trace.bin", flush=True)
    elif line == "CACHE CLEAR":
        print("CACHE conversations=3 ram_mib=64 disk_conversations=0 disk_mib=0", flush=True)
    elif line == "QUIT":
        break
"#,
    )
    .expect("writes the control double");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
            .expect("makes the control double executable");
    }
    path
}

/// A python3 engine double that ignores every command — QUIT included — and survives its
/// stdin's EOF: only SIGTERM ends it. The terminate rung's real-process counterpart (Python's
/// `test_close_terminates_before_it_kills`: an engine that ignores QUIT is terminated first;
/// kill is the last resort).
fn stubborn_double() -> std::path::PathBuf {
    // A unique file per call: tests run in parallel, and rewriting a script another test is
    // exec'ing fails with ETXTBSY ("Text file busy", os error 26); the process id keeps the
    // name unique across runs too, so a child of a previous run still holding the old file
    // cannot make this run's exec of the reused name fail the same way.
    static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let count = COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let path = std::env::temp_dir()
        .join(format!("basalt_stubborn_double_{}_{count}.py", std::process::id()));
    std::fs::write(
        &path,
        r#"#!/usr/bin/env python3
import sys
import time
print("INFO batch_slots=0", flush=True)
print("READY 4096 stop", flush=True)
while True:
    line = sys.stdin.readline()
    if not line:
        # QUIT's stdin close reads EOF here: keep running — only SIGTERM ends this double.
        time.sleep(0.05)
        continue
    # Every command is ignored, QUIT included: this double is the terminate rung's subject.
"#,
    )
    .expect("writes the stubborn double");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
            .expect("makes the stubborn double executable");
    }
    path
}

/// The production `Engine` answers its control commands over a real process: the TRIM/VRAM/TRACE/
/// CACHE CLEAR seams send their command over the engine's stdin and read the engine's reply back,
/// parsed into the figures Python's `_vram_command`/`trace`/`clear_cache` return. This is the
/// control half of the EngineControl port over the PRODUCTION engine (the `ControlEngine` double
/// only proved the service layer's contract), driven on a runtime worker where each seam's
/// `block_in_place` carries its blocking exchange. The liveness facts (`alive`/`pid`/`held_mib`)
/// read the child and its `/proc` status the same way.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_production_engine_answers_control_commands_over_its_command_channel() {
    let double = control_double();
    let engine = start(&double, &[], None, None, Arc::new(crate::logbuf::LogBuffer::new()), None)
        .await
        .expect("the engine double starts and reports READY");

    // The liveness facts: the engine is alive while its process runs, reports its PID, and the
    // RAM its process holds reads from its /proc status.
    assert_eq!(EngineFacts::alive(&engine), Some(true), "the running engine is alive");
    assert!(EngineFacts::pid(&engine).is_some(), "the engine reports its PID");
    assert!(
        EngineFacts::held_mib(&engine).is_some(),
        "the engine's held RAM reads from /proc"
    );

    // Each control command goes out over stdin and its reply comes back parsed.
    assert!(EngineFacts::supports_trim(&engine));
    assert!(EngineFacts::supports_trace(&engine));
    assert!(EngineFacts::supports_clear_cache(&engine));
    assert!(EngineFacts::supports_vram(&engine));

    let trim = EngineFacts::trim(&engine).expect("TRIM is answered");
    assert_eq!(trim.get("before_mib"), Some(&Value::from(1024i64)));
    assert_eq!(trim.get("after_mib"), Some(&Value::from(2048i64)));

    let vram = EngineFacts::vram(&engine, Some(512)).expect("VRAM is answered");
    assert_eq!(vram.get("expert_slots"), Some(&Value::from(8i64)));
    assert_eq!(vram.get("vram_free_mib"), Some(&Value::from(512i64)));

    let trace = EngineFacts::trace(&engine).expect("TRACE is answered");
    assert_eq!(
        trace.get("path"),
        Some(&Value::String("/tmp/basalt-trace.bin".to_string()))
    );

    let cache = EngineFacts::clear_cache(&engine).expect("CACHE CLEAR is answered");
    assert_eq!(cache.get("conversations"), Some(&Value::from(3i64)));
    assert_eq!(cache.get("ram_mib"), Some(&Value::from(64i64)));

    engine.shutdown().await;
}

/// The production `Engine` sleeps and wakes over a real process: SLEEP sends its command and the
/// driver checkpoints the child (its GPU state to host memory, the VRAM released), WAKE restores
/// the state and the command refills the caches — with the refusal paths Python's `sleep`/`wake`
/// define: a refused RAM check wakes the engine back, a blocked wake leaves it asleep, and a wake
/// whose state cannot come back ends the engine with its death note. This drives the real
/// `suspend` driver over the real child — the double initialised CUDA, so the driver can move its
/// state — on a runtime worker where each seam's `block_in_place` carries its blocking exchange.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_production_engine_sleeps_and_wakes_over_its_command_channel() {
    let double = control_double();
    let engine = start(&double, &[], None, None, Arc::new(crate::logbuf::LogBuffer::new()), None)
        .await
        .expect("the engine double starts and reports READY");

    // The refusal path, on any machine: a RAM check that refuses leaves the engine as it was —
    // the SLEEP went out, the WAKE-back came back, and the engine still answers.
    let no_room = || -> Result<(), ControlFailure> {
        Err(ControlFailure::Refused("the GPU state would not fit in RAM".to_string()))
    };
    let error = EngineFacts::sleep(&engine, &no_room)
        .expect_err("the refused sleep wakes the engine back and returns the refusal");
    assert!(matches!(error, ControlFailure::Refused(_)), "{error:?}");
    assert!(!EngineFacts::asleep(&engine), "a refused sleep leaves the engine awake");
    assert!(
        EngineFacts::trim(&engine).is_ok(),
        "the engine answers after the refused sleep"
    );

    if suspend::available() {
        // The full cycle where the driver exists: the double initialised CUDA, so the driver
        // moves its GPU state out on sleep and back on wake.
        EngineFacts::sleep(&engine, &|| Ok(()))
            .expect("the driver suspends the double");
        assert!(EngineFacts::asleep(&engine), "the engine is asleep");
        assert_eq!(
            EngineFacts::alive(&engine),
            Some(true),
            "a sleeping engine still runs: its state is in host memory"
        );

        // The blocked wake: the VRAM its state needs is not free, and the engine is untouched.
        let blocked = EngineFacts::wake(&engine, &|_parked| {
            Some("pid 999 holds the VRAM".to_string())
        })
        .expect_err("the wake is blocked");
        assert!(matches!(blocked, ServerFailure::WakeBlocked(_)), "{blocked:?}");
        assert!(
            EngineFacts::asleep(&engine),
            "a blocked wake leaves the engine asleep"
        );

        // The wake that comes back: the driver's time is recorded, the caches refill, and the
        // engine answers after — the command channel survived the checkpoint.
        EngineFacts::wake(&engine, &|_parked| None).expect("the driver restores the state");
        assert!(!EngineFacts::asleep(&engine), "the engine is awake");
        assert!(EngineFacts::restore_s(&engine) > 0.0, "the restore time is recorded");
        assert!(
            EngineFacts::trim(&engine).is_ok(),
            "the engine answers after the wake"
        );
    } else {
        // A machine without the driver degrades exactly as Python's does: the SLEEP exchange ran,
        // the driver refused, and the engine woke itself back — asleep was never set.
        let error = EngineFacts::sleep(&engine, &|| Ok(()))
            .expect_err("the driver cannot suspend here");
        assert!(matches!(error, ControlFailure::Refused(_)), "{error:?}");
        assert!(!EngineFacts::asleep(&engine), "a failed suspend leaves the engine awake");
        assert!(
            EngineFacts::trim(&engine).is_ok(),
            "the engine answers after the failed sleep"
        );
    }

    // The failed wake, on any machine: an engine that never slept has no GPU state to restore —
    // the driver refuses, the engine is ended, and its death note is the failed wake (Python's
    // `wake` failure path), exactly as a state that cannot come back ends it.
    let other = start(&double, &[], None, None, Arc::new(crate::logbuf::LogBuffer::new()), None)
        .await
        .expect("a second engine double starts");
    let died = EngineFacts::wake(&other, &|_parked| None)
        .expect_err("a wake with no GPU state to restore fails");
    assert!(matches!(died, ServerFailure::EngineDied(_)), "{died:?}");
    let note = EngineFacts::death_note(&other);
    assert!(
        note.starts_with("waking the model failed"),
        "the death note is the failed wake: {note}"
    );
    assert_eq!(
        EngineFacts::alive(&other),
        Some(false),
        "the failed wake ended the engine"
    );
    assert!(!EngineFacts::asleep(&other), "the failed wake leaves the engine not asleep");
    assert!(
        EngineFacts::restore_s(&other) > 0.0,
        "the failed wake still records the driver's time"
    );

    engine.shutdown().await;
}

/// The production `Engine` unloads over a real process: `unload` sends QUIT, the child ends and
/// `unloaded` reads back true — Python's `unload` is the close plus the flag. The escalation is
/// real too: a double that ignores QUIT and survives its stdin's EOF is terminated (SIGTERM),
/// and the unload still succeeds — Python's `test_close_terminates_before_it_kills` over a real
/// child. `reap` collects a child that died behind the engine's back, and a parked engine's
/// `discard` kills it where it sleeps — no QUIT, no state back — then unloads it. `EngineStuck`
/// needs a child that survives SIGKILL (Python's D-state); no test double produces one, and
/// Python's own lifecycle tests mock that far too.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_production_engine_unloads_over_its_command_channel() {
    let double = control_double();
    let engine = start(&double, &[], None, None, Arc::new(crate::logbuf::LogBuffer::new()), None)
        .await
        .expect("the engine double starts and reports READY");

    assert!(
        EngineFacts::supports_unload(&engine),
        "the production engine answers the unload seam"
    );
    assert!(!EngineFacts::unloaded(&engine), "a loaded engine is not unloaded");

    // The unload: QUIT down the pipe, the child ends, the flag is set.
    EngineFacts::unload(&engine).expect("the engine unloads");
    assert!(EngineFacts::unloaded(&engine), "the unload sets the unloaded flag");
    assert_eq!(
        EngineFacts::alive(&engine),
        Some(false),
        "the child ended with the QUIT"
    );
    assert!(!engine.alive().await, "the engine's own alive check agrees");

    // Python: `proc is None` — a second close is the no-op it is, and the flag stands.
    EngineFacts::close(&engine).expect("the closed engine's close is a no-op");
    assert!(EngineFacts::unloaded(&engine), "the no-op close keeps the flag");

    // The terminate rung: a double that ignores QUIT is terminated, not killed — SIGTERM is
    // enough, and the unload succeeds (Python's escalation, over a real child).
    let stubborn = stubborn_double();
    let other = start(&stubborn, &[], None, None, Arc::new(crate::logbuf::LogBuffer::new()), None)
        .await
        .expect("the stubborn double starts");
    EngineFacts::unload(&other).expect("the stubborn engine unloads via the terminate rung");
    assert!(
        EngineFacts::unloaded(&other),
        "the terminated engine reads back unloaded"
    );

    // The reap: a child that died behind the engine's back — the engine has not closed and the
    // child is gone. The reap collects it; the unload flag stays false (Python: reap is not an
    // unload), and the engine now reads as closed — a further close is the no-op.
    let reaped_double = control_double();
    let reaped = start(&reaped_double, &[], None, None, Arc::new(crate::logbuf::LogBuffer::new()), None)
        .await
        .expect("the reaped double starts");
    let _ = reaped.child.lock().await.as_mut().unwrap().start_kill();
    let _ = tokio::time::timeout(QUIT_TIMEOUT, reaped.child.lock().await.as_mut().unwrap().wait()).await;
    EngineFacts::reap(&reaped).expect("the ended engine's child is reaped");
    assert!(!EngineFacts::unloaded(&reaped), "the reap is not an unload");
    EngineFacts::close(&reaped).expect("the reaped engine's close is a no-op");

    // The discard of a parked engine: it is killed where it sleeps — no QUIT (its CUDA state is
    // gone), no state back — and then unloaded, as Python's `discard` does.
    if suspend::available() {
        let parked_double = control_double();
        let parked = start(&parked_double, &[], None, None, Arc::new(crate::logbuf::LogBuffer::new()), None)
            .await
            .expect("the parked double starts");
        EngineFacts::sleep(&parked, &|| Ok(()))
            .expect("the driver suspends the double");
        assert!(EngineFacts::asleep(&parked), "the engine is parked");
        EngineFacts::discard(&parked).expect("the parked engine discards");
        assert!(
            EngineFacts::unloaded(&parked),
            "the discarded engine reads back unloaded"
        );
        assert_eq!(
            EngineFacts::alive(&parked),
            Some(false),
            "the sleeping child was killed where it slept"
        );
        assert!(
            !EngineFacts::asleep(&parked),
            "the discard gives no state back: the engine is not asleep"
        );
    }
}

/// A real python3 engine double that reports its prompt-read progress on the wire, as the real
/// engine does: `PP`/`PL` lines mid-prompt (feeding the engine-level `progress`/
/// `prefill_tok_s_mean` and the thread-local `tl.state`), then the token stream and the `DONE`
/// line carrying the reply's figures (the rebind Python's `_parse_done` makes). Unique file per
/// call for the same reason [`control_double`]'s is.
fn progress_double() -> std::path::PathBuf {
    static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let count = COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let path = std::env::temp_dir()
        .join(format!("basalt_progress_double_{}_{count}.py", std::process::id()));
    std::fs::write(
        &path,
        r#"#!/usr/bin/env python3
import sys
print("INFO batch_slots=0", flush=True)
print("READY 4096 stop", flush=True)
sys.stdin.readline()
print("PP 40 140 12.5", flush=True)
print("PL 140 140 25.0 5600.0", flush=True)
print("T 65", flush=True)
print("T 66", flush=True)
print("DONE 2 140 25.0 25.0 length 0 0 0", flush=True)
while sys.stdin.readline():
    pass
"#,
    )
    .expect("write the progress double");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
            .expect("makes the progress double executable");
    }
    path
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_production_engine_reports_its_run_figures_from_real_replies() {
    let double = progress_double();
    let engine = start(&double, &[], None, None, Arc::new(crate::logbuf::LogBuffer::new()), None)
        .await
        .expect("the progress double starts and reports READY");

    // Nothing stated yet: `last`/`progress`/`prefill_tok_s_mean` are `None` (Python's `{}` and
    // `None` before the first run), and the reported prompt state is the empty one.
    assert!(EngineFacts::last(&engine).is_none());
    assert_eq!(EngineFacts::gen(&engine), Some(1));
    assert!(EngineFacts::progress(&engine).is_none());
    assert!(EngineFacts::prefill_tok_s_mean(&engine).is_none());
    assert_eq!(
        EngineFacts::prompt_progress(&engine).unwrap_or_default(),
        ProgressState::default()
    );

    // Serve one completion; the run's PP/PL/DONE lines persist the figures.
    let cancel = Arc::new(crate::engine_control::WakeEvent::new());
    let ids = [1u32, 2, 3];
    let mut pass = EnginePass {
        prompt: PassPrompt::Ids(&ids),
        cap: 8,
        sampling: None,
        cancel: &cancel,
        stop_soon: None,
        embeddings: None,
        session: None,
        stamps: None,
        pin_session: false,
    };
    let mut tokens: Vec<i64> = Vec::new();
    let mut emit = |item: SoloYield| -> SoloFlow {
        if let SoloYield::Token(token) = item {
            tokens.push(token.id);
        }
        SoloFlow::Continue
    };
    let result = EngineFacts::generate(&engine, &mut pass, &mut emit);
    assert!(
        result.is_ok(),
        "the generate bridge failed: {result:?}"
    );
    assert_eq!(tokens, vec![65, 66]);

    // The DONE line's figures are persisted as the engine's `last`, stamped with the durable
    // rebind generation the service's staleness check compares (`before_gen`).
    let last = EngineFacts::last(&engine).expect("the run's figures persisted");
    assert_eq!(last.last_gen, 1, "the rebind generation is durable");
    assert_eq!(last.last.generated, Some(2), "the reply's generated count");
    assert_eq!(
        last.last.prompt_tokens, Some(140),
        "the reply's prompt count"
    );
    assert_eq!(last.last.finish.as_deref(), Some("length"));
    assert_eq!(
        last.read_ms, 25.0,
        "the DONE's prompt-read ms, as Python folds it"
    );
    // The PP/PL lines filled the engine-level progress reads, as Python's `_note_read`/
    // `_note_live` do: the last PL line put the prompt at 140 of 140 and stated the prefill.
    assert_eq!(EngineFacts::progress(&engine), Some((140, 140)));
    assert_eq!(EngineFacts::prefill_tok_s_mean(&engine), Some(5600.0));
    // The thread-local `tl.state` the engine reports: the run's read, as Python's does.
    let state = EngineFacts::prompt_progress(&engine).expect("the engine reports its state");
    assert_eq!((state.read, state.total), (Some(140), Some(140)));
    assert_eq!(state.ms, Some(25.0));
    engine.shutdown().await;
}

/// A real python3 engine double that states its slot's console figures mid-run — an `XSLOT`
/// line — exactly as the real engine does during a batch request; the reader routes it to the
/// engine's console (Python's reader feeds it from `process_run.py:107-108`). Unique file per
/// call for the same reason [`control_double`]'s is.
fn console_double() -> std::path::PathBuf {
    static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let count = COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let path = std::env::temp_dir()
        .join(format!("basalt_console_double_{}_{count}.py", std::process::id()));
    std::fs::write(
        &path,
        r#"#!/usr/bin/env python3
import sys
print("INFO batch_slots=0", flush=True)
print("READY 4096 stop", flush=True)
sys.stdin.readline()
print("XSLOT 0 3 120 40 50 10 2 2/1,1/1", flush=True)
print("T 65", flush=True)
print("T 66", flush=True)
print("DONE 2 140 1.0 1.0 length 0 0 0", flush=True)
while sys.stdin.readline():
    pass
"#,
    )
    .expect("write the console double");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
            .expect("makes the console double executable");
    }
    path
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_production_engine_feeds_its_console_from_real_slot_lines() {
    let double = console_double();
    let engine = start(&double, &[], None, None, Arc::new(crate::logbuf::LogBuffer::new()), None)
        .await
        .expect("the console double starts and reports READY");

    let console = EngineFacts::console(&engine).expect("the engine carries a console");
    let before = console.slot(0, None, monotonic_secs());
    assert!(
        before["hit"].is_null(),
        "slot 0 has no figures before any console line: {before}"
    );

    // Serve one completion; the run's XSLOT line reaches the engine's console.
    let cancel = Arc::new(crate::engine_control::WakeEvent::new());
    let ids = [1u32, 2, 3];
    let mut pass = EnginePass {
        prompt: PassPrompt::Ids(&ids),
        cap: 8,
        sampling: None,
        cancel: &cancel,
        stop_soon: None,
        embeddings: None,
        session: None,
        stamps: None,
        pin_session: false,
    };
    let mut tokens: Vec<i64> = Vec::new();
    let mut emit = |item: SoloYield| -> SoloFlow {
        if let SoloYield::Token(token) = item {
            tokens.push(token.id);
        }
        SoloFlow::Continue
    };
    let result = EngineFacts::generate(&engine, &mut pass, &mut emit);
    assert!(result.is_ok(), "the generate bridge failed: {result:?}");
    assert_eq!(tokens, vec![65, 66]);

    // The /slots row the console now answers with: the run's figures — the drafts the slot's
    // run accepted and offered, and the per-position accept rates they sum to.
    let row = console.slot(0, None, monotonic_secs());
    assert_eq!(
        row["drafts_accepted"],
        serde_json::json!(3),
        "the drafts the run's slot accepted: {row}"
    );
    assert_eq!(
        row["drafts_offered"],
        serde_json::json!(2),
        "the drafts the run's slot offered: {row}"
    );
    assert_eq!(
        row["accept_pos"],
        serde_json::json!([2.0, 1.0]),
        "the per-position accept rates: {row}"
    );
    engine.shutdown().await;
}

/// A python3 engine double that counts its launches in a marker file and misbehaves on a chosen
/// launch: launch `fail_on` exits before READY (a start that exits before READY — what Python's
/// `restart` retries), launch `refuse_on` exits `SETTINGS_REFUSED_EXIT` before READY (a settings
/// refusal — what Python's `restart` raises as it is, without retrying). `0` means "never".
/// Every other launch is a clean start-up. Returns the script and its marker file.
fn counting_double(fail_on: i64, refuse_on: i64) -> (std::path::PathBuf, std::path::PathBuf) {
    // A unique file per call: tests run in parallel, and rewriting a script another test is
    // exec'ing fails with ETXTBSY ("Text file busy", os error 26).
    static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let count = COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let stem = format!("basalt_counting_double_{}_{count}", std::process::id());
    let path = std::env::temp_dir().join(format!("{stem}.py"));
    let marker = std::env::temp_dir().join(format!("{stem}.count"));
    std::fs::write(
        &path,
        format!(
            r#"#!/usr/bin/env python3
import os
import sys
marker = "{marker}"
count = 0
if os.path.exists(marker):
    count = int(open(marker).read())
count += 1
open(marker, "w").write(str(count))
if count == {fail_on}:
    sys.exit(1)
if count == {refuse_on}:
    sys.exit(78)
print("INFO batch_slots=0", flush=True)
print("READY 4096 stop", flush=True)
while True:
    line = sys.stdin.readline()
    if not line or line.strip() == "QUIT":
        break
"#,
            marker = marker.display(),
            fail_on = fail_on,
            refuse_on = refuse_on,
        ),
    )
    .expect("writes the counting double");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
            .expect("makes the counting double executable");
    }
    (path, marker)
}

/// The production `Engine`'s lifecycle seams over a real child: `restart` closes the engine and
/// starts it again — the new generation answers its command channel — and a start that exits
/// before READY is retried (the retry wait shortened here), while a settings refusal
/// (`SETTINGS_REFUSED_EXIT`) is raised as it is, unretried. `apply_vram_reserve` re-applies the
/// VRAM reserve over the command channel; `log_path` reads back the engine's log (None when it
/// runs without one); `exit_code` reads None while the engine runs and the ended child's status
/// after — negative for a signal death, as Python's `returncode` is; `load_status` degrades to
/// the empty map Python's log=None engine carries (its narrator lands with the log port).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_production_engine_lifecycle_seams_work_over_a_real_child() {
    let logs = Arc::new(crate::logbuf::LogBuffer::new());
    let double = control_double();
    let engine = start(&double, &[], None, None, Arc::clone(&logs), None)
        .await
        .expect("the engine double starts and reports READY");

    // The first generation: its facts come from the real start-up handshake.
    assert_eq!(
        EngineFacts::gen(&engine),
        Some(1),
        "the first activation is generation 1"
    );
    assert_eq!(
        EngineFacts::max_context(&engine),
        4096,
        "READY states the context"
    );
    assert_eq!(
        EngineFacts::alive(&engine),
        Some(true),
        "the engine runs"
    );

    // log_path: an engine started without a log reports None (Python's `self.log_path`).
    assert_eq!(
        EngineFacts::log_path(&engine),
        None,
        "an engine without a log reports None"
    );
    // load_status degrades exactly as Python's log=None engine's does: the empty map — the
    // narrator that fills it lands with the log port.
    assert_eq!(
        EngineFacts::load_status(&engine),
        Some(Map::new()),
        "the engine without a log narrator carries the empty load status"
    );
    // exit_code while the engine runs: Python's `proc.wait(timeout=5)` times out → None.
    assert_eq!(
        EngineFacts::exit_code(&engine),
        None,
        "a running engine has no exit code"
    );

    // restart: the engine is closed and started again — the new generation answers.
    EngineFacts::restart(&engine, Some(2)).expect("the restart starts the engine again");
    assert_eq!(
        EngineFacts::gen(&engine),
        Some(2),
        "the restart activates a new generation"
    );
    assert_eq!(
        EngineFacts::max_context(&engine),
        4096,
        "the new start-up states the context"
    );
    assert_eq!(
        EngineFacts::alive(&engine),
        Some(true),
        "the restarted engine runs"
    );
    // apply_vram_reserve: the VRAM reserve is re-applied over the new generation's command
    // channel (the control double answers VRAM with its figures).
    EngineFacts::apply_vram_reserve(&engine, 512)
        .expect("the VRAM reserve is re-applied over the restarted engine");

    // The retry path: a double whose second launch exits before READY. Python's restart retries
    // such a start RESTART_RETRY_S apart; the wait is shortened here.
    let (flaky, flaky_marker) = counting_double(2, 0);
    let flaky_engine = start(&flaky, &[], None, None, Arc::clone(&logs), None)
        .await
        .expect("the flaky double starts on its first launch");
    flaky_engine
        .restart_retry_s
        .store(0.05f64.to_bits(), Ordering::SeqCst);
    EngineFacts::restart(&flaky_engine, Some(3))
        .expect("the retry starts the engine after the failed launch");
    assert_eq!(
        EngineFacts::gen(&flaky_engine),
        Some(2),
        "the retried start activates"
    );
    let launches: i64 = std::fs::read_to_string(&flaky_marker)
        .expect("reads the launch count")
        .trim()
        .parse()
        .expect("the launch count is a number");
    assert_eq!(
        launches, 3,
        "three launches: the first start, the failed restart try, the retry"
    );

    // The settings refusal: a double whose second launch exits SETTINGS_REFUSED_EXIT. Python's
    // restart does not retry a refusal — it raises as it is.
    let (refusing, refusing_marker) = counting_double(0, 2);
    let refusing_engine = start(&refusing, &[], None, None, Arc::clone(&logs), None)
        .await
        .expect("the refusing double starts on its first launch");
    refusing_engine
        .restart_retry_s
        .store(0.05f64.to_bits(), Ordering::SeqCst);
    let refused = EngineFacts::restart(&refusing_engine, Some(3))
        .expect_err("the settings refusal is raised, not retried");
    assert!(
        matches!(refused, ServerFailure::EngineStartError { .. }),
        "the refusal is an EngineStartError: {refused:?}"
    );
    let launches: i64 = std::fs::read_to_string(&refusing_marker)
        .expect("reads the launch count")
        .trim()
        .parse()
        .expect("the launch count is a number");
    assert_eq!(
        launches, 2,
        "two launches only: the first start and the refused restart try — no retry followed"
    );

    // log_path reads back the engine's log: an engine started with one reports it.
    let log_path =
        std::env::temp_dir().join(format!("basalt_lifecycle_log_{}.log", std::process::id()));
    let logged = start(&double, &[], None, Some(&log_path), Arc::clone(&logs), None)
        .await
        .expect("the logged engine double starts");
    assert_eq!(
        EngineFacts::log_path(&logged),
        Some(log_path.display().to_string()),
        "the engine reports the log it was started with"
    );
    logged.shutdown().await;

    // exit_code of an ended engine: the QUIT ended it with 0.
    engine.shutdown().await;
    assert_eq!(
        EngineFacts::exit_code(&engine),
        Some(0),
        "the QUIT ended the engine with 0"
    );
    // A signal death reads as Python's negative returncode.
    let signaled = start(&double, &[], None, None, Arc::clone(&logs), None)
        .await
        .expect("a third engine double starts");
    signaled.signal_child(libc::SIGKILL).await;
    assert!(
        signaled.wait_exited(Duration::from_secs(5)).await,
        "the killed child is reaped"
    );
    assert_eq!(
        EngineFacts::exit_code(&signaled),
        Some(-9),
        "a signal death reads as the negative signal, as Python's returncode is"
    );
}

/// The production `Engine`'s slot-observability seams over a real child: `queue_depth` reads
/// the held `SlotState`'s real count — the waiters and admission places Python's
/// `EngineSlots.queue_depth` (`process_slots.py:366-369`) counts — and a solo engine's line
/// reads `Some(0)`, the real figure (its admission is only filled by the batched path's
/// `_take_control`/`admission.join`, a later slice). `window_stats` reads the engine's window
/// figures — `(0, 0)` on a solo engine, the `getattr` default Python's own solo engine returns
/// (`process.py:205`); the batched path's `BT`-line counting (`_count_window`,
/// `process_batch.py:461`) fills them when that port lands. A restart rebuilds the per-slot
/// arrays for the new generation (Python's `_activate`, `process.py:476-491`) from the batch
/// the new start-up reported, and leaves the server's waiters (`process.py:298`).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_production_engine_answers_its_queue_depth_and_window_figures() {
    let logs = Arc::new(crate::logbuf::LogBuffer::new());
    let double = control_double();
    let engine = start(&double, &[], None, None, Arc::clone(&logs), None)
        .await
        .expect("the engine double starts and reports READY");

    // A solo engine (the double reports `batch_slots=0`): its admission line is empty and its
    // windows uncounted — the real figures, and the ones Python's solo engine states.
    assert_eq!(
        EngineFacts::queue_depth(&engine),
        Some(0),
        "a solo engine's line is empty"
    );
    assert_eq!(
        EngineFacts::window_stats(&engine),
        Some((0, 0)),
        "a solo engine counts no windows"
    );

    // The seam reads the held `SlotState`'s real count: a waiter and an admission place move
    // it, exactly as Python's `waiting + len(self.admission)` does
    // (`process_slots.py:366-369`).
    {
        let mut slots = engine.slots.lock().unwrap();
        slots.waiting += 1;
        slots.admission.join(None);
    }
    assert_eq!(
        EngineFacts::queue_depth(&engine),
        Some(2),
        "the seam reports the held SlotState's real count"
    );

    // The window figures are the run's: the batched path's `BT`-line counting fills them, and
    // the seam reports what the engine holds.
    {
        let mut figs = engine.run_figs.lock().unwrap();
        figs.windows = 2;
        figs.tokens = 5;
    }
    assert_eq!(
        EngineFacts::window_stats(&engine),
        Some((2, 5)),
        "the seam reports the engine's window figures"
    );

    // A restart rebuilds the per-slot arrays for the new generation from the batch the new
    // start-up reported (Python's `_activate`, `process.py:476-491`), and leaves the server's
    // waiters (`process.py:298`): the depth survives, the generation moves with the engine's.
    EngineFacts::restart(&engine, Some(2)).expect("the restart starts the engine again");
    assert_eq!(
        EngineFacts::gen(&engine),
        Some(2),
        "the restart activates a new generation"
    );
    {
        let slots = engine.slots.lock().unwrap();
        assert_eq!(
            slots.gen, 2,
            "the slot bookkeeping moves to the new generation"
        );
        assert_eq!(
            slots.batch, 0,
            "the arrays are sized by the new start-up's reported batch"
        );
        assert!(
            slots.busy.is_empty() && slots.order.is_empty(),
            "a zero-slot engine's arrays are empty"
        );
    }
    assert_eq!(
        EngineFacts::queue_depth(&engine),
        Some(2),
        "the server's waiters survive the restart"
    );

    engine.shutdown().await;
}

// -- GENT construction --------------------------------------------------

#[test]
fn py_float_repr_matches_python_for_ordinary_values() {
    assert_eq!(py_float_repr(0.7), "0.7");
    assert_eq!(py_float_repr(1.0), "1.0"); // Python's repr keeps the .0
    assert_eq!(py_float_repr(0.0), "0.0");
    assert_eq!(py_float_repr(2.5), "2.5");
    assert_eq!(py_float_repr(-0.25), "-0.25");
    assert_eq!(py_float_repr(0.30000000000000004), "0.30000000000000004");
}

#[test]
fn sampling_keys_omits_absent_and_noop_fields() {
    // An empty sampling sends nothing.
    assert_eq!(sampling_keys(&Sampling::default()).unwrap(), "");
    // A repetition penalty of 1 and zero penalties change nothing, so they are not sent.
    let noop = Sampling {
        repetition_penalty: Some(1.0),
        frequency_penalty: Some(0.0),
        presence_penalty: Some(0.0),
        ..Default::default()
    };
    assert_eq!(sampling_keys(&noop).unwrap(), "");
}

#[test]
fn sampling_keys_formats_the_common_fields_in_order() {
    let sampling = Sampling {
        temperature: Some(0.7),
        top_p: Some(0.95),
        top_k: Some(40),
        seed: Some(1234),
        ..Default::default()
    };
    assert_eq!(
        sampling_keys(&sampling).unwrap(),
        " temperature=0.7 top_p=0.95 top_k=40 seed=1234"
    );
}

#[test]
fn sampling_keys_sends_penalties_with_the_default_window() {
    let sampling = Sampling {
        frequency_penalty: Some(0.5),
        ..Default::default()
    };
    assert_eq!(
        sampling_keys(&sampling).unwrap(),
        " penalty_freq=0.5 penalty_last_n=64"
    );
}

#[test]
fn sampling_keys_appends_the_structured_output_keys_in_python_order() {
    // The bias, then the grammar, then the gprompt — the gprompt only when a grammar is sent.
    let mut bias = std::collections::BTreeMap::new();
    bias.insert(7i64, -100.0f64);
    let sampling = Sampling {
        temperature: Some(0.7),
        logit_bias: Some(bias),
        grammar: Some(serde_json::json!({ "kind": "json_object" })),
        gprompt: Some(19),
        ..Default::default()
    };
    assert_eq!(
        sampling_keys(&sampling).unwrap(),
        " temperature=0.7 logit_bias=7:-100 grammar={\"kind\":\"json_object\"} gprompt=19"
    );
    // With no grammar the gprompt is not sent, even when set.
    let sampling = Sampling {
        grammar: None,
        gprompt: Some(19),
        ..Default::default()
    };
    assert_eq!(sampling_keys(&sampling).unwrap(), "");
    // A gprompt of 0 or below is not a key (Python sends it only when > 0).
    let sampling = Sampling {
        grammar: Some(serde_json::json!({ "kind": "json_object" })),
        gprompt: Some(0),
        ..Default::default()
    };
    assert_eq!(
        sampling_keys(&sampling).unwrap(),
        " grammar={\"kind\":\"json_object\"}"
    );
}

#[test]
fn sampling_keys_sends_the_logprobs_key_last() {
    // Check.test_gen_line in serve/tests/test_logprobs.py: unasked, the line is as before; asked,
    // ` logprobs=K` rides at the tail — after the bias and grammar keys, as in the Python.
    let base = Sampling {
        temperature: Some(0.7),
        ..Default::default()
    };
    assert_eq!(sampling_keys(&base).unwrap(), " temperature=0.7");
    // A None count is no key.
    let unasked = Sampling {
        logprobs: None,
        ..Default::default()
    };
    assert_eq!(sampling_keys(&unasked).unwrap(), "");
    assert_eq!(
        sampling_keys(&Sampling { logprobs: Some(4), ..Default::default() }).unwrap(),
        " logprobs=4"
    );
    // The key is last even beside the structured-output keys.
    let mut bias = BTreeMap::new();
    bias.insert(5, 1.0);
    let sampling = Sampling {
        logit_bias: Some(bias),
        grammar: Some(serde_json::json!({ "kind": "json_object" })),
        logprobs: Some(2),
        ..Default::default()
    };
    // The bias of 1.0 renders as `1` (Python's `.9g` trims the trailing zero).
    assert_eq!(
        sampling_keys(&sampling).unwrap(),
        " logit_bias=5:1 grammar={\"kind\":\"json_object\"} logprobs=2"
    );
}

#[test]
fn sampling_keys_escapes_control_characters_in_the_grammar() {
    // The grammar JSON escapes its control characters (Python's ensure_ascii), so a GBNF text with
    // line breaks reaches the engine as `\n` pairs and the header line stays on one line.
    let sampling = Sampling {
        grammar: Some(serde_json::json!({ "kind": "gbnf", "bnf": "root ::= \"a\nb\"" })),
        ..Default::default()
    };
    let keys = sampling_keys(&sampling).unwrap();
    assert!(!keys.contains('\n'), "the escaped grammar kept the line intact: {keys}");
    // The line break sits between `a` and `b` in the GBNF text, so it arrives escaped as `a\nb`.
    assert!(keys.contains("a\\nb"), "the line break was escaped: {keys}");
}

#[test]
fn check_keys_on_one_line_refuses_breaks_and_nul() {
    assert!(check_keys_on_one_line(" temperature=0.7").is_ok());
    assert_eq!(
        check_keys_on_one_line("a\nb").unwrap_err(),
        "engine sampling keys must not contain line breaks or NUL bytes"
    );
    assert!(check_keys_on_one_line("a\rb").is_err());
    assert!(check_keys_on_one_line("a\0b").is_err());
}

#[test]
fn build_gent_payload_matches_the_python_wire_format() {
    let sampling = Sampling {
        temperature: Some(0.7),
        ..Default::default()
    };
    let body = "<|im_start|>user\nHello<|im_end|>";
    let plain = [(19usize, 24usize)];
    let cuts = [19usize, 24usize];
    let payload = build_gent_payload(4096, &sampling, body, &plain, &cuts, false).unwrap();
    assert_eq!(
        payload,
        format!("GENT 4096 temperature=0.7 {} plain=19:24 cut=19,24\n{body}", body.len())
    );
}

#[test]
fn build_gent_payload_omits_empty_spans_and_adds_clip() {
    let body = "hi"; // 2 UTF-8 bytes
    let payload =
        build_gent_payload(8, &Sampling::default(), body, &[], &[], true).unwrap();
    assert_eq!(payload, "GENT 8 clip=1 2\nhi");
    // With clip off and no spans, the header is just the byte count.
    let payload =
        build_gent_payload(8, &Sampling::default(), body, &[], &[], false).unwrap();
    assert_eq!(payload, "GENT 8 2\nhi");
}

#[test]
fn build_ids_payload_matches_the_python_gen_wire_format() {
    // An ids prompt with no sampling: `GEN <max_new> <ids>\n`.
    let payload = build_ids_payload(8, &Sampling::default(), &[1, 2, 3], None).unwrap();
    assert_eq!(payload, "GEN 8 1,2,3\n");
    // The sampling words go between the max_new and the ids, exactly as on a GENT line.
    let sampling = Sampling {
        temperature: Some(0.7),
        ..Default::default()
    };
    let payload = build_ids_payload(4096, &sampling, &[65, 66], None).unwrap();
    assert_eq!(payload, "GEN 4096 temperature=0.7 65,66\n");
}

#[test]
fn build_ids_payload_carries_the_embeddings_handle_as_geni() {
    // An embeddings request: the handle goes between the sampling keys and the ids.
    let payload =
        build_ids_payload(8, &Sampling::default(), &[1, 2], Some("emb-42")).unwrap();
    assert_eq!(payload, "GENI 8 emb-42 1,2\n");
    // With sampling, the handle still follows the sampling words.
    let sampling = Sampling {
        temperature: Some(0.5),
        ..Default::default()
    };
    let payload = build_ids_payload(8, &sampling, &[7], Some("emb-42")).unwrap();
    assert_eq!(payload, "GENI 8 temperature=0.5 emb-42 7\n");
}

// -- DONE parsing -------------------------------------------------------

#[test]
fn parse_done_reads_the_core_fields() {
    let done = parse_done("DONE 42 17 123.4 567.8 length drafts=3");
    assert_eq!(done.generated, 42);
    assert_eq!(done.prompt_tokens, 17);
    assert_eq!(done.prompt_ms, 123.4);
    assert_eq!(done.decode_ms, 567.8);
    assert_eq!(done.finish, "length");
}

#[test]
fn parse_done_tolerates_missing_fields() {
    let done = parse_done("DONE");
    assert_eq!(done, DoneInfo::default());
}

#[test]
fn finish_reason_maps_only_length_to_length() {
    assert_eq!(finish_reason("length"), "length");
    assert_eq!(finish_reason("stop"), "stop");
    assert_eq!(finish_reason("cancel"), "stop");
    assert_eq!(finish_reason("error"), "stop");
}

// -----------------------------------------------------------------------
// Hang suspects: reproduction tests.
//
// Each test drives the production `Engine` over a python3 engine double and
// asserts the behaviour the Python reference has. On the current code the
// suspect is real, so the test FAILS (it reproduces the hang); once the
// defect is fixed the same assertion passes. Timeouts keep a genuine hang
// from wedging the suite.
// -----------------------------------------------------------------------

/// Suspect 1: on a batched engine the first batched request calls `batch_run`
/// (`engine.rs:2291`), which spawns `feed_run_batched` — the lifetime reader that
/// locks `stdout_rx` (`engine.rs:1004`) and holds it for the engine's whole life.
/// The chat path (`Engine::generate` -> `run_request`) locks `stdout_rx` too
/// (`engine.rs:2855`), so it queues behind the lifetime reader and the chat request
/// never yields an event: "one /v1/completions, then any /v1/chat/completions hangs
/// forever." The design note at `engine.rs:623-625` ("no contention") holds only for
/// the solo path, where `feed_run_stdout` releases stdout after each request. This
/// needs `batch() > 0`; the deployment's engine reports no `batch_slots` word, so on
/// it this is latent — but it is live on any batched engine.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_batched_lifetime_reader_holds_stdout_so_a_chat_request_waits() {
    let (double, _log) = batch_double(1, 100, 257);
    let engine = start(&double, &[], None, None, Arc::new(crate::logbuf::LogBuffer::new()), None)
        .await
        .expect("the batch-capable engine double starts and reports READY");
    assert!(
        engine.batch() > 0,
        "the engine reports batch slots, so a request takes the batched path"
    );

    // The first batched request's `batch_run()` spawns the lifetime reader, which locks
    // `stdout_rx` and drains it into the shared run for the engine's whole life.
    let _run = engine.batch_run();
    // Let the spawned reader task acquire `stdout_rx` before the chat request asks.
    tokio::time::sleep(Duration::from_millis(150)).await;

    // The chat path locks `stdout_rx` at `engine.rs:2855`. The lifetime reader holds it,
    // so `run_request` blocks and the request never yields a single event.
    let mut receiver = engine.generate("GENT 1 8\n");
    let outcome = tokio::time::timeout(Duration::from_millis(800), receiver.recv()).await;
    assert!(
        outcome.is_ok(),
        "REPRO suspect 1: the chat request should yield an event, but it hangs — \
             run_request is blocked on stdout_rx (engine.rs:2855), which the batched engine's \
             lifetime reader (feed_run_batched, engine.rs:1004) holds for the engine's whole life"
    );

    engine.shutdown().await;
}

/// Suspect 3: a client that leaves mid-generation does not stop the engine. `run_request`
/// returns on the first send failure (`engine.rs:2872-2873`) "without touching the engine
/// further" — it never calls `Engine::stop` (`engine.rs:2555`) — so the abandoned generation
/// keeps running and the next request waits for it. Python's `gen.close()` STOPs the engine
/// and drains it to the DONE (`service_core.rs:1114-1115`); the Rust port drops that step.
/// The double logs every line its stdin receives, so the test checks directly whether a STOP
/// was sent after the client left.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_client_that_leaves_mid_generation_does_not_stop_the_engine() {
    let stem = format!("basalt_stop_double_{}", std::process::id());
    let script_path = std::env::temp_dir().join(format!("{stem}.py"));
    let log_path = std::env::temp_dir().join(format!("{stem}.log"));
    let _ = std::fs::write(&log_path, "");
    // A solo engine that streams 200 tokens one every 50ms and logs every stdin line, so the
    // test can see whether the client leaving put a STOP on the engine's stdin.
    let script = format!(
        r#"#!/usr/bin/env python3
import sys
import threading
import time

print("INFO batch_slots=0", flush=True)
print("READY 4096 stop", flush=True)
LOG = "{log}"


def log_line(text):
    with open(LOG, "a") as handle:
        handle.write(text + "\n")


def generate():
    for i in range(200):
        print("T " + str(65 + i), flush=True)
        time.sleep(0.05)
    print("DONE 200 1 1.0 1.0 length 0 0 99", flush=True)


started = [False]
for raw in sys.stdin:
    line = raw.strip()
    log_line(line)
    if line == "QUIT":
        break
    if line and not started[0]:
        started[0] = True
        threading.Thread(target=generate, daemon=True).start()
"#,
        log = log_path.display()
    );
    std::fs::write(&script_path, script).expect("writes the stop double");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&script_path, std::fs::Permissions::from_mode(0o755))
            .expect("makes the stop double executable");
    }

    let engine =
        start(&script_path, &[], None, None, Arc::new(crate::logbuf::LogBuffer::new()), None)
            .await
            .expect("the stop double starts and reports READY");

    // Start a chat request, read its first token, then leave: drop the receiver.
    let mut receiver = engine.generate("GENT 1 200\n");
    let first = tokio::time::timeout(Duration::from_secs(3), receiver.recv())
        .await
        .expect("the first token arrives within the timeout")
        .expect("the request yields an event");
    assert!(
        matches!(first, GenEvent::Token(_)),
        "the request streams a token before the client leaves"
    );
    drop(receiver);

    // The engine keeps generating; give run_request a moment to notice the closed channel.
    tokio::time::sleep(Duration::from_millis(500)).await;

    let stdin_log = std::fs::read_to_string(&log_path).unwrap_or_default();
    assert!(
        stdin_log.lines().any(|line| line.trim() == "STOP"),
        "REPRO suspect 3: the client leaving should STOP the engine (Python's gen.close()), \
             but the engine's stdin never received a STOP — run_request returned without touching \
             the engine, so the next request waits for the abandoned generation. stdin saw: \
             {stdin_log:?}"
    );

    engine.shutdown().await;
}

/// Item 1 — the CONSEQUENCE of suspect 3, as the static review asked for it: request B must never
/// receive request A's tokens. The test above checks the mechanism (a STOP reaches the engine's
/// stdin when the client leaves); this checks the outcome the review named. A solo double answers
/// each request with a reply keyed on the request's ordinal — the first answers `101..`, the second
/// `201..` — and streams it slowly enough that the first is still mid-generation when the test
/// drops its receiver. With the STOP-and-drain fix, the abandoned generation is drained to its DONE
/// before `request_lock` is released, so the second request reads only its own reply; without the
/// fix the second request would read the first's leftover tokens off stdout.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_later_request_never_receives_an_abandoned_earlier_requests_tokens() {
    let stem = format!("basalt_disconnect_leak_{}", std::process::id());
    let script_path = std::env::temp_dir().join(format!("{stem}.py"));
    // A solo engine double: each request is answered with `[ordinal*100 + 1, ...]` tokens, streamed
    // one every STEP seconds, and a STOP on stdin cuts the reply short (the fix sends it when the
    // client leaves). The first request is long, so it is still generating when the test drops its
    // receiver; later requests are short.
    let script = r#"#!/usr/bin/env python3
import queue
import sys
import threading
import time

STEP = 0.02
lines = queue.Queue()
stop = threading.Event()


def reader():
    for raw in sys.stdin:
        line = raw.strip()
        if line == "QUIT":
            lines.put(None)
            break
        if line == "STOP":
            stop.set()
        elif line:
            lines.put(line)
    lines.put(None)


threading.Thread(target=reader, daemon=True).start()
print("INFO batch_slots=0", flush=True)
print("READY 4096 stop", flush=True)

ordinal = 0
while True:
    line = lines.get()
    if line is None:
        break
    ordinal += 1
    stop.clear()
    base = ordinal * 100
    count = 8 if ordinal == 1 else 3
    for i in range(1, count + 1):
        if stop.is_set():
            break
        print("T " + str(base + i), flush=True)
        time.sleep(STEP)
    print("DONE " + str(count) + " 140 1.0 1.0 stop 0 0 0", flush=True)
"#;
    std::fs::write(&script_path, script).expect("writes the disconnect double");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&script_path, std::fs::Permissions::from_mode(0o755))
            .expect("makes the disconnect double executable");
    }

    let engine = start(
        &script_path,
        &[],
        None,
        None,
        Arc::new(crate::logbuf::LogBuffer::new()),
        None,
    )
    .await
    .expect("the disconnect double starts and reports READY");

    // Request A: read its first token, then leave (drop the receiver) mid-generation.
    let mut receiver_a = engine.generate("GENT 1 8\n");
    let first = tokio::time::timeout(Duration::from_secs(3), receiver_a.recv())
        .await
        .expect("A's first token arrives within the timeout")
        .expect("A yields an event");
    assert!(
        matches!(first, GenEvent::Token(101)),
        "A's first token is A's own (101), got {first:?}"
    );
    drop(receiver_a);

    // Request B: started while A's abandoned generation is still being drained. B's run blocks on
    // `request_lock`, which A holds until its drain finishes, so no explicit wait is needed — B can
    // only begin reading stdout once A has consumed everything A left behind.
    let mut receiver_b = engine.generate("GENT 2 8\n");
    let mut b_tokens: Vec<u32> = Vec::new();
    loop {
        let event = tokio::time::timeout(Duration::from_secs(5), receiver_b.recv())
            .await
            .expect("B completes within the timeout")
            .expect("B yields an event");
        match event {
            GenEvent::Token(id) => b_tokens.push(id),
            GenEvent::Done(_) => break,
            GenEvent::Err(message) => panic!("B failed: {message}"),
        }
    }

    assert!(
        b_tokens.iter().all(|&id| (201..=203).contains(&id)),
        "B never receives A's tokens: B got {b_tokens:?}, expected only 201..=203"
    );
    assert_eq!(
        b_tokens,
        vec![201u32, 202, 203],
        "B receives its own complete reply"
    );

    engine.shutdown().await;
}

/// Calling `VisionEngine::encode_images` / `encode_video` from either a bare thread (no Tokio
/// reactor) or a runtime worker must bridge via `block_on_server` rather than panicking on
/// `Handle::current().block_on(...)`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn vision_engine_encode_bridges_from_bare_thread_and_worker() {
    static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let count = COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let double = std::env::temp_dir()
        .join(format!("basalt_encode_double_{}_{count}.py", std::process::id()));
    std::fs::write(
        &double,
        r#"#!/usr/bin/env python3
import sys
print("INFO batch_slots=0", flush=True)
print("READY 4096 stop", flush=True)
while True:
    line = sys.stdin.readline()
    if not line:
        break
    line = line.strip()
    if line.startswith(("ENC ", "ENCM ", "ENCV ")):
        print("ENC OK 16 1 1 1", flush=True)
    elif line == "QUIT":
        break
"#,
    )
    .expect("writes encode double");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&double, std::fs::Permissions::from_mode(0o755))
            .expect("makes encode double executable");
    }

    let mut engine = start(&double, &[], None, None, Arc::new(crate::logbuf::LogBuffer::new()), None)
        .await
        .expect("the encode double starts and reports READY");

    let img_job = [(PathBuf::from("/tmp/a.img"), PathBuf::from("/tmp/a.emb"))];
    // On a Tokio worker thread: must use block_in_place via block_on_server, not panic.
    let worker_res = VisionEngine::encode_images(&mut engine, &img_job, false)
        .expect("worker encode succeeds");
    assert_eq!(worker_res, vec!["OK 16 1 1 1".to_string()]);

    // On a bare std::thread (no Handle::current()): must enter engine.rt via block_on_server.
    let mut bare_engine = engine.clone();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let img_res = VisionEngine::encode_images(&mut bare_engine, &img_job, false);
        let vid_res = VisionEngine::encode_video(
            &mut bare_engine,
            Path::new("/tmp/v.mp4"),
            Path::new("/tmp/v.emb"),
            "hi",
        );
        let _ = tx.send((img_res, vid_res));
    });
    let (img_res, vid_res) = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("bare thread encode completes without panicking");
    assert_eq!(img_res.expect("bare image encode succeeds"), vec!["OK 16 1 1 1".to_string()]);
    assert_eq!(vid_res.expect("bare video encode succeeds"), "OK 16 1 1 1".to_string());

    #[cfg(unix)]
    {
        let pid = EngineFacts::pid(&engine).expect("engine reports pid") as i32;
        let pgid = unsafe { libc::getpgid(pid) };
        assert_eq!(pgid, pid, "engine spawns in its own process group via lifeline");
    }

    engine.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unloaded_engine_spawns_nothing_until_restart() {
    let double = control_double();
    let engine = unloaded(&double, &[], None, None, Arc::new(crate::logbuf::LogBuffer::new()), None);
    assert!(!engine.alive().await);
    assert_eq!(EngineFacts::alive(&engine), Some(false));
    assert!(EngineFacts::unloaded(&engine));
    assert_eq!(EngineFacts::max_context(&engine), 0);
    assert_eq!(EngineFacts::known_ctx(&engine), 0);
    assert_eq!(EngineFacts::pid(&engine), None);
    // Closing an unloaded engine is a clean no-op.
    assert!(EngineFacts::close(&engine).is_ok());
    // First restart (triggered by first request via ensure_loaded) spawns the engine and activates it.
    let res = tokio::task::spawn_blocking({
        let e = engine.clone();
        move || EngineFacts::restart(&e, Some(1))
    })
    .await
    .unwrap();
    assert!(res.is_ok(), "lazy restart failed: {res:?}");
    assert!(engine.alive().await);
    assert!(EngineFacts::max_context(&engine) > 0);
    engine.shutdown().await;
}
