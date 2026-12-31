#[allow(unused_imports)]
use super::*;

impl Engine {
    /// The blocking body of [`EngineFacts::generate`], run inside the runtime crossing
    /// [`Engine::block_on_server`] (the wrapper above explains why). Python's
    /// `ProcessEngine.generate` driving `_generate_once`:
    /// bridge one pass to [`generate_once`] over the live engine. The pass's prompt, cap, sampling and
    /// events become the [`SoloRequest`]/[`SoloEngine`] the run reads; the engine's stdin and child are
    /// reached through the synchronous adapters above, and the lifetime reader's stdout channel is
    /// drained into the per-request run's queues by [`feed_run_stdout`].
    pub(super) fn generate_blocking(
        &self,
        pass: &mut EnginePass<'_>,
        emit: &mut dyn FnMut(SoloYield) -> SoloFlow,
    ) -> Result<(), SoloFailure> {
        // A batched engine multiplexes its requests over one shared run (Python's
        // `yield from self.generate_batched(...)` at process_solo.py:91-94): the control-line
        // semaphore and the slot admission serialise them, so this path does not take the request
        // lock. A solo engine (batch 0) keeps the per-request path below unchanged.
        if self.batch() > 0 {
            return self.generate_batched_blocking(pass, emit);
        }

        // Serialise against the async request path (the OpenAI/Responses handlers) that shares this
        // engine: the engine produces one completion at a time, exactly as `run_request` does.
        let _request_guard = tokio::runtime::Handle::current().block_on(self.request_lock.lock());

        // The per-request run over this engine's stdin and child, with the reader that fills its
        // queues. A fresh run per request means its queues never carry a previous request's lines.
        let mut run = EngineRun::new(false, 0);
        run.attach(
            Box::new(EngineStdin {
                stdin: Arc::clone(&self.stdin),
            }),
            Box::new(EngineChildProc {
                child: Arc::clone(&self.child),
            }),
        );
        let run = Arc::new(run);
        // Fire-and-forget: the reader stops at this request's terminal line (or the engine's EOF) and
        // releases the stdout channel for the next request. Awaiting it here would block on an engine
        // that ended the request without a DONE.
        tokio::runtime::Handle::current()
            .spawn(feed_run_stdout(
                Arc::clone(&self.stdout_rx),
                Arc::clone(&run),
                Arc::clone(&self.console),
            ));

        // The pass's sampling keys rendered into the engine's sampling (Python's `sampling_keys` reads
        // the same request dict); `None` sends no keys.
        let sampling = pass.sampling.map(sampling_from_map);

        // The per-request figures the run folds the reply into (Python's `self.progress`/`self.last`).
        let mut progress = PromptProgress::default();
        let mut last = RunState::default();

        // Python's `_reset_read` at the run's start (`process_solo.py:95-97`): the engine-level
        // progress figures are this run's from now on — a run's figures never carry the previous
        // run's over.
        {
            let mut figs = self.run_figs.lock().unwrap_or_else(|e| e.into_inner());
            figs.progress = None;
            figs.prefill_tok_s_mean = None;
        }

        // A text prompt goes out as GENT and ids as GEN; `generate_once` resolves a text prompt to ids
        // first when the engine takes ids or the prompt carries embeddings.
        let (ids, text) = match &mut pass.prompt {
            PassPrompt::Text(text) => (Vec::new(), Some(&mut **text)),
            PassPrompt::Ids(ids) => (ids.iter().map(|&id| i64::from(id)).collect(), None),
        };

        let request = SoloRequest {
            ids,
            text,
            max_new: pass.cap,
            sampling: sampling.as_ref(),
            embeddings: pass.embeddings,
            progress: &mut progress,
            last: &mut last,
            stamps: pass.stamps.as_deref_mut(),
        };

        // The per-request run is always the engine's current one (there is no restart under a request
        // yet); the death note is the engine's own (empty until the control port records one).
        let is_current = || true;
        let death_note = || self.death_note();
        let engine = SoloEngine {
            run: &run,
            is_current: &is_current,
            death_note: &death_note,
            can_stop: self.can_stop(),
            max_context: self.max_context() as i64,
            silence_s: ENGINE_SILENCE_S,
            text_prompt: self.takes_text_prompt(),
        };

        let outcome = generate_once(&engine, request, pass.cancel, pass.stop_soon, emit);

        // Python's `_parse_done` rebinds `self.last` on every DONE (`process.py:699`), and the
        // engine-level progress figures are the run's (Python's `self.progress`/
        // `self.prefill_tok_s_mean`, and its thread-local `tl.state` — this seam reports the latest
        // run's). Persist them so `last()`/`gen()` and the status reads return real values, stamping
        // the durable rebind generation the service's staleness check compares (`service_finish`'s
        // `before_gen` against `fresh.last_gen`).
        let mut figs = self.run_figs.lock().unwrap_or_else(|e| e.into_inner());
        if last.last_gen > 0 {
            figs.last_gen += 1;
            let mut state = last;
            state.last_gen = figs.last_gen;
            figs.last = Some(state);
        }
        figs.progress = progress.progress;
        figs.prefill_tok_s_mean = progress.prefill_tok_s_mean;
        figs.prompt_state = progress.prompt_progress();
        outcome
    }

    /// The engine's shared batch run (Python's `self._run` on a batched engine): one persistent run
    /// with `batch` slot queues, created on the first batched request and fed by a lifetime reader
    /// for the engine's whole life. [`Engine::generate_batched_blocking`] calls this; a solo engine
    /// never does. The run is created behind `shared_run` so concurrent first requests share it.
    pub(super) fn batch_run(&self) -> Arc<EngineRun> {
        let mut guard = self.shared_run.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(run) = guard.as_ref() {
            // A run whose lifetime feeder has exited (the engine it fed died) is over: its queues
            // carry the EOF sentinel and nothing feeds them again. `relaunch` swaps the child in
            // behind the same handles, so a fresh run with a fresh feeder is all a restart needs.
            let over = run.state().lock().unwrap_or_else(|e| e.into_inner()).ended;
            if !over {
                return Arc::clone(run);
            }
        }
        let batch = self.batch();
        let mut run = EngineRun::new(false, batch);
        run.attach(
            Box::new(EngineStdin {
                stdin: Arc::clone(&self.stdin),
            }),
            Box::new(EngineChildProc {
                child: Arc::clone(&self.child),
            }),
        );
        let run = Arc::new(run);
        // The lifetime reader task (spawned at start) keeps feeding stdout_rx for the engine's whole
        // life; this persistent feeder drains it into the shared run's queues and does not stop at
        // any one request's terminal line, because one shared run serves many concurrent requests.
        tokio::runtime::Handle::current().spawn(feed_run_batched(
            Arc::clone(&self.stdout_rx),
            Arc::clone(&run),
            Arc::clone(&self.console),
        ));
        *guard = Some(Arc::clone(&run));
        run
    }

    /// The ids the engine ends a reply on (Python's `EngineControl.eos_ids`,
    /// `process_control.py:314`): the `eos_ids` INFO fact, a comma-separated list of integers.
    pub(super) fn eos_ids(&self) -> Vec<i64> {
        self.info
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get("eos_ids")
            .map(|value| {
                value
                    .split(',')
                    .filter(|part| !part.is_empty())
                    .filter_map(|part| part.parse().ok())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// The batched request path of [`Engine::generate_blocking`] (Python's
    /// `yield from self.generate_batched(...)` at `process_solo.py:91-94`): hand one pass to
    /// [`generate_batched`] over the engine's shared run and slot bookkeeping. The control-line
    /// semaphore and the slot admission serialise the engine's requests, so — unlike the solo path —
    /// this does not take `request_lock`; N concurrent requests each run this and are admitted to a
    /// slot by the batched path's admission loop.
    pub(super) fn generate_batched_blocking(
        &self,
        pass: &mut EnginePass<'_>,
        emit: &mut dyn FnMut(SoloYield) -> SoloFlow,
    ) -> Result<(), SoloFailure> {
        let run = self.batch_run();

        // Python's `keys = self.sampling_keys(sampling or {})`.
        let no_keys = Sampling::default();
        let sampling = pass.sampling.map(sampling_from_map).unwrap_or(no_keys);
        let keys = sampling_keys(&sampling).unwrap_or_default();
        let eos_ids = self.eos_ids();

        // The per-request figures (Python's `self.progress`/`self.last`), reset like the solo path:
        // the engine-level progress figures are this run's from now on.
        let mut progress = PromptProgress::default();
        let mut last = RunState::default();
        {
            let mut figs = self.run_figs.lock().unwrap_or_else(|e| e.into_inner());
            figs.progress = None;
            figs.prefill_tok_s_mean = None;
        }

        let (ids, text) = match &mut pass.prompt {
            PassPrompt::Text(text) => (Vec::new(), Some(&mut **text)),
            PassPrompt::Ids(ids) => (ids.iter().map(|&id| i64::from(id)).collect(), None),
        };

        let mut request = BatchRequest {
            ids,
            text,
            keys,
            max_new: pass.cap,
            embeddings: pass.embeddings,
            session: pass.session,
            pin_session: pass.pin_session,
            eos_ids,
            progress: &mut progress,
            last: &mut last,
            // The slot stamps (`slot_hint`/`stamp_slot`) are a later slice; the batched path
            // tolerates their absence.
            stamps: None,
        };

        // The engine's answers to the batched path's liveness questions (Python's `self.gen`,
        // `self.alive()`, `self.death_note()`, `self.batch_progress`). A restart swaps the run under
        // the generation check (the EngineControl port), so `is_current` reads true until then.
        let is_current = || true;
        let alive = || run.alive();
        let death_note = || self.death_note();
        let batch_progress = || run.state().lock().unwrap_or_else(|e| e.into_inner()).batch_progress;
        let ctx = BatchCtx {
            run: &run,
            slots: &self.slots,
            slots_cv: &self.slots_cv,
            ctl: &self.ctl,
            prompt_lock: &self.prompt_lock,
            slot_drafts: &self.slot_drafts,
            gen: &self.gen,
            is_current: &is_current,
            alive: &alive,
            death_note: &death_note,
            batch_progress: &batch_progress,
            silence_s: ENGINE_SILENCE_S,
            info: &self.info,
            max_context: self.max_context() as i64,
            run_figs: &self.run_figs,
        };

        let outcome = generate_batched(&ctx, &mut request, pass.cancel, pass.stop_soon, emit);
        // The request borrows `last`/`progress`/the prompt; release them before the figures below
        // rebind `last` (the solo path moves its request into `generate_once`, which drops them).
        drop(request);

        // Persist the run's figures exactly as the solo path does (Python's `_parse_done` rebinds
        // `self.last`, and the engine-level progress figures are the run's).
        let mut figs = self.run_figs.lock().unwrap_or_else(|e| e.into_inner());
        if last.last_gen > 0 {
            figs.last_gen += 1;
            let mut state = last;
            state.last_gen = figs.last_gen;
            figs.last = Some(state);
        }
        figs.progress = progress.progress;
        figs.prefill_tok_s_mean = progress.prefill_tok_s_mean;
        figs.prompt_state = progress.prompt_progress();
        outcome
    }
}

/// The `batch_slots` INFO fact as a slot count — 0 when the engine stated none or it does not
/// parse. Python's `self.batch`, set from the same fact at READY (`process.py:441-448`).
pub(super) fn batch_from_info(info: &HashMap<String, String>) -> usize {
    info.get("batch_slots")
        .and_then(|slots| slots.parse().ok())
        .unwrap_or(0)
}

/// Spawn `engine_bin --serve <args>` and wait for its READY line.
///
/// `cwd` is the engine's working directory (the config's directory, so relative paths such as the expert
/// profile resolve); `None` inherits the server's. `log` is the engine's log file path
/// (Python's `self.log_path`, `process.py:296`), kept for the `log_path` seam and the start
/// errors; `None` runs the engine without one — its stderr then rides the log ring. The log file
/// itself — the rotation, the stamped writer and the narrator that fills `load_status` — lands
/// with that port. The engine's stderr is piped into `logs` as `eng` (Python's `err_pump` feeding
/// `ProcessEngine.stderr_sink`); its stdout is the protocol channel.
pub async fn start(
    engine_bin: &Path,
    args: &[String],
    cwd: Option<&Path>,
    log: Option<&Path>,
    logs: Arc<crate::logbuf::LogBuffer>,
    env: Option<&BTreeMap<String, String>>,
) -> Result<Engine, String> {
    let Spawned {
        mut child,
        stdin,
        stdout_rx,
    } = spawn_engine(engine_bin, args, cwd, Arc::clone(&logs), env).await?;

    let mut receiver = stdout_rx;
    let (max_context, can_stop, info) = match wait_for_ready(&mut receiver).await {
        Ok(values) => values,
        Err(message) => {
            // Python's `_abort_start(kill=True)` on a start that never reached READY
            // (`process.py:369`): end the child that never came up, so a retry — the first start's
            // or a restart's — starts a fresh one.
            let _ = child.start_kill();
            let _ = tokio::time::timeout(ABORT_START_TIMEOUT, child.wait()).await;
            return Err(message);
        }
    };

    // Python's `_activate` (process.py:476-491): the engine's slot bookkeeping starts from the
    // batch this start-up reported (`self.batch`, process.py:448), on its first generation.
    let batch = batch_from_info(&info);
    Ok(Engine {
        request_lock: Arc::new(Mutex::new(())),
        stdin: Arc::new(Mutex::new(Some(stdin))),
        stdout_rx: Arc::new(Mutex::new(Some(receiver))),
        child: Arc::new(Mutex::new(Some(child))),
        max_context: Arc::new(AtomicU64::new(max_context)),
        can_stop: Arc::new(AtomicBool::new(can_stop)),
        info: Arc::new(std::sync::Mutex::new(info)),
        known_ctx: Arc::new(AtomicU64::new(max_context)),
        spawn: Arc::new(SpawnConfig {
            engine_bin: engine_bin.to_path_buf(),
            args: args.to_vec(),
            cwd: cwd.map(PathBuf::from),
            log: log.map(PathBuf::from),
            env: env.cloned(),
        }),
        logs: Arc::clone(&logs),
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
    })
}

/// Construct an unloaded `Engine` for `--lazy` startup: spawns no process, holds no VRAM or pipe
/// fds, and starts on the first request via `ensure_loaded` -> `restart()`.
pub fn unloaded(
    engine_bin: &Path,
    args: &[String],
    cwd: Option<&Path>,
    log: Option<&Path>,
    logs: Arc<crate::logbuf::LogBuffer>,
    env: Option<&BTreeMap<String, String>>,
) -> Engine {
    Engine {
        request_lock: Arc::new(Mutex::new(())),
        stdin: Arc::new(Mutex::new(None)),
        stdout_rx: Arc::new(Mutex::new(None)),
        child: Arc::new(Mutex::new(None)),
        max_context: Arc::new(AtomicU64::new(0)),
        can_stop: Arc::new(AtomicBool::new(false)),
        info: Arc::new(std::sync::Mutex::new(HashMap::new())),
        known_ctx: Arc::new(AtomicU64::new(0)),
        spawn: Arc::new(SpawnConfig {
            engine_bin: engine_bin.to_path_buf(),
            args: args.to_vec(),
            cwd: cwd.map(PathBuf::from),
            log: log.map(PathBuf::from),
            env: env.cloned(),
        }),
        logs,
        sleep_lock: Arc::new(std::sync::Mutex::new(())),
        asleep: Arc::new(AtomicBool::new(false)),
        parked: Arc::new(std::sync::Mutex::new(None)),
        restore_s: Arc::new(AtomicU64::new(0.0f64.to_bits())),
        silent_note: Arc::new(std::sync::Mutex::new(None)),
        ended: Arc::new(AtomicBool::new(true)),
        unloaded: Arc::new(AtomicBool::new(true)),
        run_figs: Arc::new(std::sync::Mutex::new(RunFigures::default())),
        load_status: Arc::new(std::sync::Mutex::new(Map::new())),
        restart_retry_s: Arc::new(AtomicU64::new(RESTART_RETRY_S.to_bits())),
        gen: Arc::new(AtomicU64::new(0)),
        console: Arc::new(ConsoleLines::new()),
        slots: Arc::new(std::sync::Mutex::new(SlotState::new(0, 1))),
        slots_cv: Arc::new(Condvar::new()),
        ctl: Arc::new(Ctl::new()),
        prompt_lock: Arc::new(std::sync::Mutex::new(())),
        slot_drafts: Arc::new(std::sync::Mutex::new(HashMap::new())),
        shared_run: Arc::new(std::sync::Mutex::new(None)),
        rt: Arc::new(tokio::runtime::Handle::current()),
    }
}

/// Drain the engine's stderr into the log ring as `eng`, one `logs.add` per line, until the pipe
/// closes. Python's `err_pump` (serve/engine/process.py) feeding `ProcessEngine.stderr_sink`, which
/// server.py sets to `lambda line: logs.add("eng", line)`.
pub fn spawn_stderr_pump<R>(stderr: R, logs: Arc<crate::logbuf::LogBuffer>)
where
    R: tokio::io::AsyncRead + Unpin + Send + 'static,
{
    tokio::spawn(async move {
        // Read bytes and decode lossily, NOT `.lines()`: `.lines()` returns `Err` for a line that
        // is not valid UTF-8, and the old `Err(_) => break` ended the pump for the rest of the
        // engine's life — one stray byte (a partial multi-byte character, binary progress output)
        // lost every stderr line after it. Python launches the engine with `errors="replace"`
        // (serve/engine/process.py), so a bad line is recorded with replacement characters and the
        // pump keeps going.
        let mut reader = BufReader::new(stderr);
        let mut line: Vec<u8> = Vec::new();
        loop {
            line.clear();
            match reader.read_until(b'\n', &mut line).await {
                Ok(0) => break, // EOF: the pipe closed.
                Ok(_) => {
                    // Strip at most one trailing newline sequence, as `.lines()` did.
                    let mut text = String::from_utf8_lossy(&line).into_owned();
                    if text.ends_with('\n') {
                        text.pop();
                        if text.ends_with('\r') {
                            text.pop();
                        }
                    }
                    logs.add("eng", &text);
                }
                Err(_) => break,
            }
        }
    });
}

impl Engine {
    /// Send a GENT payload and return a receiver of the engine's answer.
    ///
    /// The request is serialized behind [`Engine::request_lock`]: while this generation is in flight, other
    /// callers' payloads queue (the engine produces one completion at a time). The receiver yields
    /// [`GenEvent::Token`]s as they arrive, then exactly one [`GenEvent::Done`] or [`GenEvent::Err`].
    /// Dropping the receiver early (a client that left) stops the events but lets the engine finish; the
    /// lock is released as soon as the engine reports DONE or ERR.
    #[allow(dead_code)] // old direct-engine path, replaced by the prepare/run seams; regression tests still exercise it.
    pub fn generate(&self, payload: &str) -> mpsc::UnboundedReceiver<GenEvent> {
        let engine = self.clone();
        let payload = payload.to_string();
        let (sender, receiver) = mpsc::unbounded_channel();
        tokio::spawn(async move {
            run_request(&engine, &payload, sender).await;
        });
        receiver
    }

    /// Ask the engine to end the request in flight (best-effort; a no-op if the engine ignores STOP).
    ///
    /// Takes only the stdin lock, so it reaches the engine even while a generation holds the read loop.
    #[allow(dead_code)] // old direct-engine path, replaced by the prepare/run seams; regression tests still exercise it.
    pub async fn stop(&self) {
        let mut guard = self.stdin.lock().await;
        if let Some(stdin) = guard.as_mut() {
            let _ = stdin.write_all(STOP_COMMAND.as_bytes()).await;
            let _ = stdin.flush().await;
        }
    }

    /// Ask the engine to end, then leave it to be reaped. Best-effort; used on shutdown.
    #[allow(dead_code)] // staged: the server-exit lifecycle calls this once the handler's shutdown path is wired.
    pub async fn shutdown(&self) {
        {
            let mut guard = self.stdin.lock().await;
            if let Some(stdin) = guard.as_mut() {
                let _ = stdin.write_all(QUIT_COMMAND.as_bytes()).await;
                let _ = stdin.shutdown().await;
            }
        }
        let mut guard = self.child.lock().await;
        if let Some(child) = guard.as_mut() {
            let _ = tokio::time::timeout(QUIT_TIMEOUT, child.wait()).await;
        }
    }
}
