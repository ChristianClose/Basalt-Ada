#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// The restart ladder (Python's `_start`/`_activate`/`_restart`, `process.py:325-697`)
//
// Python's `restart` closes the engine and starts it again: a start that exits before READY is
// retried, for the GPU/RAM the dead engine holds to be released. The launch half
// (`spawn_engine`) is the start-up half of [`start`] and Python's `_launch`; `relaunch` is
// `_start`'s reset plus `_activate`; `restart_body` is `_restart`. `starting`/`loading` (Python's
// `prepare()` 503 flags) and the `slot_cv` notify that wakes the requests waiting through the
// restart have no seam in this port — the service's own flags answer the 503, and the batched
// path's admission is what waits on `slot_cv` — so only the engine's own state resets here.
// ---------------------------------------------------------------------------

/// The child a launch produced: the process, its stdin, and the lifetime reader's channel.
pub(super) struct Spawned {
    pub(super) child: Child,
    pub(super) stdin: ChildStdin,
    pub(super) stdout_rx: mpsc::Receiver<EngineLine>,
}

/// Python's `flag_value` (`serve/engine/flags.py:10`): the word after the last `flag`; `None` when
/// absent or when no word follows.
pub(super) fn flag_value<'a>(words: &'a [String], flag: &str) -> Option<&'a str> {
    words
        .iter()
        .rposition(|word| word == flag)
        .and_then(|index| words.get(index + 1))
        .map(String::as_str)
}

/// Python's `flag_int` (`serve/engine/flags.py:16`): the whole number after the last `flag`; `None`
/// when absent or when the word is not one (`8k`) — the engine refuses that value by name, so the
/// server must not stop on it first.
pub(super) fn flag_int(words: &[String], flag: &str) -> Option<i64> {
    flag_value(words, flag)?.parse().ok()
}

/// The child's exit code the way Python's `Popen.wait()` returns it (`returncode`): the exit code,
/// or the negative signal that ended it on a signal death.
pub(super) fn py_exit_status(status: &std::process::ExitStatus) -> i64 {
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        match status.code() {
            Some(code) => i64::from(code),
            None => -i64::from(status.signal().unwrap_or(0)),
        }
    }
    #[cfg(not(unix))]
    {
        status.code().map(i64::from).unwrap_or(-1)
    }
}

/// The launch half of a start (Python's `_launch`, `process.py:394`): spawn
/// `engine_bin --serve <args>`, take the pipes, and start the stderr pump and the lifetime stdout
/// reader. The `Err` is Python's `EngineStartError` for a program that could not be started
/// (`_launch`'s `OSError` path, `process.py:403`): the process stays None, so a restart's retry
/// cannot help.
pub(super) async fn spawn_engine(
    engine_bin: &Path,
    args: &[String],
    cwd: Option<&Path>,
    logs: Arc<crate::logbuf::LogBuffer>,
    env: Option<&BTreeMap<String, String>>,
) -> Result<Spawned, String> {
    let rt = tokio::runtime::Handle::current();
    let spawn_once = || {
        let mut command = std::process::Command::new(engine_bin);
        command
            .arg("--serve")
            .args(args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        if let Some(dir) = cwd {
            command.current_dir(dir);
        }
        if let Some(env) = env {
            // Python's `child_env` overrides (vision.py:919-927) on the inherited environment: a pool
            // replica's CUDA view (`CUDA_VISIBLE_DEVICES`) and RAM-table share token.
            command.envs(env);
        }
        crate::lifeline::configure_child(&mut command);
        let rt = rt.clone();
        crate::lifeline::run_on_anchor(move || {
            let _entered = rt.enter();
            tokio::process::Command::from(command).spawn()
        })
    };

    // ETXTBSY ("Text file busy", os error 26): the engine binary was just written by this
    // process, and the kernel has not finished releasing the write reference on it yet — the
    // release is deferred past the write's close, so an immediate exec can still see the file
    // busy. Give the kernel a moment and retry, a few times at most.
    let mut spawned = spawn_once();
    for _ in 1..5 {
        #[cfg(unix)]
        let busy = matches!(&spawned, Err(e) if e.raw_os_error() == Some(libc::ETXTBSY));
        #[cfg(not(unix))]
        let busy = false;
        if !busy {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
        spawned = spawn_once();
    }
    let mut child = spawned.map_err(|e| format!("could not start {}: {e}", engine_bin.display()))?;
    let stdout = child.stdout.take().ok_or("engine stdout was not piped")?;
    let stdin = child.stdin.take().ok_or("engine stdin was not piped")?;
    let stderr = child.stderr.take().ok_or("engine stderr was not piped")?;

    // The engine's stderr feeds the log ring as `eng` for the lifetime of the process (Python's
    // `err_pump` + `ProcessEngine.stderr_sink`). It ends when the engine exits and the pipe closes.
    spawn_stderr_pump(stderr, logs.clone());

    // One task drains the engine's stdout into a channel for the lifetime of the process. During start-up
    // `wait_for_ready` consumes it up to READY; afterwards the same task keeps feeding the channel and the
    // request in flight reads from it (see `Engine::generate`).
    let (sender, receiver) = mpsc::channel::<EngineLine>(ENGINE_LINE_CHANNEL_CAPACITY);
    tokio::spawn(async move {
        let mut reader = BufReader::new(stdout).lines();
        loop {
            match reader.next_line().await {
                Ok(Some(line)) => {
                    if sender.send(parse_line(&line)).await.is_err() {
                        break;
                    }
                }
                Ok(None) | Err(_) => {
                    let _ = sender.send(EngineLine::Eof).await;
                    break;
                }
            }
        }
    });

    Ok(Spawned {
        child,
        stdin,
        stdout_rx: receiver,
    })
}

impl Engine {
    /// Python's `_start` + `_activate` (`process.py:325`, `:465`) for a restart: reset the
    /// engine's state to a fresh run, launch the engine again, wait for its READY, and activate
    /// it — the new generation's facts, the bumped generation, the STATS line. The `Err` carries
    /// Python's `EngineStartError` reason and whether the program could not be started at all
    /// (Python's `self.proc is None` — a retry cannot help, `process.py:680`).
    pub(super) async fn relaunch(&self) -> Result<(), StartFailure> {
        // Python's `_start` reset (process.py:327-343): a fresh run — the engine not loaded, the
        // figures of the run that ended cleared, and the run's state reset. `unloaded` is `lazy`
        // (`False` here: a restart loads); the new `EngineRun`'s fresh `load_status`
        // (`process_run.py:29`) and cleared `silent_note` (27) are the engine's.
        self.asleep.store(false, Ordering::SeqCst);
        *self.parked.lock().unwrap_or_else(|e| e.into_inner()) = None;
        self.restore_s.store(0.0f64.to_bits(), Ordering::SeqCst);
        *self.silent_note.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *self.load_status.lock().unwrap_or_else(|e| e.into_inner()) = Map::new();
        {
            let mut figs = self.run_figs.lock().unwrap_or_else(|e| e.into_inner());
            // Python: `self.last = {}`, `self.prefill_tok_s_mean = None`, `self.progress = None`
            // (process.py:337-343). The durable rebind counter (`last_gen`) is this port's own:
            // the counter it stamps must outlive the run it stamped.
            figs.last = None;
            figs.progress = None;
            figs.prefill_tok_s_mean = None;
        }
        self.unloaded.store(false, Ordering::SeqCst);
        // Python: `self.max_context = 0` before the launch (`process.py:365`) — the configured
        // `--max-context` value (334) feeds `configured_ctx`, which the panel reads; that port
        // lands with the panel's. The new READY states the engine's own context below.
        self.max_context.store(0, Ordering::SeqCst);
        self.can_stop.store(false, Ordering::SeqCst);
        *self.info.lock().unwrap_or_else(|e| e.into_inner()) = HashMap::new();

        // The launch (Python's `_launch` + the lifetime reader): the new child is the engine's
        // from now on, before READY (Python: `with self.slot_cv: self.proc = proc`, `process.py:401`).
        let Spawned {
            child,
            stdin,
            stdout_rx,
        } = match spawn_engine(
            &self.spawn.engine_bin,
            &self.spawn.args,
            self.spawn.cwd.as_deref(),
            Arc::clone(&self.logs),
            self.spawn.env.as_ref(),
        )
        .await
        {
            Ok(spawned) => spawned,
            // Python: `_launch`'s `OSError` — `self.proc` stays None; a retry cannot help.
            Err(message) => return Err(StartFailure { message, proc_none: true }),
        };
        {
            *self.child.lock().await = Some(child);
            *self.stdin.lock().await = Some(stdin);
            *self.stdout_rx.lock().await = Some(stdout_rx);
        }

        // Python's `_wait_ready` (process.py:416): the new engine's start-up lines.
        let (max_context, can_stop, info) = {
            let mut guard = self.stdout_rx.lock().await;
            let receiver = guard.as_mut().expect("stdout_rx just installed");
            match wait_for_ready(receiver).await {
                Ok(values) => values,
                Err(message) => {
                    // Python's `_abort_start(kill=True)` (process.py:369/451): the start-up lines
                    // ended without READY — end the child that never came up, so the retry starts
                    // a fresh one. The engine is over until the next activation.
                    self.abort_start().await;
                    return Err(StartFailure {
                        message,
                        proc_none: false,
                    });
                }
            }
        };

        // Python's `_activate` (process.py:465): the engine's state for its new generation.
        // `known_ctx` survives a failed restart (467); the facts the new start-up gathered stand.
        self.max_context.store(max_context, Ordering::SeqCst);
        self.can_stop.store(can_stop, Ordering::SeqCst);
        *self.info.lock().unwrap_or_else(|e| e.into_inner()) = info;
        self.known_ctx.store(max_context, Ordering::SeqCst);
        // Python: the asked-vs-granted words (469-474) — "a solo engine has no batch_slots word
        // but can still serve one request" (`self.batch or 1`).
        let asked = flag_int(&self.spawn.args, "--max-running").unwrap_or(0);
        if asked != 0 {
            let batch = self.batch();
            let granted = batch.max(1);
            let mut info = self.info.lock().unwrap_or_else(|e| e.into_inner());
            info.insert("batch_slots_asked".to_string(), asked.to_string());
            info.insert("batch_slots_granted".to_string(), granted.to_string());
            if granted as i64 != asked {
                let runs = if batch != 0 {
                    batch.to_string()
                } else {
                    "one".to_string()
                };
                println!(
                    "[server] warning: {asked} running requests asked, the engine runs {runs}"
                );
            }
        }
        // Python's `_activate` (process.py:475-491): `self.ran_slots = self.batch or 1` and a
        // fresh generation's slot arrays, sized by the batch the new start-up reported
        // (`self.batch`, set from the new READY's `batch_slots` fact, process.py:448). The
        // waiters and the admission queue belong to the server across restarts (process.py:298:
        // "Waiters and their locks belong to the server, including across failed launch
        // attempts"; they are `__init__`-set at 304-309 and `_activate` never touches them), so
        // only the per-slot arrays are rebuilt here. The `SlotState`'s `gen` moves with the
        // engine's, so a slot hint from the previous engine does not survive the restart.
        {
            let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
            let batch = self.batch();
            slots.gen = self.gen.load(Ordering::SeqCst) as usize + 1;
            slots.batch = batch;
            slots.order = (0..batch).collect();
            slots.busy = vec![false; batch];
            slots.held = vec![0; batch];
            slots.used = vec![0.0; batch];
            slots.epoch = vec![0; batch];
            slots.cancelled = vec![false; batch];
            slots.owner = HashMap::new();
            slots.thread = vec![None; batch];
        }
        // Python: `with self.slot_cv: self.ended = False; ...; self.gen += 1` (494-497).
        self.ended.store(false, Ordering::SeqCst);
        self.gen.fetch_add(1, Ordering::SeqCst);
        // Python's `_activate` tail (498-503): the console's figures from now on — a best-effort
        // STATS line; an engine that will not take it is not this call's problem. The first
        // activation (`start`) does not write it yet — that rides with the batched path, whose
        // console figures the STATS line switches on.
        {
            let mut guard = self.stdin.lock().await;
            if let Some(stdin) = guard.as_mut() {
                let _ = stdin.write_all(b"STATS\n").await;
                let _ = stdin.flush().await;
            }
        }
        Ok(())
    }

    /// Python's `_abort_start` (`process.py:451`): the engine is over — a start that never reached
    /// READY — and the child that never came up is ended (best effort, 5 s) so a retry starts a
    /// fresh one. Python's `self._run.release()` — the run's reader shutdown — lands with the run's
    /// port; this engine's lifetime reader ends when the child's pipe closes.
    pub(super) async fn abort_start(&self) {
        self.ended.store(true, Ordering::SeqCst);
        let mut guard = self.child.lock().await;
        if let Some(child) = guard.as_mut() {
            let _ = child.start_kill();
            let _ = tokio::time::timeout(ABORT_START_TIMEOUT, child.wait()).await;
        }
    }

    /// Python's `_restart` (`process.py:665`): close the engine, then try to start it again — a
    /// start that exits before READY is retried `tries` times, `RESTART_RETRY_S` apart, for the
    /// GPU/RAM the dead engine holds to be released. A start error whose program could not be
    /// started at all (the spawn failed — Python's `self.proc is None`) is raised as it is; an
    /// engine still releasing after its exit wait is `EngineStuck`; the last try's error, and an
    /// engine that refused its settings (`SETTINGS_REFUSED_EXIT` — so would a retry), are raised as
    /// they are. The preserved INFO facts — every non-`batch_slots` one ("a solo start omits
    /// batch_slots and a full grant omits the reason for a reduction", `process.py:666`) — are
    /// restored over the new engine's with `setdefault`, exactly as Python's does.
    pub(super) async fn restart_body(&self, tries: i64) -> Result<(), ServerFailure> {
        // Python: `info = {k: v for k, v in self.info.copy().items()
        //          if not k.startswith("batch_slots")}`.
        let preserved: HashMap<String, String> = self
            .info
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|(key, _)| !key.starts_with("batch_slots"))
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        // Python: `self.starting = True` (prepare() answers 503 meanwhile) and
        // `self.loading, self.load_status = True, {}` — `starting`/`loading` have no seam in this
        // port (the service's own flags answer the 503); the load status reset is the engine's.
        *self.load_status.lock().unwrap_or_else(|e| e.into_inner()) = Map::new();
        // Python: `self.close()` — the engine is over before it starts again; its `EngineStuck`
        // (a child still releasing) is this call's, as Python's propagates out of the `try`.
        self.close_locked().await.map_err(ServerFailure::EngineStuck)?;
        for attempt in 0..tries {
            match self.relaunch().await {
                Ok(()) => {
                    // Python: `for key, value in info.items(): self.info.setdefault(key, value)` —
                    // the preserved facts stand where the new engine states none.
                    let mut info = self.info.lock().unwrap_or_else(|e| e.into_inner());
                    for (key, value) in &preserved {
                        info.entry(key.clone()).or_insert_with(|| value.clone());
                    }
                    return Ok(());
                }
                Err(failure) if failure.proc_none => {
                    // Python: `if self.proc is None: raise` — the program could not be started: a
                    // retry cannot help.
                    return Err(ServerFailure::EngineStartError {
                        message: failure.message,
                        log: self.spawn.log.as_ref().map(|path| path.display().to_string()),
                        shown: false,
                    });
                }
                Err(failure) => {
                    // Python: `self.proc.wait(timeout=60)` — the dead child's exit is waited for,
                    // so the retry does not race the GPU/RAM release.
                    let status = {
                        let mut guard = self.child.lock().await;
                        match guard.as_mut() {
                            Some(child) => match tokio::time::timeout(EXIT_WAIT_TIMEOUT, child.wait()).await {
                                Ok(Ok(status)) => Some(status),
                                // Python: `except (TimeoutExpired, OSError): pass`, then
                                // `if self.proc.poll() is None: raise EngineStuck(...)`.
                                _ => None,
                            },
                            None => None,
                        }
                    };
                    let Some(status) = status else {
                        return Err(ServerFailure::EngineStuck(
                            "the engine is still releasing GPU/RAM; retry starting after it exits"
                                .to_string(),
                        ));
                    };
                    let code = py_exit_status(&status);
                    if attempt + 1 == tries || code == crate::errors::SETTINGS_REFUSED_EXIT as i64 {
                        // Python: `if i == tries - 1 or self.proc.returncode ==
                        // SETTINGS_REFUSED_EXIT: raise` — refused its settings: so would a retry.
                        return Err(ServerFailure::EngineStartError {
                            message: failure.message,
                            log: self.spawn.log.as_ref().map(|path| path.display().to_string()),
                            shown: false,
                        });
                    }
                    // Python: the warning, then the wait for the GPU/RAM to be released. Its
                    // `{RESTART_RETRY_S:g}` renders as Rust's Display for the same value
                    // (15.0 prints 15 in both).
                    let retry_s = f64::from_bits(self.restart_retry_s.load(Ordering::SeqCst));
                    println!(
                        "[server] warning: the engine did not start (try {} of {}): {}; retrying in {} s",
                        attempt + 1, tries, failure.message, retry_s
                    );
                    tokio::time::sleep(Duration::from_secs_f64(retry_s)).await;
                }
            }
        }
        // Python: `for i in range(tries)` with `tries == 0` runs no try at all — the engine is
        // closed and nothing is raised.
        Ok(())
    }
}
