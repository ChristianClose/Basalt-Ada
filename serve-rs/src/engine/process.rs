#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// The engine process
// ---------------------------------------------------------------------------

/// The run figures the generate bridge persists when a run ends — Python's engine-level `last`,
/// `progress` and `prefill_tok_s_mean` plus its thread-local `tl.state`, which this engine-level
/// seam reports as the latest run's. One lock: Python's GIL serialises these reads and writes for
/// free; here it is explicit.
#[derive(Debug, Default)]
pub(crate) struct RunFigures {
    /// Python's `self.last` (`process.py:337`): the most recent DONE's figures — the run's
    /// [`RunState`]; `None` until the first run completes (Python's `{}` reads as "no run yet").
    pub(super) last: Option<RunState>,
    /// The durable rebind counter for `last`: Python rebinds `self.last` on every DONE, and the
    /// service's staleness check compares generations (`service_finish`'s `before_gen` against
    /// `fresh.last_gen`). Each completed run stamps the next generation onto what it persists.
    pub(super) last_gen: u64,
    /// Python's `self.progress` (`process.py:343`): the engine-level `(read, total)` of the last
    /// PP/PL line of any request; `None` until a run has read a prompt.
    pub(super) progress: Option<(i64, i64)>,
    /// Python's `self.prefill_tok_s_mean` (`process.py:342`): the engine-level prefill mean from
    /// the last PL line; `None` until a run has stated one.
    pub(super) prefill_tok_s_mean: Option<f64>,
    /// Python's `tl.state` (`process.py:244`'s thread-local, exposed as `engine.prompt_progress()`):
    /// the latest run's prompt-read state. Python keeps it thread-local — the request thread's own
    /// read — so a read during a pass sees the previous pass's state until the pass completes; the
    /// engine-level seam reports the latest run's. Empty until a PP/PL/RESUME line fills it.
    pub(super) prompt_state: ProgressState,
    /// Python's `tl.windows` (`process.py:203-213`): the batch windows of the engine run in
    /// progress, counted from its `BT` lines. The batched path counts them (`_count_window` on a
    /// `BT` line, `process_batch.py:461`) and resets them at a run's start (`_reset_windows`,
    /// `process_batch.py:29`) — that port lands with the batched path. A solo engine never
    /// counts: [`EngineFacts::window_stats`] then reads `(0, 0)`, the `getattr` default Python's
    /// own solo engine returns.
    pub(super) windows: i64,
    /// Python's `tl.tokens` (`process.py:203-213`): the tokens those windows hold. Same story.
    pub(super) tokens: i64,
}

impl RunFigures {
    /// Python's `EngineBatch._count_window` (`process_batch.py:461`): a `BT` line delivered
    /// `tokens` tokens — one more window of the batched run in progress, holding `tokens`.
    pub(crate) fn count_window(&mut self, tokens: i64) {
        self.windows += 1;
        self.tokens += tokens;
    }

    /// Python's `EngineBatch._reset_windows` (`process_batch.py:29`): a request's batched run
    /// starts, so the windows counted so far are no longer the run in progress'.
    pub(crate) fn reset_windows(&mut self) {
        self.windows = 0;
        self.tokens = 0;
    }

    /// Python's `self.progress = None` (`process_batch.py:27`): a batched request's start clears the
    /// engine-level progress figure, so a concurrent `/slots` read sees the new request's first PP/PL
    /// line and not the previous request's.
    pub(crate) fn reset_progress(&mut self) {
        self.progress = None;
    }
}

/// Python's `self.spawn` (`process.py:293`): the spawn configuration kept "to start it again" —
/// the engine's binary, its arguments and its working directory. `restart` re-launches from it.
#[derive(Clone)]
pub(super) struct SpawnConfig {
    pub(super) engine_bin: PathBuf,
    pub(super) args: Vec<String>,
    pub(super) cwd: Option<PathBuf>,
    /// Python's `child_env` (vision.py:919-927) for this engine: the environment overrides the
    /// child spawns with — a pool replica's CUDA view and RAM-table share token (server.py:770's
    /// replicas carry `gpu`/`ram_table_share` per card). `None` inherits the server's
    /// environment untouched, which is every non-pool engine's start.
    pub(super) env: Option<BTreeMap<String, String>>,
    /// Python's `self.log_path` (`process.py:296`): the engine's log file path, `None` when the
    /// engine runs without one — its stderr then rides the log ring. The log file itself — the
    /// rotation, the stamped writer and the narrator that fills `load_status` — lands with that
    /// port; this engine keeps the path the way Python's constructor does.
    pub(super) log: Option<PathBuf>,
}

/// A failed start during a restart, with Python's `EngineStartError`'s two halves: the reason, and
/// whether the program could not be started at all (Python's `self.proc is None` after `_launch`'s
/// `OSError`, `process.py:403` — `process.py:680`: a retry cannot help).
pub(super) struct StartFailure {
    pub(super) message: String,
    pub(super) proc_none: bool,
}

/// A running engine process. Cloning is cheap (an `Arc` bump) and hands out another handle to the same
/// process, so request handlers can hold a stable reference without borrowing shared state across awaits.
///
/// The locks are deliberately separate: `request_lock` serializes generations, `stdin` is locked only for
/// the brief payload write so STOP/QUIT stay reachable mid-request, and `stdout_rx` is locked for the
/// duration of the request in flight (which already holds `request_lock`, so there is no contention).
#[derive(Clone)]
pub struct Engine {
    /// Serializes generation requests: the engine produces one completion at a time.
    pub(super) request_lock: Arc<Mutex<()>>,
    /// The engine's stdin (`None` while unloaded before first `--lazy` start).
    pub(super) stdin: Arc<Mutex<Option<ChildStdin>>>,
    /// The post-READY engine stdout lines, fed by the lifetime reader task (`None` while unloaded).
    pub(super) stdout_rx: Arc<Mutex<Option<mpsc::Receiver<EngineLine>>>>,
    /// The child process, for shutdown (`None` while unloaded).
    pub(super) child: Arc<Mutex<Option<Child>>>,
    /// The context size the engine reported at READY (Python's `self.max_context`,
    /// `process.py:365`): zeroed before every launch and stated by the new READY. Python's
    /// configured `--max-context` value (`process.py:334`) feeds `configured_ctx`, which the
    /// panel reads — that port lands with the panel's.
    pub(super) max_context: Arc<AtomicU64>,
    /// Whether the engine honours STOP mid-request (Python's `self.can_stop`, `process.py:336`):
    /// False before every launch, stated by the new READY's `stop` word.
    pub(super) can_stop: Arc<AtomicBool>,
    /// The engine's `INFO` facts (Python's `self.info`): emptied before every launch and gathered
    /// from the new start-up's INFO lines. A restart restores the preserved facts over it
    /// (`_restart`'s `setdefault` loop, `process.py:676`).
    pub(super) info: Arc<std::sync::Mutex<HashMap<String, String>>>,
    /// Python's `self.known_ctx` (`process.py:467`): the context the engine stated when it last
    /// came up — it "survives a failed restart", so a restart that fails still reads the old
    /// context (the service's `again` check). Set at every activation, never reset by `_start`.
    pub(super) known_ctx: Arc<AtomicU64>,
    /// Python's `self.spawn` (`process.py:293`): the spawn configuration kept to start the engine
    /// again — `restart` re-launches from it.
    pub(super) spawn: Arc<SpawnConfig>,
    /// The server's log ring the engine's stderr feeds as `eng` (Python's `stderr_sink`, which
    /// server.py sets). A restart's child feeds the same ring.
    pub(super) logs: Arc<crate::logbuf::LogBuffer>,
    /// Python's `self.load_status` (`process_run.py:29`): the running load's progress from the
    /// engine's log — the narrator fills it through `note_load` (`process_run.py:42`) while the
    /// weights load, and `_restart` resets it (`process.py:670`). This engine runs without a log
    /// file (its stderr rides the log ring), so the narrator never fills it and it reads the empty
    /// dict Python's `log=None` engine carries.
    pub(super) load_status: Arc<std::sync::Mutex<Map<String, Value>>>,
    /// Python's `RESTART_RETRY_S` (`process.py:658`), as f64 bits: the seconds between `restart()`
    /// tries. A field so a test can shorten it, exactly as Python's lifecycle tests patch the
    /// class attribute.
    pub(super) restart_retry_s: Arc<AtomicU64>,
    /// Python's `sleep_lock` (`process.py:300`): the lifecycle exchanges — sleep, wake, unload,
    /// close, discard — run one at a time. Python's lock is reentrant (discard takes it, then
    /// unload, then close); this port models that reentrancy with locked inner methods, so the
    /// lock itself is plain.
    pub(super) sleep_lock: Arc<std::sync::Mutex<()>>,
    /// Python's `asleep` (`process_control.py:288`): the engine gave its VRAM back and is parked.
    pub(super) asleep: Arc<AtomicBool>,
    /// Python's `parked` (`process_control.py:289`): the VRAM the driver moved out of each card at
    /// sleep ({gpu: MiB}), handed to wake's vram_check; None where NVML could not read it.
    pub(super) parked: Arc<std::sync::Mutex<Option<HashMap<u32, u64>>>>,
    /// Python's `restore_s` (`process_control.py:301`): the seconds the driver's state restore
    /// took, as f64 bits.
    pub(super) restore_s: Arc<AtomicU64>,
    /// Python's `silent_note` (`process_control.py:309`): why the engine last ended silently — the
    /// death note the service prints.
    pub(super) silent_note: Arc<std::sync::Mutex<Option<String>>>,
    /// Python's `ended` (`process.py:452`): the engine is over — a retirement, a failed wake, a close.
    pub(super) ended: Arc<AtomicBool>,
    /// Python's `unloaded` (`process.py:631`): the engine was explicitly unloaded, not crashed — the
    /// load path tells the two apart.
    pub(super) unloaded: Arc<AtomicBool>,
    /// The run figures the generate bridge persists when a run ends (Python's engine-level
    /// `last`/`progress`/`prefill_tok_s_mean` and its thread-local `tl.state`).
    pub(super) run_figs: Arc<std::sync::Mutex<RunFigures>>,
    /// Python's `self.gen` (`process.py:302`): the engine process's generation. Python increments it
    /// at every activation (`_activate`, `process.py:497`); this engine is constructed once its
    /// process is up, so it starts at 1, and a restart (the wider EngineControl port) would bump it.
    pub(super) gen: Arc<AtomicU64>,
    /// Python's `engine._run.console` (`process_run.py:32`, reached through `_run_field("console")`,
    /// `process.py:172`): the console the slot table, the metrics and the Prometheus snapshot read
    /// their per-slot and per-expert figures from. Python keeps it on the engine's cached run, so it
    /// accumulates across requests; this engine's run is per-request, so the console lives here and
    /// the per-request reader feeds it (a line that arrives between requests waits in the stdout
    /// channel for the next request's reader, exactly as this engine's TRACE/CACHE lines do).
    pub(super) console: Arc<ConsoleLines>,
    /// The engine's slot bookkeeping — Python's `EngineSlots` state (`slot_busy`, `slot_held`,
    /// `waiting`, `admission`, ...), a mixin on `ProcessEngine`, so it lives on the engine object;
    /// `_activate` rebuilds the per-slot arrays per generation (`process.py:476-491`).
    /// [`SlotState`] is the ported pure half: [`EngineFacts::queue_depth`] answers from it, and
    /// the batched path (a later slice) drives it against the engine's pipe.
    pub(super) slots: Arc<std::sync::Mutex<SlotState>>,
    /// Python's `self.slot_cv` (`process_slots.py`): the condition variable the slot bookkeeping
    /// waits on — the batched path's control waits and slot releases block on it and notify it.
    pub(super) slots_cv: Arc<Condvar>,
    /// Python's `self.ctl` (`process_slots.py`): the control-line semaphore — one request holds the
    /// engine's control lines at a time (`_take_control`/`_release_control`).
    pub(super) ctl: Arc<Ctl>,
    /// Python's `self.prompt_lock` (`process_batch.py`): serialises holding a prompt on the engine.
    pub(super) prompt_lock: Arc<std::sync::Mutex<()>>,
    /// Python's `self.slot_drafts` (`process_batch.py`): the per-slot draft counts, keyed by slot.
    pub(super) slot_drafts: Arc<std::sync::Mutex<HashMap<usize, SlotDrafts>>>,
    /// The engine's shared batch run (Python's `self._run` on a batched engine): one persistent run
    /// with `batch` slot queues, created on the first batched request ([`Engine::batch_run`]) and
    /// fed by a lifetime reader for the engine's whole life. `None` on a solo engine, whose
    /// requests build a fresh run each.
    pub(super) shared_run: Arc<std::sync::Mutex<Option<Arc<EngineRun>>>>,
    /// The server's tokio runtime, captured at [`start`]. Every engine seam that reaches the async
    /// child has to cross onto a runtime, and the threads that call them are not all runtime
    /// workers: the telemetry sampler's, the VRAM worker's and the park guard's are bare threads
    /// with no runtime context of their own. [`Engine::block_on_server`] is the one crossing; this
    /// handle is what lets it bridge from those threads instead of panicking on `Handle::current()`
    /// with "there is no reactor running". Python's engine methods cross nothing at all.
    pub(super) rt: Arc<tokio::runtime::Handle>,
}

impl Engine {
    /// The context size the engine reported at READY (Python's `self.max_context`).
    pub fn max_context(&self) -> u64 {
        self.max_context.load(Ordering::SeqCst)
    }

    /// Whether the engine honours STOP mid-request (Python's `self.can_stop`).
    pub fn can_stop(&self) -> bool {
        self.can_stop.load(Ordering::SeqCst)
    }

    /// The engine's `INFO` facts (Python's `self.info`); service reads go through [`EngineFacts::info`].
    #[allow(dead_code)]
    pub fn info(&self) -> HashMap<String, String> {
        self.info.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// The engine's batch slots: the `batch_slots` INFO fact it reported at start-up (0 when it did
    /// not: one request at a time). Mirrors `ProcessEngine.batch`, which `serve/engine/process.py`
    /// sets from the same fact at start-up; the INFO facts arrive as strings, so this parses the one
    /// that is a slot count.
    pub fn batch(&self) -> usize {
        batch_from_info(&self.info.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// Whether the engine takes text prompts (Python's truthy `self.info.get("text_prompt")`, which
    /// the engine states as `INFO text_prompt=1`). An engine that does not state it takes ids only, and
    /// a text prompt resolves to ids before it is sent.
    pub(super) fn takes_text_prompt(&self) -> bool {
        match self
            .info
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get("text_prompt")
        {
            Some(value) => match value.parse::<i64>() {
                Ok(count) => count != 0,
                // A non-numeric fact is Python's truthy non-empty string.
                Err(_) => !value.is_empty(),
            },
            None => false,
        }
    }

    /// Cross onto the server's runtime and block on `work`, from whichever kind of thread this is.
    ///
    /// The engine's child is tokio-async, so every seam that reaches it has to name a runtime, and
    /// the threads that call these seams are not all runtime workers: the telemetry sampler's, the
    /// VRAM worker's and the park guard's are bare threads with no runtime context of their own. A
    /// worker blocks in place, yielding itself so the lifetime reader and the per-request feeder
    /// keep driving the engine while the exchange waits; a bare thread enters the handle [`start`]
    /// captured in [`Engine::rt`] and blocks on it, instead of panicking on `Handle::current()`
    /// with "there is no reactor running". Python's engine methods cross nothing at all —
    /// `proc.poll()`, `proc.pid` — so this is the tokio crossing that stands in for both kinds of
    /// caller.
    ///
    /// The `work` receives the handle to block on; its return value must not borrow it. On a bare
    /// thread the handle's context is entered as well, so a `work` that reaches the async child
    /// through `Handle::current()` of its own accord — [`Engine::generate_blocking`] does — finds a
    /// runtime there instead of panicking.
    pub(super) fn block_on_server<T>(&self, work: impl FnOnce(&tokio::runtime::Handle) -> T) -> T {
        match tokio::runtime::Handle::try_current() {
            Ok(_) => tokio::task::block_in_place(|| work(&tokio::runtime::Handle::current())),
            Err(_) => {
                let _entered = self.rt.enter();
                work(&self.rt)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The synchronous engine seam: the production `EngineFacts::generate` bridge
//
// `engine_solo::generate_once` is synchronous — it writes the prompt under `EngineRun`'s write lock
// and blocks on the run's line queues (Condvars) — while the resident `Engine` carries tokio-async
// pipes. The bridge reconciles the two the way the vision encoder's seam already does (`impl
// VisionEngine for Engine`): a synchronous adapter drives one `block_on` per pipe access on the
// runtime worker (or blocking thread) the service calls it from, and a task drains the lifetime
// reader's stdout channel into the run's queues — the role Python's reader thread plays
// (`process.py`'s `start_reader` filling `EngineRun`'s queues). The run is per request, so its
// queues never carry a previous request's lines.
// ---------------------------------------------------------------------------

/// The engine's stdin as a synchronous writer: [`EngineRun::write_stdin`] holds the run's write lock
/// and writes through this while the engine's pipe is tokio-async, so each write drives one `block_on`
/// around the async write and flush. The caller is a runtime worker or a blocking thread, as the
/// vision encoder's seam's is.
pub(super) struct EngineStdin {
    pub(super) stdin: Arc<Mutex<Option<ChildStdin>>>,
}

impl Write for EngineStdin {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        tokio::runtime::Handle::current().block_on(async {
            let mut guard = self.stdin.lock().await;
            let Some(stdin) = guard.as_mut() else {
                return Err(io::Error::new(io::ErrorKind::BrokenPipe, "the engine is not running"));
            };
            stdin.write_all(buf).await?;
            stdin.flush().await?;
            Ok(buf.len())
        })
    }

    fn flush(&mut self) -> io::Result<()> {
        // The write flushes; there is no separate buffer to drain.
        Ok(())
    }
}

/// The engine's child as an [`EngineProc`]: liveness and shutdown over the tokio child, each query
/// driving one `block_on`. Python's `EngineRun.proc` — `proc.poll()` for [`EngineProc::alive`],
/// `terminate`/`kill`/`wait` for the rest. `start_kill` ends the child; the engine honours QUIT/STOP
/// on its own protocol, so this is the server ending a wedged engine, not a normal stop.
pub(super) struct EngineChildProc {
    pub(super) child: Arc<Mutex<Option<Child>>>,
}

/// Poll `child.try_wait()` under brief lock holds so concurrent `Engine::alive()` (from `/health`)
/// never blocks for 20-60s behind a slow shutdown/restart wait.
pub(super) async fn wait_child_exit(
    child: &Arc<Mutex<Option<Child>>>,
    budget: Duration,
) -> Option<std::process::ExitStatus> {
    let deadline = tokio::time::Instant::now() + budget;
    loop {
        {
            let mut guard = child.lock().await;
            let Some(proc) = guard.as_mut() else {
                return None;
            };
            match proc.try_wait() {
                Ok(Some(status)) => return Some(status),
                Ok(None) => {}
                Err(_) => return None,
            }
        }
        let now = tokio::time::Instant::now();
        if now >= deadline {
            return None;
        }
        tokio::time::sleep((deadline - now).min(Duration::from_millis(10))).await;
    }
}

/// Like [`wait_child_exit`], returning `true` when the child has exited (or is absent / unwaitable).
pub(super) async fn wait_child_exited(
    child: &Arc<Mutex<Option<Child>>>,
    budget: Duration,
) -> bool {
    let deadline = tokio::time::Instant::now() + budget;
    loop {
        {
            let mut guard = child.lock().await;
            let Some(proc) = guard.as_mut() else {
                return true;
            };
            match proc.try_wait() {
                Ok(Some(_)) | Err(_) => return true,
                Ok(None) => {}
            }
        }
        let now = tokio::time::Instant::now();
        if now >= deadline {
            return false;
        }
        tokio::time::sleep((deadline - now).min(Duration::from_millis(10))).await;
    }
}

impl EngineProc for EngineChildProc {
    fn alive(&self) -> bool {
        tokio::runtime::Handle::current().block_on(async {
            matches!(
                self.child.lock().await.as_mut().map(Child::try_wait),
                Some(Ok(None))
            )
        })
    }

    /// Ends the child without ever blocking: `start_kill` is itself non-blocking, so the only thing
    /// that could wait is the child lock. Unlike the sync-only queries around it, this is also
    /// called from async tasks (the stdout feeders end a wedged engine on a fatal verifier line),
    /// where `Handle::block_on` panics with "cannot start a runtime from within a runtime". If the
    /// lock is held (e.g. by a `wait`), the kill is handed to a task that takes it when it frees up.
    fn terminate(&self) {
        if let Ok(mut guard) = self.child.try_lock() {
            if let Some(child) = guard.as_mut() {
                let _ = child.start_kill();
            }
            return;
        }
        let child = Arc::clone(&self.child);
        tokio::runtime::Handle::current().spawn(async move {
            if let Some(child) = child.lock().await.as_mut() {
                let _ = child.start_kill();
            }
        });
    }

    fn kill(&self) {
        self.terminate();
    }

    fn wait(&self, timeout: Duration) -> bool {
        tokio::runtime::Handle::current()
            .block_on(wait_child_exited(&self.child, timeout))
    }
}
