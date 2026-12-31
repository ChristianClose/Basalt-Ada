#[allow(unused_imports)]
use super::*;

/// `min_free_vram_mib` check).
pub(super) const FREE_VRAM_WAIT_S: f64 = 15.0;
/// Python's `WAKE_VRAM_WAIT_S`: the window a wake waits for memory just released elsewhere.
pub(super) const WAKE_VRAM_WAIT_S: f64 = 15.0;
/// The half-second poll between VRAM-free readings (`time.sleep(0.5)`).
pub(super) const VRAM_WAIT_BEAT: Duration = Duration::from_millis(500);
/// The stand-in for Python's indefinite `with self.fifo:` in `load()`: the single turn of a
/// single-stream engine can be held by a whole generation, so the wait is generous rather than
/// bounded; a timeout here is unreachable in practice. Shared with the media encoder
/// (`ServiceCore::encode_items`), which likewise waits for the single turn under `with self.fifo:`.
pub(crate) const LOAD_FIFO_TIMEOUT: Duration = Duration::from_secs(86_400);
/// Python's `SLEEP_RAM_MARGIN_MIB` (`service_load.py`): the RAM left free once the GPU state is in
/// host memory.
pub const SLEEP_RAM_MARGIN_MIB: i64 = 8192;
/// Python's `trim(wait=2.0)`: the window a trim waits for the single turn (and the control lines).
pub(crate) const TRIM_FIFO_WAIT_S: f64 = 2.0;
/// Python's `_vram_worker`: the window each attempt waits for the turn (`_apply_vram(0.2)`), and the
/// sleep between failed attempts (`time.sleep(0.05)`).
pub(super) const VRAM_WORKER_WAIT_S: f64 = 0.2;
pub(super) const VRAM_WORKER_BEAT_S: f64 = 0.05;

impl<T: CoreTokenizer + ControlSource + DetokSource> ServiceCore<T> {
    /// `require_more_samplers` in `serve/service_load.py`: a sampler `--more-samplers` did not turn
    /// on is refused rather than served without it. The `Err` carries the refusal (Python's
    /// `ValueError`); the handler turns it into the 400.
    pub fn require_more_samplers(&self, req: &Map<String, Value>) -> Result<(), String> {
        let on = more_samplers_on(req);
        if !on.is_empty() && !self.more_samplers {
            // Python's `", ".join(on) + ": start the server with --more-samplers on"`.
            Err(format!("{}: start the server with --more-samplers on", on.join(", ")))
        } else {
            Ok(())
        }
    }

    /// `require_grammar` in `serve/service_load.py`: a JSON response format the engine would not
    /// enforce is refused rather than silently served as free text. The `Err` carries the refusal
    /// (Python's `ValueError`); the handler turns it into the 400.
    pub fn require_grammar(&self, response_format: Option<&Value>) -> Result<(), String> {
        if unenforced(self.grammar, response_format) {
            Err(
                "response_format json_schema and json_object (structured output) need grammar enabled \
                 on this server; start it without --no-grammar, or send strict: true"
                    .to_string(),
            )
        } else {
            Ok(())
        }
    }

    /// `grammar_for` in `serve/service_load.py`: the engine request's `grammar` value
    /// ([`grammar_spec`](crate::grammar::grammar_spec)); `None` when the engine cannot take it. The
    /// `Err` is grammar_spec's (an active `json_schema` format's `'schema'` KeyError).
    #[allow(clippy::too_many_arguments)]
    pub fn grammar_for(
        &self,
        tools: Option<&[Value]>,
        tool_choice: Option<&Value>,
        raw_tools: Option<&Value>,
        response_format: Option<&Value>,
        parallel: bool,
    ) -> Result<Option<Value>, String> {
        if !self.grammar_engine {
            return Ok(None);
        }
        grammar_spec(self.grammar, tools, tool_choice, raw_tools, response_format, parallel)
    }
}

pub(super) fn run_before_load_hook(cmd: &str, timeout: Duration) -> Result<(), String> {
    let mut child = std::process::Command::new("sh")
        .arg("-c")
        .arg(cmd)
        .stdin(std::process::Stdio::null())
        .spawn()
        .map_err(|e| e.to_string())?;
    let deadline = std::time::Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(_status)) => return Ok(()),
            Ok(None) => {
                if std::time::Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("timed out after {:.0} s", timeout.as_secs_f64()));
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(e) => return Err(e.to_string()),
        }
    }
}

pub(crate) struct LoadSnapshot {
    pub(crate) model: String,
    pub(crate) engine: Arc<dyn crate::service_core::EngineFacts>,
    pub(crate) vision: Option<Arc<Mutex<crate::vision::Vision>>>,
    pub(crate) stopping: Arc<std::sync::atomic::AtomicBool>,
    pub(crate) before_load: Option<String>,
    pub(crate) min_free_vram_mib: i64,
    pub(crate) gpu_index: i64,
    pub(crate) booting: bool,
    pub(crate) start_tries: Option<i64>,
    pub(crate) vram_reserve: Option<i64>,
}

pub(crate) fn vision_down_of(vision: Option<&Arc<Mutex<crate::vision::Vision>>>) -> bool {
    let Some(vision) = vision else {
        return false;
    };
    !vision.lock().unwrap_or_else(|e| e.into_inner()).alive()
}

pub(super) fn restart_vision_of(vision: Option<&Arc<Mutex<crate::vision::Vision>>>) {
    if vision_down_of(vision) {
        println!("[server] restarting the vision encoder");
        if let Some(vision) = vision {
            vision.lock().unwrap_or_else(|e| e.into_inner()).restart();
        }
    }
}

pub(super) fn free_vram_mib_of(gpu_index: i64) -> Option<u64> {
    let nv = Nvml::new(gpu_index.max(0) as u32);
    if !nv.ok() {
        return None;
    }
    let (_total, free, _used) = nv.memory_info()?;
    Some(free >> 20)
}

pub(super) fn wake_vram_check_of(parked: Option<&HashMap<u32, u64>>) -> Option<String> {
    let parked = match parked {
        Some(p) if !p.is_empty() => p,
        _ => return None,
    };
    let deadline = now() + WAKE_VRAM_WAIT_S;
    loop {
        let mut short: HashMap<u32, (u64, u64)> = HashMap::new();
        for (g, need) in parked {
            if let Some(free) = vram::free_mib(*g) {
                if free < *need {
                    short.insert(*g, (*need, free));
                }
            }
        }
        if short.is_empty() {
            return None;
        }
        if now() >= deadline {
            let gpus: Vec<u32> = short.keys().copied().collect();
            let held = vram::holders(Some(&gpus), None);
            let what: Vec<String> = short
                .iter()
                .map(|(g, (n, f))| format!("GPU {g} needs {n} MiB and has {f} MiB free"))
                .collect();
            let mut out = what.join("; ");
            if !held.is_empty() {
                out.push_str(&format!("; held by {held}"));
            }
            out.push_str(" - the model stays asleep until that is free");
            return Some(out);
        }
        std::thread::sleep(VRAM_WAIT_BEAT);
    }
}

pub(super) fn wake_engine_of(
    engine: &Arc<dyn crate::service_core::EngineFacts>,
    vram_reserve: Option<i64>,
) -> Result<bool, ServerFailure> {
    let t = now();
    let check = |parked: Option<&HashMap<u32, u64>>| -> Option<String> { wake_vram_check_of(parked) };
    match engine.wake(&check) {
        Err(ServerFailure::WakeBlocked(e)) => {
            println!("[server] error: the model cannot wake: {e}");
            Err(ServerFailure::GpuBusy(format!("the model cannot wake: {e}")))
        }
        Err(e) => {
            let log = engine.log_path();
            match log {
                Some(log) => println!("[server] warning: waking the model failed ({e}); loading it again now, log {log}"),
                None => println!("[server] warning: waking the model failed ({e}); loading it again now"),
            }
            Ok(false)
        }
        Ok(()) => {
            println!(
                "[server] model awake in {:.1} s (driver restore {:.1} s)",
                now() - t,
                engine.restore_s()
            );
            if let Some(reserve) = vram_reserve {
                if let Err(e) = engine.apply_vram_reserve(reserve) {
                    println!("[server] warning: VRAM reserve of {reserve} MiB not applied ({e})");
                }
            }
            Ok(true)
        }
    }
}

pub(crate) fn run_ensure_loaded_body(snap: &LoadSnapshot) -> Result<(), ServerFailure> {
    if snap.stopping.load(Ordering::SeqCst) {
        return Err(ServerFailure::EngineDied("the server is stopping".into()));
    }
    let woke = if !snap.engine.asleep() {
        true
    } else {
        wake_engine_of(&snap.engine, snap.vram_reserve)?
    };
    if snap.engine.alive().unwrap_or(true) {
        restart_vision_of(snap.vision.as_ref());
        return Ok(());
    }
    if let Some(cmd) = &snap.before_load {
        println!("[server] before_load: {cmd}");
        if let Err(e) = run_before_load_hook(cmd, Duration::from_secs(120)) {
            println!("[server] warning: before_load command failed ({e}), loading anyway");
        }
    }
    snap.engine.reap()?;
    if snap.min_free_vram_mib > 0 {
        let mut free = free_vram_mib_of(snap.gpu_index);
        let deadline = now() + FREE_VRAM_WAIT_S;
        while free.is_some() && free.unwrap() < snap.min_free_vram_mib as u64 && now() < deadline {
            std::thread::sleep(VRAM_WAIT_BEAT);
            free = free_vram_mib_of(snap.gpu_index);
        }
        if free.is_some_and(|free| free < snap.min_free_vram_mib as u64) {
            let free = free.unwrap_or(0);
            let gpus = [snap.gpu_index.max(0) as u32];
            let held = vram::holders(Some(&gpus), None);
            let tail = if held.is_empty() { String::new() } else { format!("; held by {held}") };
            return Err(ServerFailure::GpuBusy(format!(
                "the GPU is in use by another program: {free} MiB of VRAM free, the model needs {} (min_free_vram_mib){tail} - it stays unloaded until that is free",
                snap.min_free_vram_mib
            )));
        }
    }
    restart_vision_of(snap.vision.as_ref());
    if snap.stopping.load(Ordering::SeqCst) {
        return Err(ServerFailure::EngineDied("the server is stopping".into()));
    }
    let again = snap.engine.known_ctx() != 0;
    if again && woke {
        if snap.engine.unloaded() {
            println!("[server] loading the model again");
        } else {
            let mut note = snap.engine.death_note();
            if note.is_empty() {
                note = match snap.engine.exit_code() {
                    Some(code) => format!("the engine stopped (exit code {code})"),
                    None => "the engine stopped (exit code None)".to_string(),
                };
            }
            match snap.engine.log_path() {
                Some(log) => println!("[server] warning: {note}, restarting it, log {log}"),
                None => println!("[server] warning: {note}, restarting it"),
            }
        }
    }
    let tries = if snap.booting { Some(1) } else { snap.start_tries };
    match snap.engine.restart(tries) {
        Ok(()) => {}
        Err(ServerFailure::EngineStartError { message, log, .. }) => {
            println!("[server] error: {} did not load: {message}", snap.model);
            if let Some(log) = log.as_deref() {
                println!("[server] engine log: {log}");
            }
            return Err(ServerFailure::EngineStartError {
                message,
                log,
                shown: true,
            });
        }
        Err(e) => return Err(e),
    }
    if again {
        println!("[server] engine running again");
    }
    if let Some(reserve) = snap.vram_reserve {
        if let Err(e) = snap.engine.apply_vram_reserve(reserve) {
            println!("[server] warning: VRAM reserve of {reserve} MiB not applied ({e})");
        }
    }
    Ok(())
}

/// Runs `ensure_loaded` without holding `core.lock()`, assuming the caller either holds `core.fifo`
/// or runs concurrently in batch mode. Slow-path reloads/wakes are serialised on `core.load_lock`
/// (lock order: `load_lock -> core`) so concurrent batch requests never double-restart the engine,
/// while `/health`, `/status`, `/metrics`, and `load_progress` never stall behind a 30-90s reload.
pub(crate) fn ensure_loaded_shared<T: CoreTokenizer + ControlSource + DetokSource>(
    core_arc: &Arc<Mutex<ServiceCore<T>>>,
) -> Result<(), ServerFailure> {
    struct LoadStateGuard<'a, T: CoreTokenizer + ControlSource + DetokSource> {
        core: &'a Arc<Mutex<ServiceCore<T>>>,
        kind: LoadKind,
        active: bool,
    }
    impl<T: CoreTokenizer + ControlSource + DetokSource> Drop for LoadStateGuard<'_, T> {
        fn drop(&mut self) {
            if self.active {
                let mut core = self.core.lock().unwrap_or_else(|e| e.into_inner());
                core.set_load_state(false, self.kind);
            }
        }
    }

    let load_lock = {
        let core = core_arc.lock().unwrap();
        if core.external_sleep {
            return Err(ServerFailure::GpuBusy(
                "the model was put to sleep externally; POST /wake before using it".into(),
            ));
        }
        if let Some(e) = &core.boot_error {
            return Err(ServerFailure::EngineStartError {
                message: e.message().to_string(),
                log: e.log().map(str::to_string),
                shown: e.shown(),
            });
        }
        if core.loaded() && !vision_down_of(core.vision.as_ref()) && !core.engine.asleep() {
            return Ok(());
        }
        Arc::clone(&core.load_lock)
    };

    let _load_guard = load_lock.lock().unwrap_or_else(|e| e.into_inner());
    let (kind, snap, on_loaded, early) = {
        let mut core = core_arc.lock().unwrap();
        if core.external_sleep {
            (
                LoadKind::Weights,
                None,
                None,
                Some(Err(ServerFailure::GpuBusy(
                    "the model was put to sleep externally; POST /wake before using it".into(),
                ))),
            )
        } else if let Some(e) = &core.boot_error {
            (
                LoadKind::Weights,
                None,
                None,
                Some(Err(ServerFailure::EngineStartError {
                    message: e.message().to_string(),
                    log: e.log().map(str::to_string),
                    shown: e.shown(),
                })),
            )
        } else if core.loaded() && !vision_down_of(core.vision.as_ref()) && !core.engine.asleep() {
            (LoadKind::Weights, None, None, Some(Ok(())))
        } else {
            let kind = if core.engine.asleep() {
                LoadKind::Wake
            } else {
                LoadKind::Weights
            };
            core.set_load_state(true, kind);
            (kind, Some(core.load_snapshot()), core.on_loaded.clone(), None)
        }
    };
    if let Some(res) = early {
        return res;
    }
    let mut state_guard = LoadStateGuard {
        core: core_arc,
        kind,
        active: true,
    };
    let snap = snap.expect("load snapshot");
    let out = run_ensure_loaded_body(&snap);
    {
        let mut core = core_arc.lock().unwrap();
        core.set_load_state(false, kind);
        state_guard.active = false;
        match &out {
            Ok(()) => {
                core.last_request_at = Some(crate::service_core::now());
            }
            Err(e) => {
                if core.booting {
                    let kept = match e {
                        ServerFailure::EngineStartError { .. } => e.clone(),
                        other => ServerFailure::EngineStartError {
                            message: other.message().to_string(),
                            log: None,
                            shown: false,
                        },
                    };
                    core.boot_error = Some(kept);
                }
            }
        }
    }
    if out.is_ok() {
        if let Some(f) = on_loaded {
            f();
        }
    }
    out
}

/// The model lifecycle: the load/wake/ensure cluster and its helpers — the rest of
/// `serve/service_load.py` (`ServiceLoad`) that the request gates above only precede. The engine's
/// lifecycle commands are defaulted seams on [`EngineFacts`](crate::service_core::EngineFacts); the
/// production `impl` lands with p4-engine-control.
///
/// Python's tests are the authority; the mirrors are in this module's test block.
impl<T: CoreTokenizer + ControlSource + DetokSource> ServiceCore<T> {
    pub(crate) fn load_snapshot(&self) -> LoadSnapshot {
        LoadSnapshot {
            model: self.model.clone(),
            engine: Arc::clone(&self.engine),
            vision: self.vision.clone(),
            stopping: Arc::clone(&self.stopping),
            before_load: self.before_load.clone(),
            min_free_vram_mib: self.min_free_vram_mib,
            gpu_index: self.gpu_index,
            booting: self.booting,
            start_tries: self.start_tries,
            vram_reserve: self.vram_reserve,
        }
    }

    pub(crate) fn set_load_state(&mut self, loading: bool, kind: LoadKind) {
        self.loading = loading;
        self.load_kind = kind;
        let kind_u8 = if kind == LoadKind::Wake { 1 } else { 0 };
        self.load_state.1.store(kind_u8, Ordering::Release);
        self.load_state.0.store(loading, Ordering::Release);
    }

    /// Python's `_vision_down`: the vision encoder is attached but its process died.
    pub fn vision_down(&self) -> bool {
        vision_down_of(self.vision.as_ref())
    }

    pub(super) fn restart_vision_if_down(&self) {
        restart_vision_of(self.vision.as_ref());
    }

    /// Python's `free_vram_mib`: free VRAM on the first GPU from NVML; None when unreadable (nothing
    /// is then refused).
    pub fn free_vram_mib(&self) -> Option<u64> {
        free_vram_mib_of(self.gpu_index)
    }

    /// Python's `stop`: shutdown has begun, a request still in flight no longer restarts the engine.
    pub fn stop(&self) {
        self.stopping.store(true, std::sync::atomic::Ordering::SeqCst);
        let mut stopped = self.stop_cv.0.lock().unwrap_or_else(|e| e.into_inner());
        *stopped = true;
        self.stop_cv.1.notify_all();
    }

    /// Python's `load_progress`: the running load — `{"kind": "weights" | "wake", and for weights
    /// "percent", "gib"}` from the engine's log, else None.
    pub fn load_progress(&self) -> Option<Map<String, Value>> {
        if !self.loading {
            return None;
        }
        let mut out = Map::new();
        out.insert("kind".into(), Value::String(self.load_kind.as_str().to_string()));
        if self.load_kind == LoadKind::Weights {
            // Python's `(getattr(self.engine, "load_status", None) or {})`.
            if let Some(status) = self.engine.load_status() {
                for (k, v) in status {
                    out.insert(k, v);
                }
            }
        }
        Some(out)
    }

    /// The server-window line for an engine that ended mid-request (Python's `_say_died`'s `why`).
    /// Split from the print so the wording is testable without capturing stdout.
    pub fn died_line(&self, e: &ServerFailure) -> String {
        let note = self.engine.death_note();
        let log = self.engine.log_path();
        let msg = e.message();
        // Python's `if note and note in str(e): why = str(e) else f"{e}: {note}" if note else str(e)`.
        let why = if !note.is_empty() && msg.contains(&note) {
            msg.to_string()
        } else if !note.is_empty() {
            format!("{msg}: {note}")
        } else {
            msg.to_string()
        };
        match log {
            Some(log) => format!("[server] warning: {why} (the next request restarts it, log {log})"),
            None => format!("[server] warning: {why} (the next request restarts it)"),
        }
    }

    /// Python's `_say_died`: print the server-window line for an engine that ended mid-request.
    pub fn say_died(&self, e: &ServerFailure) {
        println!("{}", self.died_line(e));
    }

    /// Python's `_wake_vram_check`: whether the VRAM a sleeping engine's state needs is free again on
    /// each card; None if so (or unknown), else who holds it.
    pub fn wake_vram_check(&self, parked: Option<&HashMap<u32, u64>>) -> Option<String> {
        wake_vram_check_of(parked)
    }

    /// Python's `_wake`: wake a sleeping engine (caller holds the fifo).
    pub fn wake_engine(&self) -> Result<bool, ServerFailure> {
        wake_engine_of(&self.engine, self.vram_reserve)
    }

    /// Python's `_ensure_loaded`: the load/wake body (caller holds the fifo).
    pub(super) fn ensure_loaded_body(&mut self) -> Result<(), ServerFailure> {
        let snap = self.load_snapshot();
        run_ensure_loaded_body(&snap)
    }

    /// Python's `ensure_loaded`: start the engine if it is not running, after the before_load hook and
    /// the VRAM check. Caller holds the fifo.
    pub fn ensure_loaded(&mut self) -> Result<(), ServerFailure> {
        if self.external_sleep {
            return Err(ServerFailure::GpuBusy(
                "the model was put to sleep externally; POST /wake before using it".into(),
            ));
        }
        if let Some(e) = &self.boot_error {
            return Err(ServerFailure::EngineStartError {
                message: e.message().to_string(),
                log: e.log().map(str::to_string),
                shown: e.shown(),
            });
        }
        if self.loaded() && !self.vision_down() && !self.engine.asleep() {
            return Ok(());
        }
        let kind = if self.engine.asleep() { LoadKind::Wake } else { LoadKind::Weights };
        self.set_load_state(true, kind);
        let snap = self.load_snapshot();
        let out = run_ensure_loaded_body(&snap);
        self.set_load_state(false, kind);
        match out {
            Ok(()) => {
                if let Some(f) = &self.on_loaded {
                    f();
                }
                self.last_request_at = Some(now());
                Ok(())
            }
            Err(e) => {
                if self.booting {
                    let kept = match &e {
                        ServerFailure::EngineStartError { .. } => e.clone(),
                        other => ServerFailure::EngineStartError {
                            message: other.message().to_string(),
                            log: None,
                            shown: false,
                        },
                    };
                    self.boot_error = Some(kept);
                }
                Err(e)
            }
        }
    }
}
