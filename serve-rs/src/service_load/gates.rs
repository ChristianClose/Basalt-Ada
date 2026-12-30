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

/// The model lifecycle: the load/wake/ensure cluster and its helpers — the rest of
/// `serve/service_load.py` (`ServiceLoad`) that the request gates above only precede. The engine's
/// lifecycle commands are defaulted seams on [`EngineFacts`](crate::service_core::EngineFacts); the
/// production `impl` lands with p4-engine-control.
///
/// Python's tests are the authority; the mirrors are in this module's test block.
impl<T: CoreTokenizer + ControlSource + DetokSource> ServiceCore<T> {
    /// Python's `_vision_down`: the vision encoder is attached but its process died.
    pub fn vision_down(&self) -> bool {
        let Some(vision) = self.vision.as_ref() else {
            return false;
        };
        !vision.lock().unwrap_or_else(|e| e.into_inner()).alive()
    }

    pub(super) fn restart_vision_if_down(&self) {
        if self.vision_down() {
            println!("[server] restarting the vision encoder");
            if let Some(vision) = self.vision.as_ref() {
                vision.lock().unwrap_or_else(|e| e.into_inner()).restart();
            }
        }
    }

    /// Python's `free_vram_mib`: free VRAM on the first GPU from NVML; None when unreadable (nothing
    /// is then refused).
    pub fn free_vram_mib(&self) -> Option<u64> {
        let nv = Nvml::new(self.gpu_index.max(0) as u32);
        if !nv.ok() {
            return None;
        }
        let (_total, free, _used) = nv.memory_info()?;
        Some(free >> 20)
    }

    /// Python's `stop`: shutdown has begun, a request still in flight no longer restarts the engine.
    pub fn stop(&self) {
        self.stopping.store(true, std::sync::atomic::Ordering::SeqCst);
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
    /// each card; None if so (or unknown), else who holds it. `parked` maps each card's gpu index to
    /// the MiB its state needs. The driver restores the state at its old addresses, so each card's
    /// memory has to be there as it was.
    pub fn wake_vram_check(&self, parked: Option<&HashMap<u32, u64>>) -> Option<String> {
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
                // Python's `"; ".join(f"GPU {g} needs {n} MiB and has {f} MiB free" ...)`.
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

    /// Python's `_wake`: wake a sleeping engine (caller holds the fifo). `Ok(false)`: the wake failed
    /// and the engine was ended, so the caller loads it again at once, with no wait; the one line here
    /// says so. `Err(GpuBusy)`: nothing was touched, it stays asleep until the memory is free.
    pub fn wake_engine(&self) -> Result<bool, ServerFailure> {
        let t = now();
        let check = |parked: Option<&HashMap<u32, u64>>| -> Option<String> { self.wake_vram_check(parked) };
        match self.engine.wake(&check) {
            // Python's `except WakeBlocked`: nothing was touched, it stays asleep.
            Err(ServerFailure::WakeBlocked(e)) => {
                println!("[server] error: the model cannot wake: {e}");
                Err(ServerFailure::GpuBusy(format!("the model cannot wake: {e}")))
            }
            // Python's `except (ValueError, EngineDied)`: the wake failed, load it again. Any other
            // Err stands in for those two (they both take this path).
            Err(e) => {
                let log = self.engine.log_path();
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
                    self.engine.restore_s()
                );
                // Python's reapply of a POST /v1/vram that came while it slept.
                if let Some(reserve) = self.vram_reserve {
                    if let Err(e) = self.engine.apply_vram_reserve(reserve) {
                        println!("[server] warning: VRAM reserve of {reserve} MiB not applied ({e})");
                    }
                }
                Ok(true)
            }
        }
    }

    /// Python's `_ensure_loaded`: the load/wake body (caller holds the fifo).
    pub(super) fn ensure_loaded_body(&mut self) -> Result<(), ServerFailure> {
        if self.stopping.load(std::sync::atomic::Ordering::SeqCst) {
            return Err(ServerFailure::EngineDied("the server is stopping".into()));
        }
        // Python's `woke = asleep is not True or self._wake()`: a running engine is already woke.
        let woke = if !self.engine.asleep() {
            true
        } else {
            self.wake_engine()?
        };
        if self.loaded() {
            self.restart_vision_if_down();
            return Ok(());
        }
        if let Some(cmd) = &self.before_load {
            println!("[server] before_load: {cmd}");
            if let Err(e) = run_before_load_hook(cmd, Duration::from_secs(120)) {
                println!("[server] warning: before_load command failed ({e}), loading anyway");
            }
        }
        // Python's `reap = getattr(engine, "reap", None); if callable(reap): reap()`. The Rust engine
        // always has reap (the trait default is a no-op), so it is always called; an EngineStuck is
        // genuinely still exiting and propagates (Python's honest answer).
        self.engine.reap()?;
        if self.min_free_vram_mib > 0 {
            let mut free = self.free_vram_mib();
            // Python's 15s window: memory just released elsewhere may take a moment.
            let deadline = now() + FREE_VRAM_WAIT_S;
            while free.is_some() && free.unwrap() < self.min_free_vram_mib as u64 && now() < deadline {
                std::thread::sleep(VRAM_WAIT_BEAT);
                free = self.free_vram_mib();
            }
            if free.is_some_and(|free| free < self.min_free_vram_mib as u64) {
                let free = free.unwrap_or(0);
                let gpus = [self.gpu_index.max(0) as u32];
                let held = vram::holders(Some(&gpus), None);
                let tail = if held.is_empty() { String::new() } else { format!("; held by {held}") };
                return Err(ServerFailure::GpuBusy(format!(
                    "the GPU is in use by another program: {free} MiB of VRAM free, the model needs {} (min_free_vram_mib){tail} - it stays unloaded until that is free",
                    self.min_free_vram_mib
                )));
            }
        }
        // first: a GPU encoder takes its VRAM before the engine sizes its cache
        self.restart_vision_if_down();
        if self.stopping.load(std::sync::atomic::Ordering::SeqCst) {
            // shutdown began while the hook or the VRAM wait ran
            return Err(ServerFailure::EngineDied("the server is stopping".into()));
        }
        // Python's `again = bool(known_ctx)`: a first load says nothing, the load bars do.
        let again = self.engine.known_ctx() != 0;
        if again && woke {
            // (nor the load after a failed wake: _wake said it)
            if self.engine.unloaded() {
                println!("[server] loading the model again");
            } else {
                let mut note = self.engine.death_note();
                if note.is_empty() {
                    note = match self.engine.exit_code() {
                        Some(code) => format!("the engine stopped (exit code {code})"),
                        None => "the engine stopped (exit code None)".to_string(),
                    };
                }
                match self.engine.log_path() {
                    Some(log) => println!("[server] warning: {note}, restarting it, log {log}"),
                    None => println!("[server] warning: {note}, restarting it"),
                }
            }
        }
        // Python's `tries = 1 if self.booting else self.start_tries`; `restart(tries) if tries else restart()`.
        let tries = if self.booting { Some(1) } else { self.start_tries };
        match self.engine.restart(tries) {
            Ok(()) => {}
            Err(ServerFailure::EngineStartError { message, log, .. }) => {
                // a line, not a traceback; the router does not print it again
                println!("[server] error: {} did not load: {message}", self.model);
                if let Some(log) = log.as_deref() {
                    println!("[server] engine log: {log}");
                }
                // Python's `e.shown = True`: the swap does not print the same engine error twice.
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
        // reapply the last reserve
        if let Some(reserve) = self.vram_reserve {
            if let Err(e) = self.engine.apply_vram_reserve(reserve) {
                println!("[server] warning: VRAM reserve of {reserve} MiB not applied ({e})");
            }
        }
        Ok(())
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
            // Python's `EngineStartError(str(self.boot_error), self.boot_error.log)`.
            return Err(ServerFailure::EngineStartError {
                message: e.message().to_string(),
                log: e.log().map(str::to_string),
                shown: e.shown(),
            });
        }
        if self.loaded() && !self.vision_down() && !self.engine.asleep() {
            return Ok(());
        }
        // Python's `load_kind = "wake" if asleep else "weights"`; `loading = True`.
        self.load_kind = if self.engine.asleep() { LoadKind::Wake } else { LoadKind::Weights };
        self.loading = true;
        // Python's `finally: self.loading = False`.
        let out = self.ensure_loaded_body();
        self.loading = false;
        match out {
            Ok(()) => {
                if let Some(f) = &self.on_loaded {
                    f();
                }
                // A cold load can outlast the idle timeout: refresh it before releasing the fifo.
                self.last_request_at = Some(now());
                Ok(())
            }
            Err(e) => {
                if self.booting {
                    // the requests queued behind it get this, not a second try
                    // Python's `boot_error = e if isinstance(e, EngineStartError) else EngineStartError(str(e))`.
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
