//! The model lifecycle: load, unload, the VRAM reserve, parking, sleep and wake — the faithful Rust
//! port of the first portable slice of `serve/service_load.py` (`ServiceLoad`): the three request
//! gates every generation route runs before it reaches the engine.
//!
//! * [`ServiceCore::require_more_samplers`] (`require_more_samplers`) — a sampler `--more-samplers`
//!   did not turn on is refused rather than served without it;
//! * [`ServiceCore::require_grammar`] (`require_grammar`) — a JSON response format the engine would
//!   not enforce is refused rather than silently served as free text;
//! * [`ServiceCore::grammar_for`] (`grammar_for`) — the engine request's `grammar` value
//!   ([`grammar_spec`](crate::grammar::grammar_spec)); `None` when the engine cannot take it.
//!
//! Python's tests are the authority; the mirrors:
//! - `test_raw_gates.py::MoreSamplersOff` -> [`ServiceCore::require_more_samplers`] (the samplers a
//!   raw API sets are a 400 naming the flag; values that switch nothing pass)
//! - `test_grammar.py::test_chat_json_format_is_refused` (the gate itself; the handler adds the
//!   param name to the message) -> [`ServiceCore::require_grammar`]
//! - `test_grammar.py::EngineWithoutTheFlag::test_no_key_sent` -> [`ServiceCore::grammar_for`]
//!
//! DONE (this batch): the load/wake/ensure cluster — `ensure_loaded`/`_ensure_loaded`/`_wake`/
//! `_wake_vram_check`/`_say_died`/`load`/`wait_load`/`stop`/`load_progress`/`free_vram_mib`/
//! `_vision_down`, over the engine lifecycle commands (`asleep`/`restart`/`reap`/`wake`/`vram`/
//! `death_note`/`log_path`/`exit_code`/`unloaded`/`load_status`) added to `EngineFacts` as defaulted
//! seams, and the `ServiceLoad` state fields (`external_sleep`/`boot_error`/`load_kind`/`loading`/
//! `booting`/`on_loaded`/`min_free_vram_mib`/`before_load`/`start_tries`/`vram_reserve`/`gpu_index`).
//!
//! REMAINS (blocked): the ownership/idle half — `unload`/`park`/`evict`/`swap_out`/`sleep`/`wake`/
//! `vram`/`_apply_vram`/`_vram_worker`/`vram_state`/`trim`/`trace`/`clear_cache`/`start_load`/
//! `start_idle_sleep`/`start_idle_unload`/`_gpu_state_mib`/`park_need_mib`/`held_mib` — they need the
//! router/service port (the idle threads + the interior-mutability wrapper `start_load` spawns into)
//! and the engine's sleep/vram/trim commands.
//!
//! Deviations from Python, all documented at the site:
//! - Python raises `ValueError`; the gates return `Result<(), String>` and the handler turns the
//!   `Err` into the 400 (the established error model for the request gates).
//! - The engine lifecycle commands are defaulted seams on `EngineFacts`; the production `impl` lands
//!   with p4-engine-control. Python's `(ValueError, EngineDied)` from `wake`/`vram` collapse to any
//!   non-`WakeBlocked` `Err` (both take the same "load it again" path in Python).
//! - `before_load`'s 120s timeout is not enforced; a non-zero exit is not a failure (matching
//!   Python's `subprocess.run` without `check`, which only raises on OSError/timeout).
//! - `load()`'s `with self.fifo:` is an indefinite wait in Python; a generous timeout stands in.
#![allow(dead_code)] // staged module: the Service that consumes these is not ported yet.

use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Map, Value};

use crate::config::more_samplers_on;
use crate::errors::{ControlFailure, ServerFailure};
use crate::grammar::{grammar_spec, unenforced};
use crate::nvml::Nvml;
use crate::service_core::{CoreTokenizer, LoadKind, Outcome, RamShort, ServiceCore};
use crate::service_finish::now;
use crate::text::{ControlSource, DetokSource};
use crate::vram;

/// Python's 15s window for memory just released elsewhere to show up (`_ensure_loaded`'s
/// `min_free_vram_mib` check).
const FREE_VRAM_WAIT_S: f64 = 15.0;
/// Python's `WAKE_VRAM_WAIT_S`: the window a wake waits for memory just released elsewhere.
const WAKE_VRAM_WAIT_S: f64 = 15.0;
/// The half-second poll between VRAM-free readings (`time.sleep(0.5)`).
const VRAM_WAIT_BEAT: Duration = Duration::from_millis(500);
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
const VRAM_WORKER_WAIT_S: f64 = 0.2;
const VRAM_WORKER_BEAT_S: f64 = 0.05;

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

/// The model lifecycle: the load/wake/ensure cluster and its helpers — the rest of
/// `serve/service_load.py` (`ServiceLoad`) that the request gates above only precede. The engine's
/// lifecycle commands are defaulted seams on [`EngineFacts`](crate::service_core::EngineFacts); the
/// production `impl` lands with p4-engine-control.
///
/// Python's tests are the authority; the mirrors are in this module's test block.
impl<T: CoreTokenizer + ControlSource + DetokSource> ServiceCore<T> {
    /// Python's `_vision_down`: the vision encoder is attached but its process died. The vision
    /// encoder lands with p3-vision-engine (EngineVision); until then nothing is down, so a load
    /// never restarts it.
    pub fn vision_down(&self) -> bool {
        // Python's `self.vision is not None and hasattr(self.vision, "alive") and not self.vision.alive()`.
        false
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
    fn ensure_loaded_body(&mut self) -> Result<(), ServerFailure> {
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
            if self.vision_down() {
                println!("[server] restarting the vision encoder");
                // Python's `self.vision.restart()`; the vision encoder lands with p3-vision-engine.
            }
            return Ok(());
        }
        if let Some(cmd) = &self.before_load {
            println!("[server] before_load: {cmd}");
            // Python's `subprocess.run(cmd, shell=True, timeout=120, stdin=DEVNULL)`; only an OSError
            // or a timeout warns (a non-zero exit is not an exception there), and it loads anyway. The
            // 120s timeout is not enforced (a deviation).
            let run = std::process::Command::new("sh")
                .arg("-c")
                .arg(cmd)
                .stdin(std::process::Stdio::null())
                .status();
            if let Err(e) = run {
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
        if self.vision_down() {
            // first: a GPU encoder takes its VRAM before the engine sizes its cache
            println!("[server] restarting the vision encoder");
        }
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

    /// Python's `load`: start the engine if unloaded (POST /load and every generation request); may
    /// raise GpuBusy.
    pub fn load(&mut self) -> Result<(), ServerFailure> {
        // keeps the idle thread from unloading before this request starts
        self.last_request_at = Some(now());
        if !self.external_sleep && self.loaded() && !self.vision_down() && !self.engine.asleep() {
            return Ok(());
        }
        // Python's `with self.fifo:` — the single turn (an indefinite wait; LOAD_FIFO_TIMEOUT stands in).
        if !self.fifo.acquire_timeout(LOAD_FIFO_TIMEOUT) {
            return Err(ServerFailure::QueueTimeout("waiting for the model's turn".into()));
        }
        let out = self.ensure_loaded();
        self.fifo.release();
        out
    }

    /// Python's `wait_load`: hold the caller until a running load or wake ends, on the same fifo as a
    /// request; raises the load's error.
    pub fn wait_load(&mut self) -> Result<(), ServerFailure> {
        if self.loading {
            self.load()
        } else {
            Ok(())
        }
    }

    // ─── the engine's control commands (the port of `service_load.py`'s control half) ───
    // Python's tests are the authority: `test_trim.py`, `test_trace.py`, `test_cache_clear.py`,
    // `test_vram_queue.py`, `test_sleep.py`, `test_sleep_control.py`, `test_pause_control.py`.
    //
    // The deviation that stands in for Python's threads in every ownership command below: the
    // ServiceUnit holds the core's lock across the call, so a control call made while a request
    // runs waits for that request to end rather than answering "busy" at once. The router's own
    // busy gates (`sleep_control`, `sleep_model`, `pause`, the multi-model `unload`) answer "busy"
    // before the seam is reached, so the handler path reads as Python's; the single-model
    // `/v1/unload` during a request is the one place the wait stands in for the 409.

    /// Python's `used_vram_mib`: VRAM in use on the engine's GPUs from NVML (every process on
    /// them); `None` when unreadable.
    pub fn used_vram_mib(&self) -> Option<u64> {
        // Python's `gpu_indices or [int(gpu_index or 0)]`: the core carries no multi-card pinning
        // yet, so the single card stands — which is what `gpu_indices()` reads as `None`.
        let nv = Nvml::new(self.gpu_index.max(0) as u32);
        if !nv.ok() {
            return None;
        }
        let (_total, _free, used) = nv.memory_info()?;
        Some(used >> 20)
    }

    /// Python's `_gpu_state_mib`: the GPU memory this engine's process holds — what the driver
    /// moves into RAM when it sleeps.
    pub fn gpu_state_mib(&self) -> Option<u64> {
        self.engine.pid().and_then(|pid| vram::process_mib(pid, None))
    }

    /// Python's `_sleep_fits` (`service_sleep.py`): whether the GPU memory the engine still holds
    /// fits in RAM with the margin left; `Ok(())` if so, else why not (a [`RamShort`] carrying the
    /// numbers, or the "RAM unreadable" refusal).
    pub fn sleep_fits(&self) -> Result<(), ControlFailure> {
        default_sleep_fits(&self.engine, self.gpu_index)
    }

    /// Python's `park_refusal` (`service_sleep.py`): why this engine may not be held asleep (RAM) —
    /// the sleep's own margin, and the RAM floor once its state is in RAM; `None` when it may.
    pub fn park_refusal(&self, floor_mib: i64) -> Option<ControlFailure> {
        if let Err(why) = self.sleep_fits() {
            return Some(why);
        }
        // Python's `avail, state = available_ram_mib(), self._gpu_state_mib(); if both and
        // avail - state < floor_mib: RamShort(..., floor=True)`.
        let (Some(avail), Some(state)) = (
            crate::service_sleep::available_ram_mib(),
            self.gpu_state_mib(),
        ) else {
            return None;
        };
        if (avail as i64) - (state as i64) < floor_mib {
            return Some(ControlFailure::Ram(RamShort::new(
                avail as i64,
                state as i64,
                floor_mib,
                true,
            )));
        }
        None
    }

    /// Python's `park_need_mib`: the RAM this engine would hold asleep, before it sleeps — its own
    /// memory and its GPU state.
    pub fn park_need_mib(&self) -> Option<i64> {
        let own = self.engine.held_mib()?;
        let state = self.gpu_state_mib()?;
        // Python's `own + state`: the driver's figure is unsigned here, the engine's signed.
        Some(own + state as i64)
    }

    /// Python's `held_mib`: the RAM a sleeping engine holds — its process's own memory, which by
    /// then includes the GPU state the driver moved there.
    pub fn held_mib(&self) -> Option<i64> {
        self.engine.held_mib()
    }

    /// Python's `wake` (`service_load.py:514`): explicitly reclaim the GPU. A failed wake leaves
    /// automatic loads blocked (`external_sleep` goes back as it was).
    pub fn wake(&mut self) -> Result<Outcome, ControlFailure> {
        if self.stopping.load(Ordering::SeqCst) || !self.fifo.try_acquire() {
            return Ok(Outcome::new("busy", None, Map::new()));
        }
        let held = self.external_sleep;
        let result = (|| -> Result<Outcome, ControlFailure> {
            self.external_sleep = false;
            self.ensure_loaded().map_err(ControlFailure::Engine)?;
            self.last_request_at = Some(now());
            Ok(Outcome::new("awake", None, Map::new()))
        })();
        if result.is_err() {
            // Python's `except Exception: self.external_sleep = held; raise`.
            self.external_sleep = held;
        }
        self.fifo.release();
        result
    }

    /// Python's `sleep` (`service_load.py:454`): put the engine to sleep between requests — its VRAM
    /// released, its process and RAM state kept, the next request wakes it unless `external` holds
    /// it until POST /wake. `fits` replaces the RAM check (it says why the state may not be held,
    /// `Ok(())` if it may). The answers: "asleep", "not loaded", "busy", "no ram" or "unsupported".
    pub fn sleep(
        &mut self,
        idle_for: Option<f64>,
        fits: Option<&dyn Fn() -> Result<(), ControlFailure>>,
        external: bool,
    ) -> Result<Outcome, ControlFailure> {
        // Python's `not hasattr(self.engine, "sleep") or not self.engine.can_sleep()`.
        if !self.engine.can_sleep() {
            return Ok(Outcome::new(
                "unsupported",
                Some("this engine cannot sleep"),
                Map::new(),
            ));
        }
        // shutdown: the engine is being ended, not put to sleep.
        if self.stopping.load(Ordering::SeqCst) {
            return Ok(Outcome::new(
                "busy",
                Some("the server is shutting down"),
                Map::new(),
            ));
        }
        if !self.fifo.try_acquire() {
            return Ok(Outcome::new("busy", Some("the engine is in use"), Map::new()));
        }
        // Python's ctl (the batch control lines, taken only for a batch engine): the Rust engine's
        // control lines land with the batch port, so this is the `None` branch.
        let result = (|| -> Result<Outcome, ControlFailure> {
            // Python reads `engine.alive()` here; `loaded()` is the same check with the no-`alive`
            // default folded in, and an engine without the seam is gated by `can_sleep` above.
            if self.engine.alive() != Some(true) {
                return Ok(Outcome::new("not loaded", None, Map::new()));
            }
            if self.engine.asleep() {
                if external {
                    self.external_sleep = true;
                    // Python's `self.vision.unload()`; the vision encoder lands with p3-vision-engine.
                }
                return Ok(Outcome::new("asleep", None, Map::new()));
            }
            {
                let status = self.status.lock().unwrap();
                if !self.live_reqs.is_empty() || status.busy || status.queued > 0 {
                    return Ok(Outcome::new(
                        "busy",
                        Some("a request is running or queued"),
                        Map::new(),
                    ));
                }
            }
            // Python's idle clock: `last_request_at or started_at`.
            let idle_clock = self.last_request_at.unwrap_or(self.totals_since);
            if let Some(idle_for) = idle_for {
                if now() - idle_clock < idle_for {
                    // Python's `f"not idle for {idle_for:g} s yet"`; `{:g}` and Rust's `Display`
                    // read the same for the idle figures the config states.
                    return Ok(Outcome::new(
                        "busy",
                        Some(&format!("not idle for {idle_for} s yet")),
                        Map::new(),
                    ));
                }
                // an idle sleep the engine refused is tried again after the next request, not on
                // every round (Python's `sleep_refused_at == (last_request_at or started_at)`).
                if self.sleep_refused_at == Some(idle_clock) {
                    return Ok(Outcome::new(
                        "unsupported",
                        Some("the engine refused an idle sleep after the last request"),
                        Map::new(),
                    ));
                }
            }
            let t = now();
            // Python's `fits or self._sleep_fits`: the default RAM check reads the engine's memory
            // and the machine's RAM. It runs over a clone of the engine seam + the card index, so
            // the closure does not capture the core the sleep is mutating.
            let engine = Arc::clone(&self.engine);
            let gpu_index = self.gpu_index;
            let check: &dyn Fn() -> Result<(), ControlFailure> = match fits {
                Some(fits) => fits,
                None => &|| default_sleep_fits(&engine, gpu_index),
            };
            match self.engine.sleep(check) {
                Ok(()) => {
                    if external {
                        self.external_sleep = true;
                        // Python's `self.vision.unload()`; the vision encoder lands with p3-vision-engine.
                    }
                    let next_action = if external {
                        "POST /wake reclaims it"
                    } else {
                        "the next request wakes it"
                    };
                    let idle_note = match idle_for {
                        Some(idle_for) => format!(" after {idle_for:.0} s idle"),
                        None => String::new(),
                    };
                    println!(
                        "[server] model asleep{idle_note} in {:.1} s: its VRAM is free, {next_action}",
                        now() - t
                    );
                    Ok(Outcome::new("asleep", None, Map::new()))
                }
                // Python's `except ValueError as e:` — the refusal family only; a timeout or an
                // engine death rides out of the sleep uncaught.
                Err(error) => {
                    let (no_ram, reason, fields) = match &error {
                        // Python's `isinstance(e, RamShort)`: the reason is the fixed line and the
                        // outcome carries the refusal's numbers (`.fields`).
                        ControlFailure::Ram(ram) => (
                            true,
                            "the GPU state would not fit in RAM".to_string(),
                            ram.fields(),
                        ),
                        // Python's `"RAM" in str(e)`: a plain refusal mentioning RAM reads as no ram.
                        ControlFailure::Refused(message) if message.contains("RAM") => {
                            (true, message.clone(), Map::new())
                        }
                        ControlFailure::Refused(message) => (false, message.clone(), Map::new()),
                        other => return Err(other.clone()),
                    };
                    if idle_for.is_some() {
                        self.sleep_refused_at = Some(idle_clock);
                    }
                    let mut hint = String::new();
                    if idle_for.is_some() && no_ram {
                        hint = if self.idle_unload_s > 0.0 {
                            format!(
                                ". Idle unload is configured for {} s of inactivity",
                                self.idle_unload_s
                            )
                        } else {
                            ". Set --idle-unload to release VRAM without keeping the model in RAM"
                                .to_string()
                        };
                    }
                    println!("[server] warning: the model stays awake ({}){hint}", error.message());
                    if no_ram {
                        Ok(Outcome {
                            status: "no ram".to_string(),
                            reason: Some(reason),
                            fields,
                        })
                    } else {
                        Ok(Outcome::new("unsupported", Some(&reason), Map::new()))
                    }
                }
            }
        })();
        self.fifo.release();
        result
    }

    /// Python's `start_idle_sleep` (`service_load.py:547-556`) minus its thread: the early
    /// checks and the announce line. `None` — no task runs — when the model carries no idle
    /// sleep (`not self.idle_sleep_s`) or the driver cannot suspend the process (:552-554,
    /// which prints its warning and returns). `Some(seconds)` — the caller starts the
    /// `loop()` thread ([`spawn_idle_sleep_thread`]) — and `announce` prints the :555-556
    /// line naming `name`.
    ///
    /// Python's `hasattr(self.engine, "sleep")` always holds here: the sleep seam is a
    /// defaulted `EngineFacts` method, so the first check is the seconds alone, and `not
    /// self.idle_sleep_s` is falsy for 0 only. The seconds print by Rust's `Display`, which
    /// reads the same as Python's `:g` for the idle figures the config states (the same
    /// convention the `not idle for ... s yet` line above states).
    pub fn idle_sleep_plan(&self, announce: bool, name: Option<&str>) -> Option<f64> {
        if self.idle_sleep_s == 0.0 {
            return None;
        }
        // Python's `if not self.engine.can_sleep():` — the driver's read; the seam's default
        // no is the same answer an engine without the command keeps.
        if !self.engine.can_sleep() {
            println!(
                "[server] warning: idle sleep is not available here (the driver cannot suspend a process); use idle_unload"
            );
            return None;
        }
        if announce {
            println!(
                "[server] {} sleeps after {} s idle",
                name.unwrap_or("model"),
                self.idle_sleep_s
            );
        }
        Some(self.idle_sleep_s)
    }

    /// Python's `unload` (`service_load.py:567`): stop the engine between requests — "unloaded",
    /// "not loaded", "busy" or "unsupported".
    pub fn unload(&mut self, idle_for: Option<f64>) -> Result<Outcome, ControlFailure> {
        // Python's `if not hasattr(self.engine, "unload"): return "unsupported"`.
        if !self.engine.supports_unload() {
            return Ok(Outcome::new("unsupported", None, Map::new()));
        }
        if !self.fifo.try_acquire() {
            return Ok(Outcome::new("busy", None, Map::new()));
        }
        // Python's ctl — see [`ServiceCore::sleep`]: the batch control lines land with the batch port.
        let result = (|| -> Result<Outcome, ControlFailure> {
            if self.engine.alive() != Some(true) {
                return Ok(Outcome::new("not loaded", None, Map::new()));
            }
            {
                let status = self.status.lock().unwrap();
                if !self.live_reqs.is_empty() || status.busy || status.queued > 0 {
                    return Ok(Outcome::new("busy", None, Map::new()));
                }
            }
            if let Some(idle_for) = idle_for {
                if now() - self.last_request_at.unwrap_or(self.totals_since) < idle_for {
                    return Ok(Outcome::new("busy", None, Map::new()));
                }
            }
            if self.external_sleep && self.engine.asleep() {
                // its VRAM may now belong to another process
                self.engine
                    .discard()
                    .map_err(|message| ControlFailure::Engine(ServerFailure::EngineStuck(message)))?;
            } else {
                self.engine.unload().map_err(ControlFailure::Engine)?;
            }
            // Python's `self.vision.unload()`; the vision encoder lands with p3-vision-engine.
            let idle_note = match idle_for {
                Some(idle_for) => format!(" after {idle_for:.0} s idle"),
                None => String::new(),
            };
            println!("[server] model unloaded{idle_note}, the next request loads it");
            Ok(Outcome::new("unloaded", None, Map::new()))
        })();
        self.fifo.release();
        result
    }

    /// Python's `trim` (`service_load.py:277`): the engine moves its parked and live conversations
    /// to the disk tier and gives back the RAM it can without a reload. Runs between requests only;
    /// with one running the engine trims itself when RAM runs low, so this reports busy instead of
    /// queueing.
    pub fn trim(&mut self, wait: Duration) -> Result<Value, ControlFailure> {
        // Python's `if not hasattr(self.engine, "trim"): raise ValueError(...)`.
        if !self.engine.supports_trim() {
            return Err(ControlFailure::Refused(
                "this engine cannot trim its memory".to_string(),
            ));
        }
        if !self.loaded() {
            return Ok(json!({ "status": "not loaded" }));
        }
        if self.engine.asleep() {
            return Ok(json!({ "status": "asleep" }));
        }
        let busy = || {
            json!({
                "status": "busy",
                "note": "a request is running; the engine trims itself if RAM runs low"
            })
        };
        if !self.fifo.acquire_timeout(wait) {
            return Ok(busy());
        }
        // Python's ctl — see [`ServiceCore::sleep`]: the batch control lines land with the batch port.
        let result = (|| -> Result<Value, ControlFailure> {
            {
                // Python's `with self.status_lock: if self.live_reqs or self.status.get("busy")`
                // — no `queued` check here, unlike the sleep/unload paths.
                let status = self.status.lock().unwrap();
                if !self.live_reqs.is_empty() || status.busy {
                    return Ok(busy());
                }
            }
            let got = self.engine.trim()?;
            println!(
                "[server] trim: {} -> {} MiB free",
                figure_text(got.get("before_mib")),
                figure_text(got.get("after_mib"))
            );
            let mut out = Map::new();
            out.insert("status".to_string(), Value::String("ok".to_string()));
            for (key, value) in got {
                out.insert(key, value);
            }
            Ok(Value::Object(out))
        })();
        self.fifo.release();
        result
    }

    /// Python's `trace` (`service_load.py:306`): a flight recorder dump of the running engine
    /// (--trace-ring), also while a request decodes.
    pub fn trace(&self) -> Result<Value, ControlFailure> {
        // Python's `if not hasattr(self.engine, "trace"): raise ValueError("this engine cannot dump a trace")`.
        if !self.engine.supports_trace() {
            return Err(ControlFailure::Refused(
                "this engine cannot dump a trace".to_string(),
            ));
        }
        Ok(Value::Object(self.engine.trace()?))
    }

    /// Python's `clear_cache` (`service_load.py:313`): the running engine empties its conversation
    /// cache (RAM and disk tier). A refusal when there is no engine to ask: not loaded, asleep, or
    /// one that cannot.
    pub fn clear_cache(&self) -> Result<Value, ControlFailure> {
        if !self.loaded() {
            return Err(ControlFailure::Refused(
                "the model is not loaded: the cache is emptied in the running engine".to_string(),
            ));
        }
        if self.engine.asleep() {
            return Err(ControlFailure::Refused(
                "the model is asleep: wake it first".to_string(),
            ));
        }
        // Python's `if not hasattr(self.engine, "clear_cache")`: the engine's seam answers that
        // refusal for an engine without a cache.
        Ok(Value::Object(self.engine.clear_cache()?))
    }

    /// Python's `vram` (`service_load.py:161`): POST /v1/vram — keep `reserve_mib` of VRAM free
    /// (None: the starting reserve). Applied now when no request runs; otherwise queued
    /// (`{"status": "pending"}`), replacing an earlier queued one, and applied when the running
    /// requests have finished. Needs --vram-elastic; an unloaded engine applies it on load.
    ///
    /// The `bool` in the `Ok` is Python's `self.vram_worker is None` start decision: `true` when
    /// this call took the worker slot and the caller must spawn the worker — the spawn needs the
    /// unit's `Arc`, which the core does not carry (the one shape deviation, at the spawn site).
    pub fn vram(&mut self, reserve_mib: Option<i64>) -> Result<(Value, bool), ControlFailure> {
        // Python's `if not hasattr(self.engine, "vram"): raise ValueError(...)`.
        if !self.engine.supports_vram() {
            return Err(ControlFailure::Refused(
                "this engine cannot resize its VRAM use".to_string(),
            ));
        }
        // Python's `mine = {"reserve_mib": reserve_mib}` — the shared job cell (see [`VramQueue`]).
        let mine: Arc<Mutex<Map<String, Value>>> = Arc::new(Mutex::new({
            let mut job = Map::new();
            job.insert(
                "reserve_mib".to_string(),
                match reserve_mib {
                    Some(reserve) => Value::from(reserve),
                    None => Value::Null,
                },
            );
            job
        }));
        // Python's `with self.vram_cv: replaced = self.vram_queued is not None; self.vram_queued =
        // mine` — one hold of the queue's lock across the read and the write.
        let replaced = self.vram_cv.set_job(Arc::clone(&mine));
        let out = self.apply_vram(Duration::ZERO)?;
        if let Some(out) = out {
            return Ok((out, false));
        }
        // Python's `with self.vram_cv: if self.vram_queued is None:` — the worker got there first.
        if self.vram_cv.peek_job().is_none() {
            let job = mine.lock().unwrap().clone();
            if let Some(error) = job.get("error") {
                // Python's `raise mine["error"]`: the worker recorded the engine's answer.
                return Err(control_failure_of_figure(error));
            }
            if let Some(result) = job.get("result") {
                return Ok((result.clone(), false));
            }
            if self.stopping.load(Ordering::SeqCst) {
                return Err(ControlFailure::Engine(ServerFailure::EngineDied(
                    "the server is stopping".to_string(),
                )));
            }
            let mut out = Map::new();
            out.insert("status".to_string(), Value::String("ok".to_string()));
            if let Some(applied) = self.vram_cv.applied() {
                for (key, value) in applied {
                    out.insert(key, value);
                }
            }
            return Ok((Value::Object(out), false));
        }
        // Python's `if self.vram_worker is None: self.vram_worker = Thread(...)`, then the pending
        // answer — the queue's current reserve, which a newer resize may have replaced.
        let start_worker = self.vram_cv.take_worker();
        let queued = self.vram_cv.queued().unwrap_or_default();
        let mut out = Map::new();
        out.insert("status".to_string(), Value::String("pending".to_string()));
        out.insert(
            "reserve_mib".to_string(),
            queued.get("reserve_mib").cloned().unwrap_or(Value::Null),
        );
        out.insert("replaced".to_string(), Value::Bool(replaced));
        Ok((Value::Object(out), start_worker))
    }

    /// Python's `_apply_vram` (`service_load.py:189`): apply the queued resize if the turn comes
    /// free within `wait` and no request runs; `Ok(None)` otherwise. The `Err` carries the engine's
    /// refusal.
    pub fn apply_vram(&mut self, wait: Duration) -> Result<Option<Value>, ControlFailure> {
        // Python's `take(self.fifo)`: `acquire(timeout=wait)` with a wait, `acquire(blocking=False)` without.
        let held = if wait.is_zero() {
            self.fifo.try_acquire()
        } else {
            self.fifo.acquire_timeout(wait)
        };
        if !held {
            return Ok(None);
        }
        // Python's ctl — see [`ServiceCore::sleep`]: the batch control lines land with the batch port.
        // Python's `finally:` runs whatever the outcome, so the body is a closure and the turn and
        // the job's bookkeeping follow it.
        let mut taken: Option<Arc<Mutex<Map<String, Value>>>> = None;
        let result = (|| -> Result<Option<Value>, ControlFailure> {
            {
                // Python's `with self.status_lock: if self.live_reqs or self.status.get("busy")`.
                let status = self.status.lock().unwrap();
                if !self.live_reqs.is_empty() || status.busy {
                    return Ok(None);
                }
            }
            let job = match self.vram_cv.peek_job() {
                Some(job) => job,
                None => return Ok(None),
            };
            taken = Some(Arc::clone(&job));
            let reserve_mib = {
                let cell = job.lock().unwrap();
                match cell.get("reserve_mib") {
                    Some(Value::Number(number)) => number.as_i64(),
                    _ => None,
                }
            };
            let reserve_figure = match reserve_mib {
                Some(reserve) => Value::from(reserve),
                None => Value::Null,
            };
            let out = if !self.loaded() {
                self.vram_reserve = reserve_mib;
                json!({
                    "status": "not loaded",
                    "reserve_mib": reserve_figure,
                    "note": "applied when the model loads"
                })
            } else if self.engine.asleep() {
                // its process is suspended: a command would never be read
                self.vram_reserve = reserve_mib;
                json!({
                    "status": "asleep",
                    "reserve_mib": reserve_figure,
                    "note": "applied when the model wakes"
                })
            } else {
                let got = self.engine.vram(reserve_mib)?;
                self.vram_reserve = reserve_mib;
                let cache = match got.get("expert_cache_mib") {
                    Some(mib) if !mib.is_null() => format!(
                        "expert cache {} of {} MiB ",
                        mib,
                        got.get("expert_cache_full_mib")
                            .map(|value| figure_text(Some(value)))
                            .unwrap_or_else(|| "None".to_string())
                    ),
                    _ => String::new(),
                };
                println!(
                    "[server] vram: {} MiB free, {cache}({} experts)",
                    got.get("vram_free_mib")
                        .map(|value| figure_text(Some(value)))
                        .unwrap_or_else(|| "None".to_string()),
                    got.get("expert_slots")
                        .map(|value| figure_text(Some(value)))
                        .unwrap_or_else(|| "None".to_string())
                );
                let mut out = Map::new();
                out.insert("status".to_string(), Value::String("ok".to_string()));
                for (key, value) in got {
                    out.insert(key, value);
                }
                Value::Object(out)
            };
            {
                // Python's `self.vram_applied = {"reserve_mib": ..., "at": int(time.time())}` and
                // `self.vram_error = None`.
                let mut applied = Map::new();
                applied.insert("reserve_mib".to_string(), reserve_figure);
                applied.insert("at".to_string(), Value::from(now() as i64));
                self.vram_cv.set_applied(Some(applied));
                self.vram_cv.set_error(None);
            }
            Ok(Some(out))
        })();
        self.fifo.release();
        // Python's `finally:` — the job's bookkeeping: its error or result, then off the queue when
        // it is still the queued one.
        if let Some(job) = taken {
            let mut cell = job.lock().unwrap();
            match &result {
                Err(error) => {
                    cell.insert("error".to_string(), error_figure(error));
                    let message = error.message();
                    drop(cell);
                    self.vram_cv.set_error(Some(message));
                }
                Ok(Some(out)) => {
                    cell.insert("result".to_string(), out.clone());
                }
                Ok(None) => {}
            }
            self.vram_cv.clear_job(&job);
        }
        result
    }

    /// Python's `evict` (`service_load.py:398`): end a parked engine without waking it — its VRAM
    /// is another model's now.
    pub fn evict(&mut self) -> Result<(), String> {
        // Python's `with self.fifo:` — the single turn (an indefinite wait; LOAD_FIFO_TIMEOUT stands in).
        if !self.fifo.acquire_timeout(LOAD_FIFO_TIMEOUT) {
            return Err("waiting for the model's turn".to_string());
        }
        let out = self.engine.discard();
        // Python's `self.vision.unload()`; the vision encoder lands with p3-vision-engine.
        self.fifo.release();
        out
    }

    /// Python's `swap_out` (`service_load.py:366`): end the engine for another model's turn — no
    /// request runs (the router drained them).
    pub fn swap_out(&mut self) -> Result<(), ServerFailure> {
        // Python's `with self.fifo:` — the single turn (an indefinite wait; LOAD_FIFO_TIMEOUT stands in).
        if !self.fifo.acquire_timeout(LOAD_FIFO_TIMEOUT) {
            return Err(ServerFailure::QueueTimeout(
                "waiting for the model's turn".to_string(),
            ));
        }
        // Python's `if hasattr(self.engine, "unload"): self.engine.unload()`.
        let out = if self.engine.supports_unload() {
            self.engine.unload()
        } else {
            Ok(())
        };
        // Python's `self.vision.unload()`; the vision encoder lands with p3-vision-engine.
        self.fifo.release();
        out
    }

    /// Python's `svc.engine.discard()` — the router's shutdown seam for a sleeping engine: no turn
    /// is held here (the server is stopping, the requests drained).
    pub fn discard(&mut self) -> Result<(), String> {
        self.engine.discard()
    }

    /// Python's `svc.engine.close()` — the router's shutdown seam: end the engine process.
    pub fn close(&mut self) -> Result<(), String> {
        self.engine.close()
    }
}

/// A figure off an engine's answer line, as the server-window lines print it: Python's f-string
/// reads a missing figure as `None`.
fn figure_text(figure: Option<&Value>) -> String {
    match figure {
        Some(figure) => figure.to_string(),
        None => "None".to_string(),
    }
}

/// Python's `_sleep_fits` over an engine and a card: the engine's own memory (its process's VRAM,
/// else the card's used VRAM) against the machine's available RAM, with
/// [`SLEEP_RAM_MARGIN_MIB`] left free. The free-function shape lets the sleep's `fits` closure run
/// over a clone of the engine seam while the sleep mutates the core.
fn default_sleep_fits(
    engine: &Arc<dyn crate::service_core::EngineFacts>,
    gpu_index: i64,
) -> Result<(), ControlFailure> {
    // Python's `used = vram.process_mib(pid) if pid else None; if used is None: used =
    // self.used_vram_mib()`.
    let used = engine
        .pid()
        .and_then(|pid| vram::process_mib(pid, None))
        .or_else(|| {
            // Python's `used_vram_mib`: the card's used VRAM from NVML.
            let nv = Nvml::new(gpu_index.max(0) as u32);
            if !nv.ok() {
                return None;
            }
            let (_total, _free, used) = nv.memory_info()?;
            Some(used >> 20)
        });
    let avail = crate::service_sleep::available_ram_mib();
    // Python's `if used is None or avail is None: return None if avail is not None else
    // ValueError("RAM unreadable")`: an unreadable engine memory with readable RAM reads as
    // fitting; an unreadable RAM reads as the refusal.
    match (used, avail) {
        (_, None) => Err(ControlFailure::Refused("RAM unreadable".to_string())),
        (None, Some(_)) => Ok(()),
        (Some(used), Some(avail)) => {
            let (avail, used) = (avail as i64, used as i64);
            if avail - used < SLEEP_RAM_MARGIN_MIB {
                Err(ControlFailure::Ram(RamShort::new(
                    avail,
                    used,
                    SLEEP_RAM_MARGIN_MIB,
                    false,
                )))
            } else {
                Ok(())
            }
        }
    }
}

/// The `loop()` thread of Python's `start_idle_sleep` (`service_load.py:558-562`): every
/// `max(1.0, min(30.0, idle / 4.0))` seconds it asks the service to sleep after `idle` seconds.
/// The service's own idle clock holds the sleep until the model has truly been idle that long
/// ("not idle for N s yet" reads busy), and a failed sleep prints Python's `EngineDied` warning
/// and the loop goes on — Python catches `EngineDied` there; every `Err` this port's sleep can
/// return is an engine-side failure, and the one warning covers them. Detached: like Python's
/// daemon thread, the thread ends with the process.
pub(crate) fn spawn_idle_sleep_thread<T: CoreTokenizer + ControlSource + DetokSource + 'static>(
    core: Arc<Mutex<ServiceCore<T>>>,
    idle: f64,
) {
    std::thread::spawn(move || loop {
        std::thread::sleep(Duration::from_secs_f64((idle / 4.0).max(1.0).min(30.0)));
        if let Err(e) = core.lock().unwrap().sleep(Some(idle), None, false) {
            println!("[server] warning: idle sleep failed ({})", e.message());
        }
    });
}

/// The job cell's recorded error, back as the [`ControlFailure`] Python's `raise mine["error"]`
/// re-raises: Python's `job["error"] = err` keeps the exception object; the job cell is a JSON map,
/// so the variant's kind and message are recorded as a tagged figure and raised back. The figure
/// never reaches a client: the queue drops the job once its bookkeeping is done.
fn error_figure(error: &ControlFailure) -> Value {
    let kind = match error {
        ControlFailure::Refused(_) | ControlFailure::Ram(_) => "refused",
        ControlFailure::Timeout(_) => "timeout",
        ControlFailure::Engine(_) => "engine",
    };
    json!({ "kind": kind, "message": error.message() })
}

/// [`error_figure`] read back.
fn control_failure_of_figure(figure: &Value) -> ControlFailure {
    let message = figure
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    match figure.get("kind").and_then(Value::as_str) {
        Some("timeout") => ControlFailure::Timeout(message),
        Some("engine") => ControlFailure::Engine(ServerFailure::EngineDied(message)),
        _ => ControlFailure::Refused(message),
    }
}

/// Python's `_vram_worker` (`service_load.py:249`): apply queued resizes at the first gap — the
/// running requests finish, new ones wait (the VRAM gate). The worker's slot is taken by
/// [`VramQueue::take_worker`] before this runs and released here (Python's `self.vram_worker =
/// None`); the unit spawns it (the core does not carry its own `Arc`).
pub(crate) fn vram_worker<T: CoreTokenizer + ControlSource + DetokSource>(
    core: &Arc<Mutex<ServiceCore<T>>>,
) {
    loop {
        if core.lock().unwrap().stopping.load(Ordering::SeqCst) {
            break;
        }
        if core.lock().unwrap().vram_cv.queued().is_none() {
            // Python's `self.vram_worker = None; return`: the queue emptied.
            break;
        }
        match core
            .lock()
            .unwrap()
            .apply_vram(Duration::from_secs_f64(VRAM_WORKER_WAIT_S))
        {
            Ok(None) => std::thread::sleep(Duration::from_secs_f64(VRAM_WORKER_BEAT_S)),
            Ok(Some(_)) => {}
            // Python's `except (ValueError, EngineDied)`: record and warn; the loop goes on — the
            // job is off the queue (the apply's bookkeeping), so the next pass ends it. An uncaught
            // `TimeoutError` instead ends the worker thread; its `finally` still runs.
            Err(error) => {
                if matches!(error, ControlFailure::Timeout(_)) {
                    break;
                }
                let message = error.message();
                core.lock().unwrap().vram_cv.set_error(Some(message.clone()));
                println!("[server] warning: queued VRAM reserve not applied ({message})");
            }
        }
    }
    // Python's `finally:` — the slot back; a stopping server drops the queue.
    let guard = core.lock().unwrap();
    guard.vram_cv.stop_worker();
    if guard.stopping.load(Ordering::SeqCst) {
        guard.vram_cv.set(None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen::Qwen;
    use crate::service_core::EngineFacts;
    use crate::text::ByteTokenizer;
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    /// An engine the gates never read: they decide on the service's own flags.
    struct IdleEngine;
    impl EngineFacts for IdleEngine {
        fn max_context(&self) -> u64 {
            4096
        }
    }

    fn make_core(more_samplers: bool, grammar: bool, grammar_engine: bool) -> ServiceCore<ByteTokenizer> {
        let engine: Arc<dyn EngineFacts> = Arc::new(IdleEngine);
        let mut core = ServiceCore::new(engine, ByteTokenizer, Box::new(Qwen::new()), "m", None);
        core.more_samplers = more_samplers;
        core.grammar = grammar;
        core.grammar_engine = grammar_engine;
        core
    }

    fn req(pairs: &[(&str, Value)]) -> Map<String, Value> {
        pairs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect()
    }

    /// test_raw_gates.py::MoreSamplersOff::test_a_sampler_any_raw_api_sets_is_a_400_naming_the_flag.
    #[test]
    fn a_sampler_the_server_was_not_started_for_is_refused_naming_the_flag() {
        let core = make_core(false, true, true);
        for body in [
            req(&[("tfs", json!(0.9))]),
            req(&[("typical", json!(0.8))]),
            req(&[("top_a", json!(0.2))]),
            req(&[("xtc_probability", json!(0.5))]),
            req(&[("dynatemp_min", json!(0.5)), ("dynatemp_max", json!(1.5))]),
            req(&[("smoothing_factor", json!(0.3))]),
        ] {
            let err = core.require_more_samplers(&body).unwrap_err();
            assert!(err.contains("--more-samplers on"), "{err}");
        }
        // the dynatemp pair names the inserted sampler
        let err = core
            .require_more_samplers(&req(&[("dynatemp_min", json!(0.5)), ("dynatemp_max", json!(1.5))]))
            .unwrap_err();
        assert!(err.starts_with("dynatemp_min:"), "{err}");
    }

    /// test_raw_gates.py::MoreSamplersOff::test_values_that_switch_nothing_pass.
    #[test]
    fn values_that_switch_nothing_pass() {
        let core = make_core(false, true, true);
        core.require_more_samplers(&req(&[
            ("tfs", json!(1.0)),
            ("typical", json!(1.0)),
            ("top_a", json!(0.0)),
            ("xtc_probability", json!(0.0)),
            ("smoothing_factor", json!(0.0)),
        ]))
        .unwrap();
        core.require_more_samplers(&req(&[("dynatemp_min", json!(1.0)), ("dynatemp_max", json!(1.0))]))
            .unwrap();
        // and with the flag on, the samplers pass too
        let core = make_core(true, true, true);
        core.require_more_samplers(&req(&[("tfs", json!(0.9))])).unwrap();
    }

    /// test_grammar.py::test_chat_json_format_is_refused: the JSON formats are refused while grammar
    /// is off; the gate's message names the option. A strict schema is its own enforcement.
    #[test]
    fn a_json_format_the_engine_would_not_enforce_is_refused() {
        let core = make_core(false, false, true);
        for fmt in [
            json!({"type": "json_object"}),
            json!({"type": "json_schema", "json_schema": {"name": "s", "strict": false, "schema": {"type": "object", "properties": {"a": {"type": "integer"}}}}}),
        ] {
            let err = core.require_grammar(Some(&fmt)).unwrap_err();
            assert!(err.contains("need grammar enabled"), "{err}");
        }
        // a strict schema enforces itself: it passes even with grammar off
        let strict =
            json!({"type": "json_schema", "json_schema": {"name": "s", "strict": true, "schema": {"type": "object"}}});
        core.require_grammar(Some(&strict)).unwrap();
        // a text format is not refused; nor is any format once grammar is on
        core.require_grammar(Some(&json!({"type": "text"}))).unwrap();
        core.require_grammar(None).unwrap();
        let core = make_core(false, true, true);
        core.require_grammar(Some(&json!({"type": "json_object"}))).unwrap();
    }

    /// test_grammar.py::EngineWithoutTheFlag::test_no_key_sent: an engine that cannot take the key
    /// gets no grammar, whatever the request asks; an engine that can gets grammar_spec's answer.
    #[test]
    fn grammar_for_is_gated_on_the_engine_flag() {
        let fmt = json!({"type": "json_schema", "json_schema": {"name": "s", "strict": false, "schema": {"type": "object", "properties": {"a": {"type": "integer"}}}}});
        // the engine has no grammar key: None whatever the request asks
        let core = make_core(false, true, false);
        assert_eq!(core.grammar_for(None, None, None, Some(&fmt), true).unwrap(), None);
        // the engine takes it: grammar_spec's json_schema answer, schema and all
        let core = make_core(false, true, true);
        let spec = core.grammar_for(None, None, None, Some(&fmt), true).unwrap().expect("a grammar");
        assert_eq!(spec.get("kind"), Some(&json!("json_schema")));
        assert_eq!(spec.get("schema"), Some(&fmt["json_schema"]["schema"]));
    }

    // ─── the model lifecycle: the load/wake/ensure cluster over a scripted engine ───

    /// A scripted engine for the lifecycle: every command's answer is set by the test, and every call
    /// is recorded so the tests can assert what ran and with what argument.
    struct ScriptedEngine {
        alive: bool,
        asleep: bool,
        known_ctx: u64,
        unloaded: bool,
        death_note: String,
        log_path: Option<String>,
        exit_code: Option<i64>,
        restore_s: f64,
        load_status: Option<Map<String, Value>>,
        restart_result: Result<(), ServerFailure>,
        wake_result: Result<(), ServerFailure>,
        reap_result: Result<(), ServerFailure>,
        restart_tries: Mutex<Vec<Option<i64>>>,
        wake_calls: Mutex<usize>,
        vram_reserves: Mutex<Vec<i64>>,
        /// Python's `engine.can_sleep`: the idle-sleep tests set it; the default false is the
        /// trait's "an engine that does not answer the seam keeps the cannot-sleep behaviour".
        can_sleep_answer: bool,
        /// Every `engine.sleep` the service asked for, counted — the idle-sleep thread's proof.
        sleep_calls: Mutex<usize>,
    }

    impl ScriptedEngine {
        /// A loaded, awake engine that answers every command successfully.
        fn new() -> ScriptedEngine {
            ScriptedEngine {
                alive: true,
                asleep: false,
                known_ctx: 0,
                unloaded: false,
                death_note: String::new(),
                log_path: None,
                exit_code: None,
                restore_s: 0.0,
                load_status: None,
                restart_result: Ok(()),
                wake_result: Ok(()),
                reap_result: Ok(()),
                restart_tries: Mutex::new(Vec::new()),
                wake_calls: Mutex::new(0),
                vram_reserves: Mutex::new(Vec::new()),
                can_sleep_answer: false,
                sleep_calls: Mutex::new(0),
            }
        }
        fn tries(&self) -> Vec<Option<i64>> {
            self.restart_tries.lock().unwrap().clone()
        }
        fn wake_count(&self) -> usize {
            *self.wake_calls.lock().unwrap()
        }
        fn reserves(&self) -> Vec<i64> {
            self.vram_reserves.lock().unwrap().clone()
        }
        fn sleep_count(&self) -> usize {
            *self.sleep_calls.lock().unwrap()
        }
    }

    impl EngineFacts for ScriptedEngine {
        fn max_context(&self) -> u64 {
            4096
        }
        fn alive(&self) -> Option<bool> {
            Some(self.alive)
        }
        fn asleep(&self) -> bool {
            self.asleep
        }
        fn known_ctx(&self) -> u64 {
            self.known_ctx
        }
        fn unloaded(&self) -> bool {
            self.unloaded
        }
        fn death_note(&self) -> String {
            self.death_note.clone()
        }
        fn log_path(&self) -> Option<String> {
            self.log_path.clone()
        }
        fn exit_code(&self) -> Option<i64> {
            self.exit_code
        }
        fn restore_s(&self) -> f64 {
            self.restore_s
        }
        fn load_status(&self) -> Option<Map<String, Value>> {
            self.load_status.clone()
        }
        fn restart(&self, tries: Option<i64>) -> Result<(), ServerFailure> {
            self.restart_tries.lock().unwrap().push(tries);
            self.restart_result.clone()
        }
        fn reap(&self) -> Result<(), ServerFailure> {
            self.reap_result.clone()
        }
        fn wake(&self, _vram_check: &dyn Fn(Option<&HashMap<u32, u64>>) -> Option<String>) -> Result<(), ServerFailure> {
            *self.wake_calls.lock().unwrap() += 1;
            self.wake_result.clone()
        }
        fn apply_vram_reserve(&self, reserve_mib: i64) -> Result<(), ServerFailure> {
            self.vram_reserves.lock().unwrap().push(reserve_mib);
            Ok(())
        }
        fn can_sleep(&self) -> bool {
            self.can_sleep_answer
        }
        fn sleep(&self, _ram_check: &dyn Fn() -> Result<(), ControlFailure>) -> Result<(), ControlFailure> {
            *self.sleep_calls.lock().unwrap() += 1;
            Ok(())
        }
    }

    /// A service over a [`ScriptedEngine`]; the second half is the same engine for assertions.
    fn lifecycle_core(engine: ScriptedEngine) -> (ServiceCore<ByteTokenizer>, Arc<ScriptedEngine>) {
        let eng = Arc::new(engine);
        let facts: Arc<dyn EngineFacts> = eng.clone();
        let core = ServiceCore::new(facts, ByteTokenizer, Box::new(Qwen::new()), "m", None);
        (core, eng)
    }

    // ─── the idle-sleep task (Python's `start_idle_sleep`, service_load.py:547-562) ───

    /// server.py:799 starts the task per replica; the plan half carries no idle sleep when the
    /// model sets none (Python's `not self.idle_sleep_s`).
    #[test]
    fn the_idle_sleep_plan_refuses_when_no_sleep_is_set() {
        let (core, _eng) = lifecycle_core(ScriptedEngine::new());
        assert_eq!(core.idle_sleep_plan(true, None), None, "no idle sleep carries no task");
    }

    /// service_load.py:552-554: a driver that cannot suspend the process refuses with the
    /// warning and no task. The default engine seam answers no.
    #[test]
    fn the_idle_sleep_plan_refuses_when_the_driver_cannot_suspend() {
        let (mut core, _eng) = lifecycle_core(ScriptedEngine::new());
        core.idle_sleep_s = 300.0;
        assert_eq!(core.idle_sleep_plan(true, None), None, "the engine cannot sleep");
    }

    /// service_load.py:549, :555-556: an engine that can sleep starts the task, and the
    /// announce line is the caller's to skip (`announce`); the plan answers the seconds.
    #[test]
    fn the_idle_sleep_plan_starts_when_the_engine_can_sleep() {
        let mut scripted = ScriptedEngine::new();
        scripted.can_sleep_answer = true;
        let (mut core, _eng) = lifecycle_core(scripted);
        core.idle_sleep_s = 300.0;
        assert_eq!(core.idle_sleep_plan(true, Some("/m.basalt")), Some(300.0));
        assert_eq!(core.idle_sleep_plan(false, None), Some(300.0));
    }

    /// The `loop()` thread (service_load.py:558-562): every `max(1, min(30, idle/4))` seconds it
    /// asks the service to sleep after `idle` — and the service's own idle clock says "not idle
    /// yet" until the model has truly been idle that long, so a 0.5 s sleep starts about a
    /// second in. A failed sleep warns and the loop goes on.
    #[test]
    fn the_idle_sleep_thread_puts_the_engine_to_sleep_when_idle() {
        let mut scripted = ScriptedEngine::new();
        scripted.can_sleep_answer = true;
        let (mut core, eng) = lifecycle_core(scripted);
        core.idle_sleep_s = 0.5;
        let core = Arc::new(Mutex::new(core));
        spawn_idle_sleep_thread(Arc::clone(&core), 0.5);
        std::thread::sleep(Duration::from_millis(2400));
        assert!(
            eng.sleep_count() >= 1,
            "the thread put the engine to sleep (calls: {})",
            eng.sleep_count()
        );
    }

    /// ensure_loaded on a running, awake engine is a no-op: no restart, no wake, and the idle clock is
    /// left alone (only a real load refreshes it; `load()` is the one that always does).
    #[test]
    fn an_running_engine_is_not_restarted() {
        let (mut core, eng) = lifecycle_core(ScriptedEngine::new());
        core.ensure_loaded().unwrap();
        assert!(eng.tries().is_empty(), "restart ran: {:?}", eng.tries());
        assert_eq!(eng.wake_count(), 0);
        assert!(core.last_request_at.is_none(), "a no-op load does not refresh the idle clock");
    }

    /// external_sleep refuses with GpuBusy naming POST /wake, before touching the engine.
    #[test]
    fn external_sleep_is_refused() {
        let (mut core, eng) = lifecycle_core(ScriptedEngine::new());
        core.external_sleep = true;
        let err = core.ensure_loaded().unwrap_err();
        assert!(matches!(err, ServerFailure::GpuBusy(ref m) if m.contains("POST /wake")), "{err}");
        assert!(eng.tries().is_empty());
    }

    /// A kept boot error is re-raised for the requests queued behind it — its message and log — rather
    /// than retried.
    #[test]
    fn a_kept_boot_error_is_re_raised() {
        let (mut core, eng) = lifecycle_core(ScriptedEngine::new());
        core.boot_error = Some(ServerFailure::EngineStartError {
            message: "out of memory".into(),
            log: Some("/var/log/basalt/m.log".into()),
            shown: false,
        });
        let err = core.ensure_loaded().unwrap_err();
        match &err {
            ServerFailure::EngineStartError { message, log, .. } => {
                assert_eq!(message, "out of memory");
                assert_eq!(log.as_deref(), Some("/var/log/basalt/m.log"));
            }
            other => panic!("expected an EngineStartError, got {other}"),
        }
        assert!(eng.tries().is_empty(), "a kept boot error is not retried");
    }

    /// A cold load restarts the engine with the engine's own tries, runs on_loaded and refreshes the
    /// idle clock; `loading` clears and the load is a weights load.
    #[test]
    fn a_cold_load_restarts_the_engine() {
        let (mut core, eng) = lifecycle_core(ScriptedEngine { alive: false, ..ScriptedEngine::new() });
        let calls = Arc::new(AtomicUsize::new(0));
        core.on_loaded = Some(Arc::new({
            let c = calls.clone();
            move || {
                c.fetch_add(1, Ordering::SeqCst);
            }
        }));
        core.ensure_loaded().unwrap();
        assert_eq!(eng.tries(), vec![None], "a non-start-up load uses the engine's own tries");
        assert_eq!(calls.load(Ordering::SeqCst), 1, "on_loaded ran");
        assert!(core.last_request_at.is_some(), "the idle clock is refreshed");
        assert!(!core.loading, "loading clears after the load");
        assert_eq!(core.load_kind, LoadKind::Weights);
    }

    /// A start-up load tries once, and its failure is marked shown (the swap does not reprint it) and
    /// kept in boot_error for the queued requests.
    #[test]
    fn a_boot_failure_is_kept_while_booting() {
        let (mut core, eng) = lifecycle_core(ScriptedEngine {
            alive: false,
            restart_result: Err(ServerFailure::EngineStartError {
                message: "cuda init failed".into(),
                log: Some("/var/log/basalt/m.log".into()),
                shown: false,
            }),
            ..ScriptedEngine::new()
        });
        core.booting = true;
        let err = core.ensure_loaded().unwrap_err();
        assert_eq!(eng.tries(), vec![Some(1)], "the start-up load tries once");
        match &err {
            ServerFailure::EngineStartError { shown, .. } => assert!(*shown, "the printed error is marked shown"),
            other => panic!("expected an EngineStartError, got {other}"),
        }
        let kept = core.boot_error.clone().expect("boot_error kept");
        match &kept {
            ServerFailure::EngineStartError { message, shown, .. } => {
                assert_eq!(message, "cuda init failed");
                assert!(*shown);
            }
            other => panic!("expected an EngineStartError, got {other}"),
        }
    }

    /// A blocked wake keeps the engine asleep: GpuBusy naming the blocked memory, nothing else touched.
    #[test]
    fn a_blocked_wake_keeps_the_model_asleep() {
        let (mut core, eng) = lifecycle_core(ScriptedEngine {
            asleep: true,
            alive: false,
            wake_result: Err(ServerFailure::WakeBlocked("GPU 0 needs 8000 MiB".into())),
            ..ScriptedEngine::new()
        });
        let err = core.ensure_loaded().unwrap_err();
        assert!(matches!(err, ServerFailure::GpuBusy(ref m) if m.contains("cannot wake")), "{err}");
        assert_eq!(eng.wake_count(), 1);
        assert!(eng.tries().is_empty(), "a blocked wake touches nothing else");
        assert_eq!(core.load_kind, LoadKind::Wake);
    }

    /// A failed wake ends the engine, so the caller loads it again at once: a restart follows the wake.
    #[test]
    fn a_failed_wake_reloads_the_engine() {
        let (mut core, eng) = lifecycle_core(ScriptedEngine {
            asleep: true,
            alive: false, // the wake failed and the engine ended
            wake_result: Err(ServerFailure::EngineDied("the engine ended".into())),
            ..ScriptedEngine::new()
        });
        core.ensure_loaded().unwrap();
        assert_eq!(eng.wake_count(), 1);
        assert_eq!(eng.tries(), vec![None], "the caller loads it again");
        assert_eq!(core.load_kind, LoadKind::Wake);
    }

    /// A successful wake restores the engine in place: no restart.
    #[test]
    fn a_successful_wake_does_not_restart() {
        let (mut core, eng) = lifecycle_core(ScriptedEngine {
            asleep: true,
            alive: true, // the wake restored it
            wake_result: Ok(()),
            restore_s: 1.5,
            ..ScriptedEngine::new()
        });
        core.ensure_loaded().unwrap();
        assert_eq!(eng.wake_count(), 1);
        assert!(eng.tries().is_empty(), "a restored engine is not restarted");
        assert_eq!(core.load_kind, LoadKind::Wake);
    }

    /// load_progress reports the running load's kind and, for a weights load, the engine's log figures;
    /// a wake reports only its kind.
    #[test]
    fn load_progress_reports_the_running_load() {
        let (mut core, _) = lifecycle_core(ScriptedEngine {
            load_status: Some(json!({ "percent": 42, "gib": 1.5 }).as_object().cloned().unwrap()),
            ..ScriptedEngine::new()
        });
        assert!(core.load_progress().is_none(), "no load running");
        core.loading = true;
        core.load_kind = LoadKind::Weights;
        let prog = core.load_progress().unwrap();
        assert_eq!(prog["kind"], json!("weights"));
        assert_eq!(prog["percent"], json!(42));
        assert_eq!(prog["gib"], json!(1.5));
        core.load_kind = LoadKind::Wake;
        let prog = core.load_progress().unwrap();
        assert_eq!(prog["kind"], json!("wake"));
        assert_eq!(prog.get("percent"), None, "a wake has no engine log figures");
    }

    /// stop() ends the lifecycle: a load that has not started yet reports the server is stopping.
    #[test]
    fn stop_ends_the_lifecycle() {
        let (mut core, _) = lifecycle_core(ScriptedEngine { alive: false, ..ScriptedEngine::new() });
        core.stop();
        assert!(core.stopping.load(Ordering::SeqCst));
        let err = core.ensure_loaded().unwrap_err();
        assert!(matches!(err, ServerFailure::EngineDied(ref m) if m == "the server is stopping"), "{err}");
    }

    /// _say_died's wording: a death note already in the error stands alone; a different note is
    /// appended; an unknown note leaves the message bare. The log is named when there is one.
    #[test]
    fn the_died_line_explains_the_note() {
        let (core, _) = lifecycle_core(ScriptedEngine {
            death_note: "CUDA error".into(),
            log_path: Some("/var/log/basalt/m.log".into()),
            ..ScriptedEngine::new()
        });
        let line = core.died_line(&ServerFailure::EngineDied("CUDA error at layer 5".into()));
        assert_eq!(
            line,
            "[server] warning: CUDA error at layer 5 (the next request restarts it, log /var/log/basalt/m.log)"
        );
        let line = core.died_line(&ServerFailure::EngineDied("the engine ended".into()));
        assert_eq!(
            line,
            "[server] warning: the engine ended: CUDA error (the next request restarts it, log /var/log/basalt/m.log)"
        );

        let (core, _) = lifecycle_core(ScriptedEngine {
            death_note: String::new(),
            log_path: None,
            ..ScriptedEngine::new()
        });
        let line = core.died_line(&ServerFailure::EngineDied("the engine ended".into()));
        assert_eq!(line, "[server] warning: the engine ended (the next request restarts it)");
    }

    /// A VRAM floor any readable free memory clears loads without a wait.
    #[test]
    fn a_satisfied_vram_floor_loads() {
        let (mut core, eng) = lifecycle_core(ScriptedEngine { alive: false, ..ScriptedEngine::new() });
        core.min_free_vram_mib = 1; // any readable free VRAM clears this; an unreadable one skips the check
        core.ensure_loaded().unwrap();
        assert_eq!(eng.tries(), vec![None]);
    }

    /// A VRAM floor above the free memory is refused after the wait window, naming the floor and who
    /// holds the GPU. (Waits the 15s window: the free reading stays below the floor.)
    #[test]
    fn an_unsatisfied_vram_floor_is_refused() {
        let (mut core, _) = lifecycle_core(ScriptedEngine { alive: false, ..ScriptedEngine::new() });
        // A readable GPU is the premise: with none, free_vram_mib is None, the floor check is
        // skipped and the load succeeds, so there is nothing to refuse. Skip the same way vram.rs
        // skips its live NVML tests on a machine without a card.
        if core.free_vram_mib().is_none() {
            return;
        }
        core.min_free_vram_mib = 1_000_000; // above any card
        let err = core.ensure_loaded().unwrap_err();
        assert!(matches!(err, ServerFailure::GpuBusy(ref m) if m.contains("the GPU is in use")), "{err}");
        let ServerFailure::GpuBusy(m) = &err else { unreachable!() };
        assert!(m.contains("min_free_vram_mib"), "{m}");
        assert!(m.contains("stays unloaded until that is free"), "{m}");
    }

    /// before_load runs before the engine, and neither a successful nor a non-zero-exit hook bars the
    /// load (Python's subprocess.run only raises on OSError/timeout).
    #[test]
    fn before_load_runs_and_a_failure_loads_anyway() {
        let (mut core, eng) = lifecycle_core(ScriptedEngine { alive: false, ..ScriptedEngine::new() });
        core.before_load = Some("true".into());
        core.ensure_loaded().unwrap();
        assert_eq!(eng.tries(), vec![None], "the hook does not bar the load");

        let (mut core, eng) = lifecycle_core(ScriptedEngine { alive: false, ..ScriptedEngine::new() });
        core.before_load = Some("exit 3".into());
        core.ensure_loaded().unwrap();
        assert_eq!(eng.tries(), vec![None], "a non-zero exit is not a failure");
    }

    /// A VRAM reserve set before a load is reapplied after it.
    #[test]
    fn a_vram_reserve_is_reapplied_after_a_load() {
        let (mut core, eng) = lifecycle_core(ScriptedEngine { alive: false, ..ScriptedEngine::new() });
        core.vram_reserve = Some(2048);
        core.ensure_loaded().unwrap();
        assert_eq!(eng.reserves(), vec![2048]);
    }

    /// A runtime load (not the start-up's) uses the configured start_tries.
    #[test]
    fn a_runtime_load_uses_the_configured_tries() {
        let (mut core, eng) = lifecycle_core(ScriptedEngine { alive: false, ..ScriptedEngine::new() });
        core.start_tries = Some(3);
        core.ensure_loaded().unwrap();
        assert_eq!(eng.tries(), vec![Some(3)]);
    }

    /// wake_vram_check: nothing parked (or nothing recorded) is free; a card with free VRAM above its
    /// need is free; a card below its need names itself after the wait window.
    #[test]
    fn the_wake_vram_check_reports_who_holds_the_memory() {
        let (core, _) = lifecycle_core(ScriptedEngine::new());
        assert_eq!(core.wake_vram_check(None), None, "nothing parked is free");
        assert_eq!(core.wake_vram_check(Some(&HashMap::new())), None, "an empty park is free");
        // a card whose need any readable free clears is free (an unreadable card also passes)
        let mut parked = HashMap::new();
        parked.insert(0u32, 1u64);
        assert_eq!(core.wake_vram_check(Some(&parked)), None);
        // a need above any card is short: after the window the card names itself. Only a readable
        // card can be short — with no GPU every reading is None and the check finds nothing, so
        // this is skipped the same way vram.rs skips its live NVML tests without a card.
        if crate::vram::free_mib(0).is_some() {
            let mut big = HashMap::new();
            big.insert(0u32, 1_000_000_000u64);
            let who = core.wake_vram_check(Some(&big)).expect("a card below its need is reported");
            assert!(who.contains("GPU 0 needs"), "{who}");
            assert!(who.contains("the model stays asleep until that is free"), "{who}");
        }
    }

    // ─── the control commands: the ported service operations over a scripted engine ───

    /// A scripted engine for the control operations: every command's answer is set by the test, and
    /// every call is recorded (Python's `ControlledEngine` in test_sleep.py).
    struct ControlEngine {
        alive: bool,
        asleep: bool,
        can_sleep: bool,
        sleep_result: Result<(), ControlFailure>,
        sleep_calls: Mutex<usize>,
        trim_answer: Result<Map<String, Value>, ControlFailure>,
        trace_answer: Result<Map<String, Value>, ControlFailure>,
        clear_cache_answer: Result<Map<String, Value>, ControlFailure>,
        vram_answer: Result<Map<String, Value>, ControlFailure>,
        unload_result: Result<(), ServerFailure>,
        unload_calls: Mutex<usize>,
        held: Option<i64>,
    }

    impl ControlEngine {
        /// A loaded, awake engine that answers every control command successfully.
        fn new() -> ControlEngine {
            ControlEngine {
                alive: true,
                asleep: false,
                can_sleep: true,
                sleep_result: Ok(()),
                sleep_calls: Mutex::new(0),
                trim_answer: Ok(Map::new()),
                trace_answer: Ok(Map::new()),
                clear_cache_answer: Ok(Map::new()),
                vram_answer: Ok(Map::new()),
                unload_result: Ok(()),
                unload_calls: Mutex::new(0),
                held: None,
            }
        }
        fn sleep_count(&self) -> usize {
            *self.sleep_calls.lock().unwrap()
        }
        fn unload_count(&self) -> usize {
            *self.unload_calls.lock().unwrap()
        }
    }

    impl EngineFacts for ControlEngine {
        fn max_context(&self) -> u64 {
            4096
        }
        fn alive(&self) -> Option<bool> {
            Some(self.alive)
        }
        fn asleep(&self) -> bool {
            self.asleep
        }
        fn can_sleep(&self) -> bool {
            self.can_sleep
        }
        fn sleep(&self, _ram_check: &dyn Fn() -> Result<(), ControlFailure>) -> Result<(), ControlFailure> {
            *self.sleep_calls.lock().unwrap() += 1;
            self.sleep_result.clone()
        }
        fn supports_trim(&self) -> bool {
            true
        }
        fn trim(&self) -> Result<Map<String, Value>, ControlFailure> {
            self.trim_answer.clone()
        }
        fn supports_trace(&self) -> bool {
            true
        }
        fn trace(&self) -> Result<Map<String, Value>, ControlFailure> {
            self.trace_answer.clone()
        }
        fn supports_clear_cache(&self) -> bool {
            true
        }
        fn clear_cache(&self) -> Result<Map<String, Value>, ControlFailure> {
            self.clear_cache_answer.clone()
        }
        fn supports_vram(&self) -> bool {
            true
        }
        fn vram(&self, _reserve_mib: Option<i64>) -> Result<Map<String, Value>, ControlFailure> {
            self.vram_answer.clone()
        }
        fn supports_unload(&self) -> bool {
            true
        }
        fn unload(&self) -> Result<(), ServerFailure> {
            *self.unload_calls.lock().unwrap() += 1;
            self.unload_result.clone()
        }
        fn held_mib(&self) -> Option<i64> {
            self.held
        }
    }

    /// A service over a [`ControlEngine`]; the second half is the same engine for assertions.
    fn control_core(engine: ControlEngine) -> (ServiceCore<ByteTokenizer>, Arc<ControlEngine>) {
        let eng = Arc::new(engine);
        let facts: Arc<dyn EngineFacts> = eng.clone();
        let core = ServiceCore::new(facts, ByteTokenizer, Box::new(Qwen::new()), "m", None);
        (core, eng)
    }

    /// test_sleep.py's sleeping engine: the SLEEP command runs and the model answers "asleep"; an
    /// external sleep holds the GPU until POST /wake, a held one does not.
    #[test]
    fn a_sleeping_engine_answers_asleep() {
        let (mut core, eng) = control_core(ControlEngine::new());
        let out = core.sleep(None, None, false).unwrap();
        assert_eq!(out.status, "asleep");
        assert_eq!(eng.sleep_count(), 1);
        assert!(!core.external_sleep, "a held sleep does not hold the GPU");

        let (mut core, eng) = control_core(ControlEngine::new());
        let out = core.sleep(None, None, true).unwrap();
        assert_eq!(out.status, "asleep");
        assert!(core.external_sleep, "an external sleep holds the GPU until POST /wake");
        assert_eq!(eng.sleep_count(), 1);
    }

    /// test_sleep.py:182-184's unsupported engine: an engine without the sleep command answers the
    /// refusal, and the engine is never asked.
    #[test]
    fn an_engine_without_the_sleep_command_is_unsupported() {
        let (mut core, eng) = control_core(ControlEngine {
            can_sleep: false,
            ..ControlEngine::new()
        });
        let out = core.sleep(None, None, false).unwrap();
        assert_eq!(out.status, "unsupported");
        assert_eq!(out.reason.as_deref(), Some("this engine cannot sleep"));
        assert_eq!(eng.sleep_count(), 0, "the engine is never asked");
    }

    /// test_sleep_control.py:101-107's RAM refusal: a RamShort leaves the model awake, and the
    /// outcome carries the refusal's numbers (Python's `.fields`).
    #[test]
    fn a_ram_refusal_leaves_the_model_awake() {
        let (mut core, _) = control_core(ControlEngine {
            sleep_result: Err(ControlFailure::Ram(RamShort::new(1, 2, 3, false))),
            ..ControlEngine::new()
        });
        let out = core.sleep(None, None, false).unwrap();
        assert_eq!(out.status, "no ram");
        assert_eq!(out.reason.as_deref(), Some("the GPU state would not fit in RAM"));
        assert_eq!(out.fields.get("ram_free_mib").and_then(Value::as_i64), Some(1));
        assert_eq!(out.fields.get("state_mib").and_then(Value::as_i64), Some(2));
        assert_eq!(out.fields.get("keep_mib").and_then(Value::as_i64), Some(3));
    }

    /// test_sleep_control.py:108's engine that ended: a sleep of nothing answers "not loaded".
    #[test]
    fn a_sleep_of_nothing_answers_not_loaded() {
        let (mut core, eng) = control_core(ControlEngine {
            alive: false,
            ..ControlEngine::new()
        });
        let out = core.sleep(None, None, false).unwrap();
        assert_eq!(out.status, "not loaded");
        assert_eq!(eng.sleep_count(), 0);
    }

    /// test_sleep.py:255-269's idle sleep: before the idle clock runs out the engine is left awake
    /// ("busy"); a refused idle sleep is remembered, and the next one answers without asking the
    /// engine again.
    #[test]
    fn an_idle_sleep_waits_for_the_idle_clock() {
        let (mut core, eng) = control_core(ControlEngine::new());
        core.last_request_at = Some(now());
        let out = core.sleep(Some(60.0), None, false).unwrap();
        assert_eq!(out.status, "busy");
        assert_eq!(out.reason.as_deref(), Some("not idle for 60 s yet"));
        assert_eq!(eng.sleep_count(), 0);

        // The idle clock has run out: the engine sleeps, and the refusal is remembered.
        let (mut core, eng) = control_core(ControlEngine {
            sleep_result: Err(ControlFailure::Refused("the engine refused".into())),
            ..ControlEngine::new()
        });
        core.last_request_at = Some(now() - 120.0);
        let out = core.sleep(Some(60.0), None, false).unwrap();
        assert_eq!(out.status, "unsupported");
        assert_eq!(out.reason.as_deref(), Some("the engine refused"));
        let out = core.sleep(Some(60.0), None, false).unwrap();
        assert_eq!(out.status, "unsupported");
        assert_eq!(
            out.reason.as_deref(),
            Some("the engine refused an idle sleep after the last request")
        );
        assert_eq!(eng.sleep_count(), 1, "the remembered refusal is not asked again");
    }

    /// test_lifecycle.py's unload: a loaded engine stops ("unloaded"), and nothing loaded answers
    /// "not loaded" without the engine being asked.
    #[test]
    fn the_unload_answers_the_engine() {
        let (mut core, eng) = control_core(ControlEngine::new());
        let out = core.unload(None).unwrap();
        assert_eq!(out.status, "unloaded");
        assert_eq!(eng.unload_count(), 1);

        let (mut core, eng) = control_core(ControlEngine {
            alive: false,
            ..ControlEngine::new()
        });
        let out = core.unload(None).unwrap();
        assert_eq!(out.status, "not loaded");
        assert_eq!(eng.unload_count(), 0);
    }

    /// test_trim.py's trim: the engine's answer rides the outcome, nothing loaded answers "not
    /// loaded", and an asleep engine does not trim.
    #[test]
    fn the_trim_answers_the_engine() {
        let (mut core, _) = control_core(ControlEngine {
            trim_answer: Ok({
                let mut answer = Map::new();
                answer.insert("before_mib".into(), Value::from(100));
                answer.insert("after_mib".into(), Value::from(200));
                answer
            }),
            ..ControlEngine::new()
        });
        let out = core.trim(Duration::from_secs_f64(TRIM_FIFO_WAIT_S)).unwrap();
        assert_eq!(out.get("status").and_then(Value::as_str), Some("ok"));
        assert_eq!(out.get("before_mib").and_then(Value::as_i64), Some(100));
        assert_eq!(out.get("after_mib").and_then(Value::as_i64), Some(200));

        let (mut core, _) = control_core(ControlEngine {
            alive: false,
            ..ControlEngine::new()
        });
        let out = core.trim(Duration::from_secs_f64(TRIM_FIFO_WAIT_S)).unwrap();
        assert_eq!(out.get("status").and_then(Value::as_str), Some("not loaded"));

        let (mut core, _) = control_core(ControlEngine {
            asleep: true,
            ..ControlEngine::new()
        });
        let out = core.trim(Duration::from_secs_f64(TRIM_FIFO_WAIT_S)).unwrap();
        assert_eq!(out.get("status").and_then(Value::as_str), Some("asleep"));
    }

    /// test_trace.py and test_cache_clear.py's answers: the engine's dump and the cache's figures
    /// ride the outcome; a cache clear of nothing is refused.
    #[test]
    fn the_trace_and_cache_clear_answer_the_engine() {
        let (core, _) = control_core(ControlEngine {
            trace_answer: Ok({
                let mut answer = Map::new();
                answer.insert("path".into(), Value::String("/tmp/trace.json".into()));
                answer
            }),
            clear_cache_answer: Ok({
                let mut answer = Map::new();
                answer.insert("cleared".into(), Value::from(7));
                answer
            }),
            ..ControlEngine::new()
        });
        let out = core.trace().unwrap();
        assert_eq!(out.get("path").and_then(Value::as_str), Some("/tmp/trace.json"));
        let out = core.clear_cache().unwrap();
        assert_eq!(out.get("cleared").and_then(Value::as_i64), Some(7));

        let (core, _) = control_core(ControlEngine {
            alive: false,
            ..ControlEngine::new()
        });
        let err = core.clear_cache().unwrap_err();
        assert!(
            matches!(err, ControlFailure::Refused(ref message) if message.contains("not loaded")),
            "{err:?}"
        );
    }

    /// test_vram_queue.py's resize: with no request running the reserve applies at once, the engine
    /// is asked, and the reserve is remembered.
    #[test]
    fn a_vram_resize_applies_at_once_when_nothing_runs() {
        let (mut core, _) = control_core(ControlEngine {
            vram_answer: Ok({
                let mut answer = Map::new();
                answer.insert("vram_free_mib".into(), Value::from(4096));
                answer
            }),
            ..ControlEngine::new()
        });
        let (out, starts_worker) = core.vram(Some(2048)).unwrap();
        assert_eq!(out.get("status").and_then(Value::as_str), Some("ok"));
        assert_eq!(out.get("vram_free_mib").and_then(Value::as_i64), Some(4096));
        assert!(!starts_worker, "an applied resize needs no worker");
        assert_eq!(core.vram_reserve, Some(2048), "the reserve is remembered");
    }

    /// test_vram_queue.py's queued resize: with a request running the resize queues and the worker
    /// must take it; the reserve is not applied yet.
    #[test]
    fn a_vram_resize_during_a_request_is_queued() {
        let (mut core, _) = control_core(ControlEngine::new());
        core.status.lock().unwrap().busy = true;
        let (out, starts_worker) = core.vram(Some(2048)).unwrap();
        assert_eq!(out.get("status").and_then(Value::as_str), Some("pending"));
        assert_eq!(out.get("reserve_mib").and_then(Value::as_i64), Some(2048));
        assert!(starts_worker, "the queued resize needs the worker");
        assert_eq!(core.vram_reserve, None, "the queued resize is not applied yet");
    }
}