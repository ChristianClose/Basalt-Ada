#[allow(unused_imports)]
use super::*;

impl<T: CoreTokenizer + ControlSource + DetokSource> ServiceCore<T> {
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

    /// Python's `svc.engine.close()` — the router's shutdown seam: end the engine process and
    /// close any attached vision sidecar/workdir.
    pub fn close(&mut self) -> Result<(), String> {
        let res = self.engine.close();
        if let Some(vision) = self.vision.as_ref() {
            if let Ok(mut v) = vision.lock() {
                v.close();
            }
        }
        res
    }
}

/// A figure off an engine's answer line, as the server-window lines print it: Python's f-string
/// reads a missing figure as `None`.
pub(super) fn figure_text(figure: Option<&Value>) -> String {
    match figure {
        Some(figure) => figure.to_string(),
        None => "None".to_string(),
    }
}

/// Python's `_sleep_fits` over an engine and a card: the engine's own memory (its process's VRAM,
/// else the card's used VRAM) against the machine's available RAM, with
/// [`SLEEP_RAM_MARGIN_MIB`] left free. The free-function shape lets the sleep's `fits` closure run
/// over a clone of the engine seam while the sleep mutates the core.
pub(super) fn default_sleep_fits(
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
fn wait_stop_or_timeout(stop_cv: &(Mutex<bool>, std::sync::Condvar), wait: Duration) -> bool {
    let guard = stop_cv.0.lock().unwrap_or_else(|e| e.into_inner());
    if *guard {
        return true;
    }
    let (guard, _) = stop_cv.1.wait_timeout(guard, wait).unwrap_or_else(|e| e.into_inner());
    *guard
}

/// The `loop()` thread of Python's `start_idle_sleep` (`service_load.py:558-562`): waits on
/// `stop_cv` for `max(1.0, min(30.0, idle / 4.0))` seconds so shutdown wakes it immediately.
pub(crate) fn spawn_idle_sleep_thread<T: CoreTokenizer + ControlSource + DetokSource + 'static>(
    core: Arc<Mutex<ServiceCore<T>>>,
    idle: f64,
) {
    let (stopping, stop_cv) = {
        let c = core.lock().unwrap();
        (Arc::clone(&c.stopping), Arc::clone(&c.stop_cv))
    };
    let beat = Duration::from_secs_f64((idle / 4.0).max(1.0).min(30.0));
    std::thread::spawn(move || loop {
        if stopping.load(Ordering::SeqCst) || wait_stop_or_timeout(&stop_cv, beat) {
            break;
        }
        if stopping.load(Ordering::SeqCst) {
            break;
        }
        if let Err(e) = core.lock().unwrap().sleep(Some(idle), None, false) {
            println!("[server] warning: idle sleep failed ({})", e.message());
        }
    });
}

/// The `loop()` thread of Python's `start_idle_unload` (`service_load.py:605-614`): waits on
/// `stop_cv` for `max(1.0, min(30.0, idle / 4.0))` seconds so shutdown wakes it immediately, then
/// calls `unloader(Some(idle))` (typically `router.unload`).
pub(crate) fn spawn_idle_unload_thread(
    stopping: Arc<std::sync::atomic::AtomicBool>,
    stop_cv: Arc<(Mutex<bool>, std::sync::Condvar)>,
    idle: f64,
    unloader: Box<dyn Fn(Option<f64>) -> Result<Outcome, ControlFailure> + Send>,
) -> std::thread::JoinHandle<()> {
    let beat = Duration::from_secs_f64((idle / 4.0).max(1.0).min(30.0));
    std::thread::spawn(move || loop {
        if stopping.load(Ordering::SeqCst) || wait_stop_or_timeout(&stop_cv, beat) {
            break;
        }
        if stopping.load(Ordering::SeqCst) {
            break;
        }
        if let Err(e) = unloader(Some(idle)) {
            println!("[server] warning: idle unload failed ({})", e.message());
        }
    })
}

/// The job cell's recorded error, back as the [`ControlFailure`] Python's `raise mine["error"]`
/// re-raises: Python's `job["error"] = err` keeps the exception object; the job cell is a JSON map,
/// so the variant's kind and message are recorded as a tagged figure and raised back. The figure
/// never reaches a client: the queue drops the job once its bookkeeping is done.
pub(super) fn error_figure(error: &ControlFailure) -> Value {
    let kind = match error {
        ControlFailure::Refused(_) | ControlFailure::Ram(_) => "refused",
        ControlFailure::Timeout(_) => "timeout",
        ControlFailure::Engine(_) => "engine",
    };
    json!({ "kind": kind, "message": error.message() })
}

/// [`error_figure`] read back.
pub(super) fn control_failure_of_figure(figure: &Value) -> ControlFailure {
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
