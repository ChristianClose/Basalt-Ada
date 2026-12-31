#[allow(unused_imports)]
use super::*;

impl<T: CoreTokenizer + ControlSource + DetokSource> ServiceCore<T> {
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

    /// Python's `start_idle_unload` (`service_load.py:598-603`) minus its thread.
    pub fn idle_unload_plan(&self) -> Option<f64> {
        if self.idle_unload_s <= 0.0 || !self.engine.supports_unload() {
            return None;
        }
        println!("[server] model unloads after {} s idle", self.idle_unload_s);
        Some(self.idle_unload_s)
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
}
