#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// The engine as the service's engine seam — the facts half of the EngineControl surface.
//
// `ServiceCore` reads the engine live through the `EngineFacts` seam (`crate::service_core`), the
// Rust counterpart of Python's `getattr(engine, ...)` reads. This is the production implementation
// over the resident `Engine`: the facts the engine states at start-up — the context size from its
// READY line, its `INFO` facts, and the slot count parsed from `batch_slots`.
//
// The `generate` bridge below lands the production `EngineFacts::generate` (p4-engine-control): it
// drives `engine_solo::generate_once` over the live engine, so the server serves a completion over a
// real engine instead of the trait default's zero tokens. The sleep/wake seam below lands the
// lifecycle exchange over the real child — the driver's checkpoint/restore with the SLEEP/WAKE
// commands — and the state reads that go with it (`asleep`/`restore_s`/`death_note`). The unload
// family (`supports_unload`/`unload`/`close`/`discard`/`reap`/`unloaded`) lands below too: the
// QUIT/terminate/kill ladder over the real child. The run figures the generate bridge persists
// (`last`/`gen`/`progress`/`prefill_tok_s_mean`/`prompt_progress`) and the console the slot table
// and metrics read (`console`, fed by the per-request reader) land with it; `window_stats` and
// `queue_depth` — the engine's slot machinery — and the rest (`restart`/`apply_vram_reserve`/
// `log_path`/`exit_code`/`load_status`) follow with the wider EngineControl port; until then the
// trait's defaults stand in, so an engine that cannot be asked reads as "does not report it",
// exactly as Python's `getattr` defaults do.
// ---------------------------------------------------------------------------
impl EngineFacts for Engine {
    /// The context size the engine reported at READY (Python's `engine.max_context`).
    fn max_context(&self) -> u64 {
        self.max_context()
    }

    /// Python's `hasattr(engine, "restart")` (`process.py:660`): the process engine restarts, so
    /// the console's `/props` reports `models_autoload` true for it.
    fn supports_restart(&self) -> bool {
        true
    }

    /// Python's `engine.takes_text` (`process.py:148`): the process engine tokenizes a text prompt
    /// (sent as GENT) when it stated `INFO text_prompt`, so a text-only prompt is sent as text and the
    /// engine settles its count. An engine that stated none takes ids only.
    fn takes_text(&self) -> bool {
        self.takes_text_prompt()
    }

    /// The engine's slot count (Python's `engine.batch`): the `batch_slots` INFO fact it reported at
    /// start-up, 0 when it reported none — the same fact [`Engine::batch`] parses.
    fn batch(&self) -> u64 {
        self.batch() as u64
    }

    /// Python's `EngineSlots.queue_depth` (`process_slots.py:366-369`): requests waiting for the
    /// engine or a free slot — the held [`SlotState`]'s real count, `waiting + admission.len()`.
    /// What fills that count is the batched path's admission (`_take_control`, the
    /// `AdmissionQueue.join` line, `process_batch.py:246`) — a later slice; a solo engine's line
    /// is always empty, so this reads `Some(0)`, the real figure Python's solo engine states.
    fn queue_depth(&self) -> Option<i64> {
        Some(self.slots.lock().unwrap_or_else(|e| e.into_inner()).queue_depth() as i64)
    }

    /// The engine's `INFO` facts gathered during start-up (Python's `engine.info`, which the engine
    /// always carries). The start-up parses each fact into a string, so they are handed on as JSON
    /// strings.
    fn info(&self) -> Option<Map<String, Value>> {
        let mut info = Map::new();
        for (key, value) in self.info.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            info.insert(key.clone(), Value::String(value.clone()));
        }
        Some(info)
    }

    /// The context the engine stated when it last came up (Python's `self.known_ctx`,
    /// `process.py:467`): `_activate` sets it from the READY's context and `_start` never resets
    /// it, so it survives a failed restart — the service's `again` check reads it to tell a first
    /// load from a load after the engine died.
    fn known_ctx(&self) -> u64 {
        self.known_ctx.load(Ordering::SeqCst)
    }

    /// Python's `ProcessEngine.generate` driving `_generate_once`: bridge one pass to
    /// [`generate_once`] over the live engine. The pass's prompt, cap, sampling and events become the
    /// [`SoloRequest`]/[`SoloEngine`] the run reads; the engine's stdin and child are reached through
    /// the synchronous adapters above, and the lifetime reader's stdout channel is drained into the
    /// per-request run's queues by [`feed_run_stdout`]. This is the production `impl` the trait
    /// default (an engine that generates nothing and drains at once) stood in for until now.
    fn generate(
        &self,
        pass: &mut EnginePass<'_>,
        emit: &mut dyn FnMut(SoloYield) -> SoloFlow,
    ) -> Result<(), SoloFailure> {
        // The engine's primitives (the request lock, stdin, the child) are tokio's, and this seam is
        // synchronous: the service pipeline calls it from a runtime worker — the async handler calls
        // `run_raw` directly — where a bare `block_on` panics with "cannot start a runtime from within
        // a runtime". `block_in_place` tells the runtime this worker is blocking, so the bridge's
        // `block_on` calls and the Condvar wait inside `generate_once` run while the lifetime reader
        // and the per-request feeder drive the engine on the other workers. The encode seam makes the
        // same crossing from a dedicated blocking thread. [`Engine::block_on_server`] makes the
        // crossing from a bare thread too — entering its runtime context, which is what the
        // `Handle::current()` calls inside the bridge below need — so this seam does not depend on
        // its caller's position. The bridge drives its own `block_on` per pipe access, so the
        // crossing hands it the context rather than wrapping it in a future of its own.
        self.block_on_server(move |_runtime| self.generate_blocking(pass, emit))
    }

    /// Python's `Engine.alive`: whether the engine's process is still running. `ServiceCore::loaded`
    /// reads it (`alive().unwrap_or(true)`), so an engine that does not answer would read as loaded
    /// forever; the child's own state is the truth. This is the one engine seam that reaches the async
    /// child, so it is the one that must cross onto a runtime — and its callers are not all runtime
    /// workers: the telemetry sampler's and the VRAM worker's are bare threads. A worker blocks in
    /// place, yielding itself so the lifetime reader and the per-request feeder keep driving the
    /// engine; a bare thread blocks directly on the runtime [`start`] captured in [`Engine::rt`].
    /// Python's `Engine.alive` is a plain `proc.poll()`; this is the tokio crossing that stands in.
    fn alive(&self) -> Option<bool> {
        if self.ended.load(Ordering::SeqCst) {
            return Some(false);
        }
        if let Ok(mut guard) = self.child.try_lock() {
            return Some(matches!(guard.as_mut().map(Child::try_wait), Some(Ok(None))));
        }
        Some(self.block_on_server(|runtime| {
            runtime.block_on(async {
                matches!(
                    self.child.lock().await.as_mut().map(Child::try_wait),
                    Some(Ok(None))
                )
            })
        }))
    }

    /// Python's `engine.can_sleep`: whether the driver can suspend the process at all — the same read
    /// `EngineControl.can_sleep` makes (`suspend.available()`), so an engine on a driver without the
    /// cgroup seam keeps the "cannot sleep" behaviour.
    fn can_sleep(&self) -> bool {
        suspend::available()
    }

    /// Python's `self.asleep` (`process_control.py:288`): the engine gave its VRAM back and is parked.
    fn asleep(&self) -> bool {
        self.asleep.load(Ordering::SeqCst)
    }

    /// Python's `EngineControl.sleep` (`process_control.py:271`): the SLEEP command gives the expert
    /// cache's VRAM back, then the driver moves the rest of the engine's GPU state to host memory
    /// and releases the VRAM. `ram_check` — asked once the cache is down — says why the rest would
    /// not fit in RAM; on a refusal the engine wakes itself back and returns it, as it was.
    fn sleep(&self, ram_check: &dyn Fn() -> Result<(), ControlFailure>) -> Result<(), ControlFailure> {
        // Python: `with self.sleep_lock:`.
        let _sleep_guard = self.sleep_guard();
        // Python: `out = self._vram_command("SLEEP", timeout)` — the VRAM family's reply shape.
        self.control_command("SLEEP", "SLEEP", VRAM_REPLY_PREFIX, SLEEP_TIMEOUT_S, true)?;
        // Python: `why = ram_check() ...; held = None; if why is None: held = process_by_gpu;
        //          why = suspend.suspend(...)`.
        let mut why = ram_check().err();
        let mut parked = None;
        if why.is_none() {
            let pid = self.pid().unwrap_or(0);
            // What the driver is about to move out of VRAM, per card (Python's `vram.process_by_gpu`).
            parked = vram::process_by_gpu(pid, None).map(|held| held.into_iter().collect());
            why = suspend::suspend(pid as i32).map(ControlFailure::Refused);
        }
        if let Some(why) = why {
            // Python: the engine wakes itself back, then the refusal is raised — a RamShort keeps
            // its numbers, and so does its variant here.
            self.control_command("WAKE", "WAKE", VRAM_REPLY_PREFIX, SLEEP_TIMEOUT_S, true)?;
            return Err(why);
        }
        *self.parked.lock().unwrap_or_else(|e| e.into_inner()) = parked;
        self.asleep.store(true, Ordering::SeqCst);
        Ok(())
    }

    /// Python's `EngineControl.wake` (`process_control.py:290`): the driver puts the GPU state back,
    /// then the WAKE command refills the expert cache from RAM. `vram_check` — asked first — says
    /// why the VRAM the state needs is not free (`WakeBlocked`: the engine untouched and still
    /// asleep). When the GPU state or the caches cannot come back, the engine is ended here and its
    /// death note is the failed wake, so the caller's load starts it again at once.
    fn wake(
        &self,
        vram_check: &dyn Fn(Option<&HashMap<u32, u64>>) -> Option<String>,
    ) -> Result<(), ServerFailure> {
        // Python: `with self.sleep_lock:`.
        let _sleep_guard = self.sleep_guard();
        // Python: `why = vram_check(self.parked) if vram_check is not None else None`.
        let parked = self.parked.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some(why) = vram_check(parked.as_ref()) {
            return Err(ServerFailure::WakeBlocked(why));
        }
        // Python: `t = time.time(); why = suspend.resume(self.proc.pid);
        //          self.restore_s = time.time() - t`.
        let pid = self.pid().unwrap_or(0);
        let started = std::time::Instant::now();
        let why = suspend::resume(pid as i32);
        self.restore_s
            .store(started.elapsed().as_secs_f64().to_bits(), Ordering::SeqCst);
        let mut why = why;
        if why.is_none() {
            // Python: the engine is awake and the WAKE command refills the caches. Its ValueError
            // (an ERR reply) reads as the why that ends the engine below; its EngineDied family
            // propagates — the engine is already retired by the command's own timeout path.
            self.asleep.store(false, Ordering::SeqCst);
            match self.control_command("WAKE", "WAKE", VRAM_REPLY_PREFIX, WAKE_TIMEOUT_S, true) {
                Ok(_) => return Ok(()),
                Err(ControlFailure::Refused(message)) => why = Some(message),
                // Python catches `ValueError`: a RamShort's message is its `str()`.
                Err(ControlFailure::Ram(ram)) => why = Some(ram.to_string()),
                Err(ControlFailure::Engine(failure)) => return Err(failure),
                // Unreachable: the VRAM family retires on a timeout, so Python raises EngineDied here.
                Err(ControlFailure::Timeout(message)) => {
                    return Err(ServerFailure::EngineDied(message));
                }
            }
        }
        // Python: `self.asleep = False; self.silent_note = f"waking the model failed ({why})";
        //          self.ended = True; self._kill_silent(self.proc); raise EngineDied(why)`.
        self.asleep.store(false, Ordering::SeqCst);
        let why = why.unwrap_or_default();
        *self.silent_note.lock().unwrap_or_else(|e| e.into_inner()) =
            Some(format!("waking the model failed ({why})"));
        self.ended.store(true, Ordering::SeqCst);
        self.kill_silent();
        Err(ServerFailure::EngineDied(why))
    }

    /// Python's `engine.restore_s`: the seconds the driver's state restore took; 0.0 until a wake.
    fn restore_s(&self) -> f64 {
        f64::from_bits(self.restore_s.load(Ordering::SeqCst))
    }

    /// Python's `engine.death_note()` (`process.py:567`): why the engine last ended. A silent note
    /// — a retirement or a failed wake — is the answer; the Python then falls back to the engine's
    /// log-file tail and exit status, which this engine's stderr ring does not retain, so it reads
    /// "" until that port lands.
    fn death_note(&self) -> String {
        self.silent_note
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .unwrap_or_default()
    }

    /// Python's `hasattr(engine, "unload")` (`process.py:628`): the production engine answers the
    /// unload seam, so the service's unload path runs instead of skipping it.
    fn supports_unload(&self) -> bool {
        true
    }

    /// Python's `getattr(engine, "unloaded", False)` (`process.py:631`): the engine was explicitly
    /// unloaded, not crashed.
    fn unloaded(&self) -> bool {
        self.unloaded.load(Ordering::SeqCst)
    }

    /// Python's `Engine.unload()` (`process.py:628`): release a loaded engine's resources without
    /// restarting it — close under the sleep lock, then `unloaded = True`. The `Err` is Python's
    /// `EngineStuck` from the close.
    fn unload(&self) -> Result<(), ServerFailure> {
        // Python: `with self.sleep_lock:` — reentrant into close; the locked inner method stands in
        // for the reentrancy, as in `sleep`/`wake`.
        let _sleep_guard = self.sleep_guard();
        self.block_on_server(|runtime| {
            runtime
                .block_on(async { self.close_locked().await })
                .map_err(ServerFailure::EngineStuck)
        })?;
        self.unloaded.store(true, Ordering::SeqCst);
        Ok(())
    }

    /// Python's `Engine.close()` (`process.py:875`): end the engine — QUIT, then terminate, then
    /// kill, 20 s each; `EngineStuck` if it still runs.
    fn close(&self) -> Result<(), String> {
        // Python: `with self.sleep_lock: self._close()`.
        let _sleep_guard = self.sleep_guard();
        self.block_on_server(|runtime| runtime.block_on(async { self.close_locked().await }))
    }

    /// Python's `Engine.discard()` (`process.py:636`): end a parked engine without giving its GPU
    /// state back — the VRAM it left is in use by another model, so it is killed where it sleeps
    /// and its RAM-only conversations are lost. Then the unload, as Python's does.
    fn discard(&self) -> Result<(), String> {
        let _sleep_guard = self.sleep_guard();
        self.block_on_server(|runtime| {
            runtime.block_on(async {
                // Python: `if self.asleep and self.proc is not None: self.asleep = False;
                //          proc.kill(); proc.wait(20)` — best effort. A parked engine gets no QUIT
                // (its CUDA state is gone) and no state back; it is killed where it sleeps.
                if self.asleep.swap(false, Ordering::SeqCst) {
                    #[cfg(unix)]
                    let kill = libc::SIGKILL;
                    #[cfg(not(unix))]
                    let kill = 9;
                    self.signal_child(kill).await;
                    let _ = self.wait_exited(QUIT_TIMEOUT).await;
                }
                // Python: `self.unload()` — the close under the same lock, then the flag.
                self.close_locked().await?;
                self.unloaded.store(true, Ordering::SeqCst);
                Ok(())
            })
        })
    }

    /// Python's `Engine.reap()` (`process.py:855`): collect the child of an engine that already
    /// ended (a retirement, a stall, a crash) — it may still be releasing GPU/RAM, and the load
    /// path's free-VRAM check would otherwise blame another program. A live child is left to its
    /// own end; an already-closed engine has no child left.
    fn reap(&self) -> Result<(), ServerFailure> {
        let _sleep_guard = self.sleep_guard();
        self.block_on_server(|runtime| {
            runtime.block_on(async {
                // Python: `if self.proc is not None and not self.alive(): self._reaped =
                //          self.proc; self.close()`. The `_reaped` returncode — kept for the
                // death note — awaits that port.
                if self.ended.load(Ordering::SeqCst) || self.alive().await {
                    return Ok(());
                }
                self.close_locked().await.map_err(ServerFailure::EngineStuck)
            })
        })
    }

    /// Python's `getattr(engine, "last", None)` (`process.py:337`): the most recent DONE's figures —
    /// the generate bridge persists each completed run's state, stamped with the durable rebind
    /// generation. `None` until the first run completes.
    fn last(&self) -> Option<RunState> {
        self.run_figs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .last
            .clone()
    }

    /// Python's `getattr(engine, "gen", ...)` (`process.py:302`): the engine process's generation —
    /// this engine reports the one activation it has had.
    fn gen(&self) -> Option<i64> {
        Some(self.gen.load(Ordering::SeqCst) as i64)
    }

    /// Python's `getattr(engine, "progress", None)` (`process.py:343`): the engine-level `(read,
    /// total)` of the last PP/PL line of any request — the latest run's, `None` until a run has
    /// read a prompt.
    fn progress(&self) -> Option<(i64, i64)> {
        self.run_figs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .progress
    }

    /// Python's `getattr(engine, "prefill_tok_s_mean", ...)` (`process.py:342`): the engine-level
    /// prefill mean from the last PL line — the latest run's, `None` until a run has stated one.
    fn prefill_tok_s_mean(&self) -> Option<f64> {
        self.run_figs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .prefill_tok_s_mean
    }

    /// Python's `engine.prompt_progress()` (`process.py:244`): the prompt-read state — Python keeps
    /// it thread-local (the request thread's own read); this engine-level seam reports the latest
    /// run's, so a read during a pass sees the previous pass's state until the pass completes. The
    /// state is empty until a PP/PL/RESUME line fills it, as Python's `tl.state` is.
    fn prompt_progress(&self) -> Option<ProgressState> {
        Some(
            self.run_figs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .prompt_state
                .clone(),
        )
    }

    /// Python's `ProcessEngine.window_stats` (`process.py:203-205`): the `(windows, tokens)` of
    /// the batch windows the engine run in progress counted off its `BT` lines. Python keeps them
    /// thread-local (`tl.windows`/`tl.tokens`) and the batched path fills them — `_count_window`
    /// on a `BT` line (`process_batch.py:461`), `_reset_windows` at a run's start
    /// (`process_batch.py:29`) — and that port lands with the batched path; this engine-level
    /// seam then reports the latest run's, exactly as it does for `prompt_progress` above. Until
    /// then a solo engine never counts a window: the figures read `(0, 0)`, the
    /// `getattr(tl, "windows", 0)` default Python's own solo engine returns.
    fn window_stats(&self) -> Option<(i64, i64)> {
        let figs = self.run_figs.lock().unwrap_or_else(|e| e.into_inner());
        Some((figs.windows, figs.tokens))
    }

    /// Python's `engine.console` (`process.py:172`): the console the slot table, the metrics and the
    /// Prometheus snapshot read their per-slot and per-expert figures from. Python keeps it on the
    /// engine's cached run, so it accumulates across requests; this engine's console is its own and
    /// the per-request reader feeds it (Python's reader feeds it from `process_run.py:107-108`).
    fn console(&self) -> Option<Arc<ConsoleLines>> {
        Some(Arc::clone(&self.console))
    }

    /// Python's `engine.proc.pid`: the engine process's PID, for the sleep's RAM check and the
    /// unload's accounting.
    fn pid(&self) -> Option<u32> {
        self.block_on_server(|runtime| {
            runtime.block_on(async { self.child.lock().await.as_ref().and_then(Child::id) })
        })
    }

    /// Python's `engine.held_mib()`: the RAM the engine's process holds besides file-backed pages —
    /// anonymous plus shared, summed from its `/proc/PID/status` — and `None` where that is
    /// unreadable or missing either figure, exactly as Python's `held_mib` returns `None`.
    fn held_mib(&self) -> Option<i64> {
        let pid = self.pid()?;
        let status = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
        let mut total_kb: i64 = 0;
        let mut found = 0;
        for line in status.lines() {
            for key in ["RssAnon", "RssShmem"] {
                if let Some(rest) = line.strip_prefix(&format!("{key}:")) {
                    if let Some(kb) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|value| value.parse::<i64>().ok())
                    {
                        total_kb += kb;
                        found += 1;
                    }
                }
            }
        }
        (found == 2).then(|| total_kb >> 10)
    }

    /// Python's `hasattr(engine, "trim")`: the production engine answers the TRIM command.
    fn supports_trim(&self) -> bool {
        true
    }

    /// Python's `engine.trim()`: the TRIM command's free-RAM figures, parsed off its reply exactly as
    /// `_vram_command` parses them.
    fn trim(&self) -> Result<Map<String, Value>, ControlFailure> {
        let reply = self.control_command("TRIM", "TRIM", TRIM_REPLY_PREFIX, TRIM_TIMEOUT_S, true)?;
        Ok(reply_figures(&reply))
    }

    /// Python's `hasattr(engine, "trace")`: the production engine answers the TRACE command.
    fn supports_trace(&self) -> bool {
        true
    }

    /// Python's `engine.trace()`: the flight recorder's answer. `trace` reads `TRACE path=<file>` as
    /// `{"path": ...}` and `TRACE ERR <reason>` as its `ValueError`.
    fn trace(&self) -> Result<Map<String, Value>, ControlFailure> {
        let reply =
            self.control_command("TRACE", "TRACE", TRACE_REPLY_PREFIX, TRACE_TIMEOUT_S, false)?;
        let reply = reply.trim();
        if let Some(path) = reply.strip_prefix("TRACE path=") {
            let mut out = Map::new();
            out.insert("path".to_string(), Value::String(path.to_string()));
            return Ok(out);
        }
        let reason = reply.strip_prefix("TRACE ERR").map(str::trim).unwrap_or("");
        Err(ControlFailure::Refused(
            if reason.is_empty() {
                "the engine refused the trace dump".to_string()
            } else {
                reason.to_string()
            },
        ))
    }

    /// Python's `hasattr(engine, "clear_cache")`: the production engine has a conversation cache.
    fn supports_clear_cache(&self) -> bool {
        true
    }

    /// Python's `engine.clear_cache()`: the CACHE CLEAR command's emptied figures, parsed off its
    /// reply exactly as `clear_cache` parses them; `CACHE ERR <reason>` is its `ValueError`.
    fn clear_cache(&self) -> Result<Map<String, Value>, ControlFailure> {
        let reply = self.control_command(
            "CACHE CLEAR",
            "CACHE CLEAR",
            CACHE_REPLY_PREFIX,
            CACHE_TIMEOUT_S,
            false,
        )?;
        let reply = reply.trim();
        if let Some(reason) = reply.strip_prefix("CACHE ERR") {
            let reason = reason.trim();
            return Err(ControlFailure::Refused(
                if reason.is_empty() {
                    "the engine refused to clear the cache".to_string()
                } else {
                    reason.to_string()
                },
            ));
        }
        Ok(reply_figures(reply))
    }

    /// Python's `hasattr(engine, "vram")`: the production engine answers the VRAM command.
    fn supports_vram(&self) -> bool {
        true
    }

    /// Python's `engine.vram(reserve_mib)`: the VRAM command's figures, parsed off its reply exactly
    /// as `_vram_command` parses them. `Some(reserve)` resizes the expert cache to leave that much
    /// free; `None` asks for the starting reserve.
    fn vram(&self, reserve_mib: Option<i64>) -> Result<Map<String, Value>, ControlFailure> {
        let command = match reserve_mib {
            Some(reserve) => format!("VRAM {reserve}"),
            None => "VRAM".to_string(),
        };
        let reply =
            self.control_command(&command, "VRAM", VRAM_REPLY_PREFIX, VRAM_TIMEOUT_S, true)?;
        Ok(reply_figures(&reply))
    }

    /// Python's `engine.restart(tries=...)` (`process.py:660`): start the engine again after it
    /// died — a start that exits before READY is retried, `RESTART_RETRY_S` apart, for the GPU/RAM
    /// the dead engine holds to be released. `None` tries is the engine's own default (3). The
    /// `Err` is Python's `EngineStartError` — and the `EngineStuck` the close and the exit waits
    /// raise — which read as the `ServerFailure` family here.
    fn restart(&self, tries: Option<i64>) -> Result<(), ServerFailure> {
        // Python: `with self.sleep_lock: self._restart(tries)`.
        let _sleep_guard = self.sleep_guard();
        let tries = tries.unwrap_or(RESTART_TRIES);
        self.block_on_server(|runtime| {
            runtime.block_on(async { self.restart_body(tries).await })
        })
    }

    /// Python's `engine.vram(reserve_mib)` re-applied after a restart (the service's
    /// `_ensure_loaded` re-applies the last reserve): resize the expert cache to leave
    /// `reserve_mib` free. Python's caller catches `(ValueError, EngineDied)`; both read as the
    /// `ServerFailure` family's `Err` here, the engine's refusal and the death family's message
    /// riding in `EngineDied`.
    fn apply_vram_reserve(&self, reserve_mib: i64) -> Result<(), ServerFailure> {
        self.vram(Some(reserve_mib))
            .map(|_| ())
            .map_err(|failure| match failure {
                ControlFailure::Engine(failure) => failure,
                // Python's `ValueError` (an ERR reply) and the VRAM family's timeout death.
                ControlFailure::Refused(message) | ControlFailure::Timeout(message) => {
                    ServerFailure::EngineDied(message)
                }
                // Python catches `ValueError` here too: a RamShort's message is its `str()`.
                ControlFailure::Ram(ram) => ServerFailure::EngineDied(ram.to_string()),
            })
    }

    /// Python's `engine.log_path` (`process.py:296`): the engine's log file path, `None` when the
    /// engine runs without one — its stderr then rides the log ring. The log file itself — the
    /// rotation, the stamped writer and the narrator that fills `load_status` — lands with that
    /// port; this engine keeps the path the way Python's constructor does.
    fn log_path(&self) -> Option<String> {
        self.spawn.log.as_ref().map(|path| path.display().to_string())
    }

    /// Python's `engine.exit_code` (`process.py:619`): the exit code of an engine that ended —
    /// `proc.wait(timeout=5)`, negative for a signal death as Python's `returncode` is — and
    /// `None` while it runs or the wait gives up. Python's cleared `proc` (a closed engine) reads
    /// `None` there; this engine keeps its child for the post-mortem reads (`death_note`, the
    /// service's death line), so a closed engine reads its reaped child's status — and the service
    /// reads `exit_code` only for an engine that ended mid-request (its `unloaded` branch precedes
    /// it), the path where the two agree.
    fn exit_code(&self) -> Option<i64> {
        self.block_on_server(|runtime| {
            runtime.block_on(async {
                let initial = {
                    let mut guard = self.child.lock().await;
                    let child = guard.as_mut()?;
                    match child.try_wait() {
                        Ok(Some(status)) => Some(Some(py_exit_status(&status))),
                        Ok(None) => Some(None),
                        Err(_) => return None,
                    }
                }?;
                match initial {
                    Some(code) => Some(code),
                    None => wait_child_exit(&self.child, EXIT_CODE_TIMEOUT)
                        .await
                        .map(|status| py_exit_status(&status)),
                }
            })
        })
    }

    /// Python's `engine.load_status` (`process_run.py:29`, reached through the engine's `_run_field`
    /// delegation, `process.py:177`): the running load's progress from the engine's log — the
    /// narrator fills it through `note_load` (`process_run.py:42`) while the weights load, and
    /// `_restart` resets it (`process.py:670`). This engine runs without a log file (its stderr
    /// rides the log ring), so the narrator never fills it and it reads the empty dict Python's
    /// `log=None` engine carries — the service's `or {}` reads it as no figures.
    fn load_status(&self) -> Option<Map<String, Value>> {
        Some(self.load_status.lock().unwrap_or_else(|e| e.into_inner()).clone())
    }
}
