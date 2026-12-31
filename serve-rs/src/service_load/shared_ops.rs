#[allow(unused_imports)]
use super::*;

struct FifoGuard(Arc<crate::service_turn::Fifo>);

impl Drop for FifoGuard {
    fn drop(&mut self) {
        self.0.release();
    }
}

pub(crate) fn trim_shared<T: CoreTokenizer + ControlSource + DetokSource>(
    core_arc: &Arc<Mutex<ServiceCore<T>>>,
    wait: Duration,
) -> Result<Value, ControlFailure> {
    let (engine, fifo) = {
        let core = core_arc.lock().unwrap();
        (Arc::clone(&core.engine), Arc::clone(&core.fifo))
    };
    if !engine.supports_trim() {
        return Err(ControlFailure::Refused(
            "this engine cannot trim its memory".to_string(),
        ));
    }
    if !engine.alive().unwrap_or(true) {
        return Ok(json!({ "status": "not loaded" }));
    }
    if engine.asleep() {
        return Ok(json!({ "status": "asleep" }));
    }
    let busy = || {
        json!({
            "status": "busy",
            "note": "a request is running; the engine trims itself if RAM runs low"
        })
    };
    if !fifo.acquire_timeout(wait) {
        return Ok(busy());
    }
    let _fifo_guard = FifoGuard(fifo);
    {
        let core = core_arc.lock().unwrap();
        let status = core.status.lock().unwrap();
        if !core.live_reqs.is_empty() || status.busy {
            return Ok(busy());
        }
    }
    let got = engine.trim()?;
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
}

pub(crate) fn wake_shared<T: CoreTokenizer + ControlSource + DetokSource>(
    core_arc: &Arc<Mutex<ServiceCore<T>>>,
) -> Result<Outcome, ControlFailure> {
    let (fifo, stopping) = {
        let core = core_arc.lock().unwrap();
        (Arc::clone(&core.fifo), Arc::clone(&core.stopping))
    };
    if stopping.load(Ordering::SeqCst) || !fifo.try_acquire() {
        return Ok(Outcome::new("busy", None, Map::new()));
    }
    let _fifo_guard = FifoGuard(fifo);
    let held = {
        let mut core = core_arc.lock().unwrap();
        let held = core.external_sleep;
        core.external_sleep = false;
        held
    };
    match ensure_loaded_shared(core_arc).map_err(ControlFailure::Engine) {
        Ok(()) => {
            core_arc.lock().unwrap().last_request_at = Some(now());
            Ok(Outcome::new("awake", None, Map::new()))
        }
        Err(err) => {
            core_arc.lock().unwrap().external_sleep = held;
            Err(err)
        }
    }
}

pub(crate) fn sleep_shared<T: CoreTokenizer + ControlSource + DetokSource>(
    core_arc: &Arc<Mutex<ServiceCore<T>>>,
    idle_for: Option<f64>,
    fits: Option<&dyn Fn() -> Result<(), ControlFailure>>,
    external: bool,
) -> Result<Outcome, ControlFailure> {
    let (engine, fifo, stopping, gpu_index, idle_unload_s) = {
        let core = core_arc.lock().unwrap();
        (
            Arc::clone(&core.engine),
            Arc::clone(&core.fifo),
            Arc::clone(&core.stopping),
            core.gpu_index,
            core.idle_unload_s,
        )
    };
    if !engine.can_sleep() {
        return Ok(Outcome::new(
            "unsupported",
            Some("this engine cannot sleep"),
            Map::new(),
        ));
    }
    if stopping.load(Ordering::SeqCst) {
        return Ok(Outcome::new(
            "busy",
            Some("the server is shutting down"),
            Map::new(),
        ));
    }
    if !fifo.try_acquire() {
        return Ok(Outcome::new("busy", Some("the engine is in use"), Map::new()));
    }
    let _fifo_guard = FifoGuard(fifo);
    let idle_clock = {
        let mut core = core_arc.lock().unwrap();
        if engine.alive() != Some(true) {
            return Ok(Outcome::new("not loaded", None, Map::new()));
        }
        if engine.asleep() {
            if external {
                core.external_sleep = true;
            }
            return Ok(Outcome::new("asleep", None, Map::new()));
        }
        {
            let status = core.status.lock().unwrap();
            if !core.live_reqs.is_empty() || status.busy || status.queued > 0 {
                return Ok(Outcome::new(
                    "busy",
                    Some("a request is running or queued"),
                    Map::new(),
                ));
            }
        }
        let idle_clock = core.last_request_at.unwrap_or(core.totals_since);
        if let Some(idle_for) = idle_for {
            if now() - idle_clock < idle_for {
                return Ok(Outcome::new(
                    "busy",
                    Some(&format!("not idle for {idle_for} s yet")),
                    Map::new(),
                ));
            }
            if core.sleep_refused_at == Some(idle_clock) {
                return Ok(Outcome::new(
                    "unsupported",
                    Some("the engine refused an idle sleep after the last request"),
                    Map::new(),
                ));
            }
        }
        idle_clock
    };
    let t = now();
    let check: &dyn Fn() -> Result<(), ControlFailure> = match fits {
        Some(fits) => fits,
        None => &|| default_sleep_fits(&engine, gpu_index),
    };
    match engine.sleep(check) {
        Ok(()) => {
            if external {
                core_arc.lock().unwrap().external_sleep = true;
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
        Err(error) => {
            let (no_ram, reason, fields) = match &error {
                ControlFailure::Ram(ram) => (
                    true,
                    "the GPU state would not fit in RAM".to_string(),
                    ram.fields(),
                ),
                ControlFailure::Refused(message) if message.contains("RAM") => {
                    (true, message.clone(), Map::new())
                }
                ControlFailure::Refused(message) => (false, message.clone(), Map::new()),
                other => return Err(other.clone()),
            };
            if idle_for.is_some() {
                core_arc.lock().unwrap().sleep_refused_at = Some(idle_clock);
            }
            let mut hint = String::new();
            if idle_for.is_some() && no_ram {
                hint = if idle_unload_s > 0.0 {
                    format!(
                        ". Idle unload is configured for {} s of inactivity",
                        idle_unload_s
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
}

pub(crate) fn unload_shared<T: CoreTokenizer + ControlSource + DetokSource>(
    core_arc: &Arc<Mutex<ServiceCore<T>>>,
    idle_for: Option<f64>,
) -> Result<Outcome, ControlFailure> {
    let (engine, fifo) = {
        let core = core_arc.lock().unwrap();
        (Arc::clone(&core.engine), Arc::clone(&core.fifo))
    };
    if !engine.supports_unload() {
        return Ok(Outcome::new("unsupported", None, Map::new()));
    }
    if !fifo.try_acquire() {
        return Ok(Outcome::new("busy", None, Map::new()));
    }
    let _fifo_guard = FifoGuard(fifo);
    let ext_asleep = {
        let core = core_arc.lock().unwrap();
        if engine.alive() != Some(true) {
            return Ok(Outcome::new("not loaded", None, Map::new()));
        }
        {
            let status = core.status.lock().unwrap();
            if !core.live_reqs.is_empty() || status.busy || status.queued > 0 {
                return Ok(Outcome::new("busy", None, Map::new()));
            }
        }
        if let Some(idle_for) = idle_for {
            if now() - core.last_request_at.unwrap_or(core.totals_since) < idle_for {
                return Ok(Outcome::new("busy", None, Map::new()));
            }
        }
        core.external_sleep && engine.asleep()
    };
    if ext_asleep {
        engine
            .discard()
            .map_err(|message| ControlFailure::Engine(ServerFailure::EngineStuck(message)))?;
    } else {
        engine.unload().map_err(ControlFailure::Engine)?;
    }
    let idle_note = match idle_for {
        Some(idle_for) => format!(" after {idle_for:.0} s idle"),
        None => String::new(),
    };
    println!("[server] model unloaded{idle_note}, the next request loads it");
    Ok(Outcome::new("unloaded", None, Map::new()))
}

pub(crate) fn evict_shared<T: CoreTokenizer + ControlSource + DetokSource>(
    core_arc: &Arc<Mutex<ServiceCore<T>>>,
) -> Result<(), String> {
    let (engine, fifo) = {
        let core = core_arc.lock().unwrap();
        (Arc::clone(&core.engine), Arc::clone(&core.fifo))
    };
    if !fifo.acquire_timeout(LOAD_FIFO_TIMEOUT) {
        return Err("waiting for the model's turn".to_string());
    }
    let _fifo_guard = FifoGuard(fifo);
    engine.discard()
}

pub(crate) fn swap_out_shared<T: CoreTokenizer + ControlSource + DetokSource>(
    core_arc: &Arc<Mutex<ServiceCore<T>>>,
) -> Result<(), ServerFailure> {
    let (engine, fifo) = {
        let core = core_arc.lock().unwrap();
        (Arc::clone(&core.engine), Arc::clone(&core.fifo))
    };
    if !fifo.acquire_timeout(LOAD_FIFO_TIMEOUT) {
        return Err(ServerFailure::QueueTimeout(
            "waiting for the model's turn".to_string(),
        ));
    }
    let _fifo_guard = FifoGuard(fifo);
    if engine.supports_unload() {
        engine.unload()
    } else {
        Ok(())
    }
}

pub(crate) fn park_refusal_of(
    engine: &Arc<dyn crate::service_core::EngineFacts>,
    gpu_index: i64,
    floor_mib: i64,
) -> Option<String> {
    if let Err(why) = default_sleep_fits(engine, gpu_index) {
        return Some(why.message());
    }
    let (Some(avail), Some(state)) = (
        crate::service_sleep::available_ram_mib(),
        engine.pid().and_then(|pid| vram::process_mib(pid, None)),
    ) else {
        return None;
    };
    if (avail as i64) - (state as i64) < floor_mib {
        Some(ControlFailure::Ram(RamShort::new(avail as i64, state as i64, floor_mib, true)).message())
    } else {
        None
    }
}

pub(crate) fn close_shared<T: CoreTokenizer + ControlSource + DetokSource>(
    core_arc: &Arc<Mutex<ServiceCore<T>>>,
) -> Result<(), String> {
    let (engine, vision) = {
        let core = core_arc.lock().unwrap();
        (Arc::clone(&core.engine), core.vision.clone())
    };
    let res = engine.close();
    if let Some(vision) = vision {
        if let Ok(mut v) = vision.lock() {
            v.close();
        }
    }
    res
}

pub(crate) fn vram_shared<T: CoreTokenizer + ControlSource + DetokSource>(
    core_arc: &Arc<Mutex<ServiceCore<T>>>,
    reserve_mib: Option<i64>,
) -> Result<(Value, bool), ControlFailure> {
    let (engine, vram_cv, stopping) = {
        let core = core_arc.lock().unwrap();
        (
            Arc::clone(&core.engine),
            Arc::clone(&core.vram_cv),
            Arc::clone(&core.stopping),
        )
    };
    if !engine.supports_vram() {
        return Err(ControlFailure::Refused(
            "this engine cannot resize its VRAM use".to_string(),
        ));
    }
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
    let replaced = vram_cv.set_job(Arc::clone(&mine));
    if let Some(out) = apply_vram_shared(core_arc, Duration::ZERO)? {
        return Ok((out, false));
    }
    if vram_cv.peek_job().is_none() {
        let job = mine.lock().unwrap().clone();
        if let Some(error) = job.get("error") {
            return Err(control_failure_of_figure(error));
        }
        if let Some(result) = job.get("result") {
            return Ok((result.clone(), false));
        }
        if stopping.load(Ordering::SeqCst) {
            return Err(ControlFailure::Engine(ServerFailure::EngineDied(
                "the server is stopping".to_string(),
            )));
        }
        let mut out = Map::new();
        out.insert("status".to_string(), Value::String("ok".to_string()));
        if let Some(applied) = vram_cv.applied() {
            for (key, value) in applied {
                out.insert(key, value);
            }
        }
        return Ok((Value::Object(out), false));
    }
    let start_worker = vram_cv.take_worker();
    let queued = vram_cv.queued().unwrap_or_default();
    let mut out = Map::new();
    out.insert("status".to_string(), Value::String("pending".to_string()));
    out.insert(
        "reserve_mib".to_string(),
        queued.get("reserve_mib").cloned().unwrap_or(Value::Null),
    );
    out.insert("replaced".to_string(), Value::Bool(replaced));
    Ok((Value::Object(out), start_worker))
}

pub(crate) fn apply_vram_shared<T: CoreTokenizer + ControlSource + DetokSource>(
    core_arc: &Arc<Mutex<ServiceCore<T>>>,
    wait: Duration,
) -> Result<Option<Value>, ControlFailure> {
    let (engine, fifo, vram_cv) = {
        let core = core_arc.lock().unwrap();
        (
            Arc::clone(&core.engine),
            Arc::clone(&core.fifo),
            Arc::clone(&core.vram_cv),
        )
    };
    let held = if wait.is_zero() {
        fifo.try_acquire()
    } else {
        fifo.acquire_timeout(wait)
    };
    if !held {
        return Ok(None);
    }
    let _fifo_guard = FifoGuard(fifo);
    let job = {
        let core = core_arc.lock().unwrap();
        let status = core.status.lock().unwrap();
        if !core.live_reqs.is_empty() || status.busy {
            return Ok(None);
        }
        match vram_cv.peek_job() {
            Some(job) => job,
            None => return Ok(None),
        }
    };
    let result = (|| -> Result<Option<Value>, ControlFailure> {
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
        let out = if !engine.alive().unwrap_or(true) {
            core_arc.lock().unwrap().vram_reserve = reserve_mib;
            json!({
                "status": "not loaded",
                "reserve_mib": reserve_figure,
                "note": "applied when the model loads"
            })
        } else if engine.asleep() {
            core_arc.lock().unwrap().vram_reserve = reserve_mib;
            json!({
                "status": "asleep",
                "reserve_mib": reserve_figure,
                "note": "applied when the model wakes"
            })
        } else {
            let got = engine.vram(reserve_mib)?;
            core_arc.lock().unwrap().vram_reserve = reserve_mib;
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
        let mut applied = Map::new();
        applied.insert("reserve_mib".to_string(), reserve_figure);
        applied.insert("at".to_string(), Value::from(now() as i64));
        vram_cv.set_applied(Some(applied));
        vram_cv.set_error(None);
        Ok(Some(out))
    })();
    {
        let mut cell = job.lock().unwrap();
        match &result {
            Err(error) => {
                cell.insert("error".to_string(), error_figure(error));
                let message = error.message();
                drop(cell);
                vram_cv.set_error(Some(message));
            }
            Ok(Some(out)) => {
                cell.insert("result".to_string(), out.clone());
            }
            Ok(None) => {}
        }
        vram_cv.clear_job(&job);
    }
    result
}
