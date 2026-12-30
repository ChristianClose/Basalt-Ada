#[allow(unused_imports)]
use super::*;

impl Router {
    /// `start_telemetry` in `serve/router.py`: one hardware sampler over the cards of every model;
    /// the speeds are the shown model's. Python stores the sampler on `shared` and mirrors it onto
    /// every engine; the Rust slice keeps it on the router itself — the engines' status body reads
    /// it through this seam once the Service port lands. The sampler's `extra` and `tick` closures
    /// hold a weak router handle, so dropping the router ends them without a cycle.
    pub fn start_telemetry(self: &Arc<Self>) {
        let needs_one = match self.telemetry.lock().unwrap().as_ref() {
            None => true,
            Some(sampler) => sampler.stopped(),
        };
        if !needs_one {
            return;
        }
        let services: Vec<Arc<dyn RouterUnit>> = self.state.lock().unwrap().services.clone();
        // list(dict.fromkeys(i for svc in self.engines for i in (getattr(svc, "gpu_indices", None) or [0])))
        let mut cards: Vec<u32> = Vec::new();
        for svc in &services {
            for index in svc.gpu_indices().unwrap_or_else(|| vec![0]) {
                let index = index as u32;
                if !cards.contains(&index) {
                    cards.push(index);
                }
            }
        }
        let weak = Arc::downgrade(self);
        let tick_ref = Arc::downgrade(self);
        let extra: Arc<dyn Fn() -> Map<String, Value> + Send + Sync> = Arc::new(move || {
            weak
                .upgrade()
                .map(|router| router.telemetry_extra().as_object().cloned().unwrap_or_default())
                .unwrap_or_default()
        });
        let tick: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
            if let Some(router) = tick_ref.upgrade() {
                router.note_peaks();
            }
        });
        *self.telemetry.lock().unwrap() =
            Some(Arc::new(Telemetry::start(Some(cards), Some(extra), Some(tick))));
        // Python's `for svc in [*self.engines, self.shared]: svc.telemetry = sampler`
        // (`serve/router.py:688`): the sampler rides on every unit so their `metrics` and
        // `v1_status` reports read the machine block off it. Stopping does not un-mirror it —
        // Python leaves the sampler on the service, and a stopped sampler still states its last
        // reading.
        let sampler = self.telemetry.lock().unwrap().clone();
        if let Some(sampler) = sampler {
            let units: Vec<Arc<dyn RouterUnit>> = {
                let state = self.state.lock().unwrap();
                state.engines.iter().chain(state.services.iter()).cloned().collect()
            };
            for unit in &units {
                unit.set_telemetry(Some(sampler.clone()));
            }
        }
    }

    /// `stop_telemetry` in `serve/router.py`: stop the hardware sampler when one is running.
    pub fn stop_telemetry(&self) {
        let sampler = self.telemetry.lock().unwrap().clone();
        if let Some(sampler) = sampler {
            sampler.stop();
        }
    }

    /// A test seam: whether `join`/`preload` actually start the swap worker. The tests drive
    /// `next_swap`/`grant_batch` by hand (the `complete_load` helper) and switch it off; the
    /// worker's own tests switch it back on. Production leaves it on.
    pub fn set_worker_enabled(&self, enabled: bool) {
        self.worker_enabled
            .store(enabled, std::sync::atomic::Ordering::Relaxed);
    }

    /// A test seam: the machine's available RAM reader (Python's tests mock
    /// `serve.router.available_ram_mib`). `Arc::get_mut` will not serve: the router carries the
    /// worker's weak self-reference, and this toolchain's `get_mut` wants no outstanding weak.
    pub fn set_ram_reader(&self, reader: Arc<dyn Fn() -> Option<i64> + Send + Sync>) {
        self.seams.lock().unwrap().ram_reader = reader;
    }

    /// A test seam: how long a request waits for its model's registration (Python's
    /// `REGISTER_WAIT_S`, which the start-up tests patch).
    pub fn set_register_wait_s(&self, seconds: f64) {
        self.seams.lock().unwrap().register_wait_s = seconds;
    }

    /// Python's `_start_worker`: the router thread that runs the swap driver. It starts once,
    /// holds an owned `Arc` of the router (Python's daemon thread holds the router itself), and
    /// ends with `stopping`.
    pub(super) fn start_worker(&self) {
        if !self.worker_enabled.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        let Some(this) = self.self_ref.upgrade() else {
            return;
        };
        let mut worker = self.worker.lock().unwrap();
        if worker.is_some() {
            return;
        }
        *worker = Some(thread::spawn(move || run_worker(&this)));
    }

    // ---- the swap worker (Python's `_swap`, `_park`) ----

    /// Whether the RAM budget admits loading every replica of `new` at once (Python's
    /// `parallel_loads_admitted`). The replicas are read through a [`PoolUnitView`]; the decision
    /// is the pool-load machinery's, while the load itself stays the router's so a failure keeps
    /// its [`ServerFailure`] kind for the API's status mapping.
    pub(super) fn parallel_admitted(&self, new: &Arc<dyn RouterUnit>, replicas: &[Arc<dyn RouterUnit>]) -> bool {
        let new_view = view_of(new);
        let views: Vec<PoolUnitView> = replicas.iter().map(view_of).collect();
        let refs: Vec<&(dyn PoolReplica + Send + Sync)> =
            views.iter().map(|view| view as &(dyn PoolReplica + Send + Sync)).collect();
        parallel_loads_admitted(&new_view as &(dyn PoolReplica + Send + Sync), &refs)
    }

    /// End `victims` and `more` (park them, with a cache), start `new` (wake it, when parked); the
    /// failure, or None. (Python's `_swap`.) Runs with no lock held.
    pub(super) fn swap(
        &self,
        victims: &[Arc<dyn RouterUnit>],
        new: &Arc<dyn RouterUnit>,
        waiting: usize,
    ) -> Option<ServerFailure> {
        let started = wall_clock();
        let replicas = self.state.lock().unwrap().replicas_for(new);
        // Take the new model's parked replicas from the cache (Python's `parked`). The cache is
        // keyed by model name, so a pool's replicas share one entry and take it once.
        let mut parked: Vec<(Arc<dyn RouterUnit>, i64)> = Vec::new();
        {
            let mut park = self.park.lock().unwrap();
            self.prune_park(&mut park);
            if let Some(cache) = park.cache.as_mut() {
                let mut taken: BTreeSet<String> = BTreeSet::new();
                for replica in &replicas {
                    let name = replica.model();
                    if cache.contains(&name) && !taken.contains(&name) {
                        taken.insert(name.clone());
                        if let Some(mib) = cache.take(&name) {
                            parked.push((replica.clone(), mib));
                        }
                    }
                }
            }
        }
        for replica in &replicas {
            let kind = if parked.iter().any(|(r, _)| unit_eq(r, replica)) {
                "wake"
            } else {
                "weights"
            };
            replica.set_load_kind(kind);
            replica.set_loading(true);
            replica.clear_load_status();
        }
        let (loaded, failure) = self.swap_body(victims, new, waiting, &replicas, &parked);
        // Python's `except` half: fail the waiting batch and leave the other models servable.
        if let Some(error) = &failure {
            if !error.shown() {
                println!("[server] error: {} did not load: {}", new.model(), error.message());
            }
            if !parked.is_empty() {
                let mut park = self.park.lock().unwrap();
                if let Some(cache) = park.cache.as_mut() {
                    for (replica, mib) in &parked {
                        if replica.asleep() {
                            // Python's `replica.held_mib() or mib`: a zero or unreadable figure
                            // falls back to the estimate taken from the cache.
                            let held = match replica.held_mib() {
                                Some(held) if held != 0 => held,
                                _ => *mib,
                            };
                            cache.add(&replica.model(), held);
                        }
                    }
                }
            }
            for replica in &loaded {
                if let Err(cleanup) = replica.swap_out() {
                    println!(
                        "[server] warning: ending {} replica failed ({})",
                        new.model(),
                        cleanup.message()
                    );
                    // A replica that will not end stays loaded: its model serves again.
                    let mut state = self.state.lock().unwrap();
                    if !state.active.iter().any(|s| unit_eq(s, new)) {
                        state.active.push(new.clone());
                    }
                }
            }
        }
        // Python's `finally` half.
        for replica in &replicas {
            replica.set_loading(false);
        }
        if let Some(error) = failure {
            return Some(error);
        }
        let woke = parked.len() == replicas.len();
        println!(
            "[server] swap: {} {} in {:.1} s",
            new.model(),
            if woke { "woke" } else { "ready" },
            wall_clock() - started
        );
        None
    }

    /// The `try` half of [`Router::swap`]: end the victims, then start `new`. Returns the replicas
    /// that entered (for the rollback) and the failure, if any.
    pub(super) fn swap_body(
        &self,
        victims: &[Arc<dyn RouterUnit>],
        new: &Arc<dyn RouterUnit>,
        waiting: usize,
        replicas: &[Arc<dyn RouterUnit>],
        parked: &[(Arc<dyn RouterUnit>, i64)],
    ) -> (Vec<Arc<dyn RouterUnit>>, Option<ServerFailure>) {
        let mut loaded: Vec<Arc<dyn RouterUnit>> = Vec::new();
        let old = victims
            .iter()
            .map(|v| v.model())
            .collect::<Vec<String>>()
            .join(", ");
        if victims.is_empty() {
            println!("[server] loading {} ({waiting} waiting)", new.model());
        } else {
            println!("[server] swap {old} -> {} ({waiting} waiting)", new.model());
        }
        if !victims.is_empty() {
            for victim in victims {
                let victim_replicas = self.state.lock().unwrap().replicas_for(victim);
                for replica in victim_replicas {
                    let has_cache = self.park.lock().unwrap().cache.is_some();
                    if has_cache {
                        // With a cache a loaded victim is parked, not ended; an unloaded one is
                        // already ended and left alone.
                        if replica.loaded() {
                            if let Err(cause) = self.park_replica(&replica) {
                                return (loaded, Some(cause));
                            }
                        }
                    } else if let Err(cause) = replica.swap_out() {
                        // At QUIT the engine spills its conversations to disk.
                        return (loaded, Some(cause));
                    }
                }
            }
            {
                let mut state = self.state.lock().unwrap();
                for victim in victims {
                    if let Some(index) = state.active.iter().position(|s| unit_eq(s, victim)) {
                        state.active.remove(index);
                    }
                }
                if let Some(swap) = state.swap.as_mut() {
                    swap.phase = "loading".to_string();
                }
            }
        }
        if parked.is_empty() && self.parallel_admitted(new, replicas) {
            let (parallel_loaded, err) = load_units_parallel(replicas);
            loaded.extend(parallel_loaded);
            if let Some(err) = err {
                return (loaded, Some(err));
            }
        } else {
            for replica in replicas {
                if let Err(cause) = replica.load() {
                    return (loaded, Some(cause));
                }
                loaded.push(replica.clone());
                replica.set_loading(false);
            }
        }
        (loaded, None)
    }

    /// Leave `replica` asleep in RAM if its state fits the cache and the RAM; else end it, saying
    /// why (Python's `_park`). Takes the park guard for the books.
    pub(super) fn park_replica(&self, replica: &Arc<dyn RouterUnit>) -> Result<(), ServerFailure> {
        let floor = self.state.lock().unwrap().ram_floor_mib;
        let budget_mib = self
            .park
            .lock()
            .unwrap()
            .cache
            .as_ref()
            .map(|cache| cache.budget_mib)
            .unwrap_or(0);
        let mut why: Vec<String> = Vec::new();
        let out = {
            let mut fits = || -> Option<String> {
                let mut reason = replica.park_refusal(floor);
                if reason.is_none() {
                    match replica.park_need_mib() {
                        None => reason = Some("its RAM use cannot be read".to_string()),
                        Some(need) if need > budget_mib => {
                            reason = Some(format!(
                                "it holds {}, over the {} budget",
                                gib(need),
                                gib(budget_mib)
                            ));
                        }
                        _ => {}
                    }
                }
                if let Some(reason) = &reason {
                    why.push(reason.clone());
                }
                reason
            };
            let deadline = wall_clock() + PARK_BUSY_WAIT_S;
            loop {
                let answer = match replica.park(&mut fits) {
                    Ok(answer) => answer,
                    Err(cause) => return Err(cause),
                };
                if answer != "busy" || wall_clock() >= deadline {
                    break answer;
                }
                thread::sleep(Duration::from_millis(100));
            }
        };
        // Python's `park_lock` section: the books, then the eviction, then the cache.
        let mut park = self.park.lock().unwrap();
        let mut held = if out == "asleep" { replica.held_mib() } else { None };
        if let Some(held_mib) = held {
            let over = park
                .cache
                .as_ref()
                .expect("a model cache")
                .eviction_for(held_mib);
            match over {
                None => {
                    why.push(format!(
                        "it holds {}, over the {} budget",
                        gib(held_mib),
                        gib(budget_mib)
                    ));
                    held = None;
                }
                Some(over) => {
                    for other in &over {
                        self.evict_parked(
                            &mut park,
                            other,
                            &format!(
                                "the budget needs {} for {}",
                                gib(held_mib),
                                replica.model()
                            ),
                        );
                    }
                }
            }
        }
        if held.is_none() {
            let reason = why.first().cloned().unwrap_or_else(|| out.clone());
            println!("[server] not parked: {}: {}, ended", replica.model(), reason);
            return replica.swap_out();
        }
        let held = held.unwrap();
        {
            let cache = park.cache.as_mut().expect("a model cache");
            cache.add(&replica.model(), held);
        }
        let total = park.cache.as_ref().expect("a model cache").total_mib();
        println!(
            "[server] parked {}: {} in RAM, {} of {} parked",
            replica.model(),
            gib(held),
            gib(total),
            gib(budget_mib)
        );
        let over = park.cache.as_ref().expect("a model cache").over_budget();
        for other in &over {
            self.evict_parked(&mut park, other, "over the budget");
        }
        Ok(())
    }

    // ---- the operational lifecycle (Python's `vram`, `_vram_of`, `trim`, `trace`, `clear_cache`) ----

    /// The reserve is the machine's, so every engine outside the swap's set carries it for its
    /// next load; the answer is the shown model's, and with several loaded `models` has each
    /// one's (Python's `vram`).
    pub fn vram(&self, reserve_mib: Option<i64>) -> Result<Value, ControlFailure> {
        let Some(active) = self.shown() else {
            // Python reads `.vram` off `None` (an AttributeError, a 500); a router with no model
            // has nothing to resize.
            return Err(ControlFailure::Refused("no model is shown".to_string()));
        };
        // The shown model's and the other loaded models' replicas; every engine outside that set
        // carries the reserve. Python's `svc not in replicas` compares Services by identity.
        let (others, replicas, engines) = {
            let state = self.state.lock().unwrap();
            let others: Vec<Arc<dyn RouterUnit>> = if state.active.len() > 1 {
                state.active.iter().filter(|s| !unit_eq(s, &active)).cloned().collect()
            } else {
                Vec::new()
            };
            let mut replicas = state.replicas_for(&active);
            for svc in &others {
                replicas.extend(state.replicas_for(svc));
            }
            (others, replicas, state.engines.clone())
        };
        for engine in &engines {
            if !replicas.iter().any(|replica| unit_eq(replica, engine)) {
                engine.set_vram_reserve(reserve_mib);
            }
        }
        let result = self.vram_of(&active, reserve_mib)?;
        if others.is_empty() {
            return Ok(result);
        }
        let mut rows = vec![with_model(&active.model(), &result)];
        for svc in &others {
            match self.vram_of(svc, reserve_mib) {
                Ok(figures) => rows.push(with_model(&svc.model(), &figures)),
                // The shown model's answer stands; this one says why it did not apply. Python
                // catches `(ValueError, EngineDied)`; a timeout is not caught here and rides out.
                Err(error) if error.is_refused_or_death() => rows.push(json!({
                    "model": svc.model(),
                    "status": "error",
                    "error": error.message(),
                })),
                Err(error) => return Err(error),
            }
        }
        let mut out = Map::new();
        insert_figures(&mut out, &result);
        out.insert("models".to_string(), Value::Array(rows));
        Ok(Value::Object(out))
    }

    /// The shown model's VRAM figures, with its pool's replicas' when it is one: each replica's
    /// row carries its card, the primary's own row reusing the primary's answer (Python's
    /// `_vram_of`).
    pub(super) fn vram_of(&self, svc: &Arc<dyn RouterUnit>, reserve_mib: Option<i64>) -> Result<Value, ControlFailure> {
        let result = svc.vram(reserve_mib)?;
        let pool = {
            let state = self.state.lock().unwrap();
            state.pools.get(&unit_key(svc)).cloned()
        };
        let Some(pool) = pool else {
            return Ok(result);
        };
        let mut rows = Vec::new();
        for replica in &pool {
            // The primary's own row reuses its answer; the siblings each answer for themselves,
            // and one that refuses ends the call as Python's uncaught `r.vram(...)` does.
            let figures = if unit_eq(replica, svc) {
                result.clone()
            } else {
                replica.vram(reserve_mib)?
            };
            let mut row = Map::new();
            row.insert("gpu".to_string(), json!(replica.gpu_index()));
            insert_figures(&mut row, &figures);
            rows.push(Value::Object(row));
        }
        let mut out = Map::new();
        insert_figures(&mut out, &result);
        out.insert("replicas".to_string(), Value::Array(rows));
        Ok(Value::Object(out))
    }
}
