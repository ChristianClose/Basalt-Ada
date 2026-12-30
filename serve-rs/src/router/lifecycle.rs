#[allow(unused_imports)]
use super::*;

impl Router {
    /// Shutdown: the waiting requests get an error and no swap starts (Python's `stop`).
    pub fn stop(&self) {
        let (engines, loaded) = {
            let mut state = self.state.lock().unwrap();
            state.stopping = true;
            // Python keeps the loaded models for the close half below.
            let loaded = state.active.clone();
            for turn in &state.queue {
                fail_turn(turn, ServerFailure::EngineDied("the server is stopping".into()));
            }
            state.queue.clear();
            let engines = state.engines.clone();
            self.notify();
            (engines, loaded)
        };
        for engine in &engines {
            engine.stop();
        }
        // Python waits for an ownership transition in flight to end before the teardown.
        {
            let mut state = self.state.lock().unwrap();
            while state.sleep_control {
                state = self.cv.wait(state).unwrap();
            }
        }
        // A sleeping engine is discarded: its VRAM is freed for the exit. Python holds the
        // service's FIFO across the check and the discard; the seam covers that itself.
        for engine in &engines {
            if engine.external_sleep() && engine.asleep() {
                if let Err(cause) = engine.discard() {
                    println!("[server] warning: discarding the sleeping engine failed ({cause})");
                }
            }
        }
        // The loaded models end first; a parked one gets its VRAM back to exit. Python runs this
        // half only with a cache. The cache is keyed by model name (parking.rs), so a parked
        // name resolves to every engine of that name — a pool over-closes its replicas, and
        // `close` is idempotent.
        let has_cache = self.park.lock().unwrap().cache.is_some();
        if has_cache {
            let parked: Vec<String> = self
                .park
                .lock()
                .unwrap()
                .cache
                .as_ref()
                .map(|cache| cache.keys())
                .unwrap_or_default();
            let mut to_close: Vec<Arc<dyn RouterUnit>> = Vec::new();
            {
                let state = self.state.lock().unwrap();
                for svc in &loaded {
                    to_close.extend(state.replicas_for(svc));
                }
                for name in &parked {
                    for engine in state.engines.iter().filter(|unit| unit.model() == *name) {
                        to_close.push(engine.clone());
                    }
                }
            }
            for unit in &to_close {
                if let Err(cause) = unit.close() {
                    println!("[server] warning: ending the model failed ({cause})");
                }
            }
        }
        // Python's `stop_telemetry` lands with the shared settings (p4-handler).
    }

    /// Whether the router is stopping (Python's `stopping`).
    pub fn is_stopping(&self) -> bool {
        self.state.lock().unwrap().stopping
    }

    /// Forget parked models whose engine ended by itself (Python's `prune`). The cache is keyed
    /// by model name (parking.rs), so the engine is asked through the unit of that name among
    /// the router's engines; a name with no unit reads as alive and keeps its books.
    pub fn prune(&self) {
        let mut park = self.park.lock().unwrap();
        self.prune_park(&mut park);
    }

    /// `prune` with the park guard already held (Python's `guard_once` holds its lock across
    /// both).
    pub(super) fn prune_park(&self, park: &mut Park) {
        let names: Vec<String> = match &park.cache {
            Some(cache) => cache.keys(),
            None => return,
        };
        let Some(cache) = park.cache.as_mut() else {
            return;
        };
        for name in names {
            let alive = {
                let state = self.state.lock().unwrap();
                state
                    .engines
                    .iter()
                    .find(|unit| unit.model() == name)
                    .map(|unit| unit.alive())
                    .unwrap_or(true)
            };
            if !alive {
                if let Some(held) = cache.take(&name) {
                    println!("[server] unparked {name}: its engine ended, {} freed", gib(held));
                }
            }
        }
    }

    /// One look at the RAM: the least recently used parked model is ended when what is available
    /// is under the floor (Python's `guard_once`). Python holds its reentrant lock across the
    /// prune and the eviction; so does this, through one guard.
    pub fn guard_once(&self) {
        let mut park = self.park.lock().unwrap();
        self.prune_park(&mut park);
        let Some(cache) = park.cache.as_mut() else {
            return;
        };
        let available = (self.seams.lock().unwrap().ram_reader)();
        let floor = self.state.lock().unwrap().ram_floor_mib;
        if let Some(key) = cache.short_of_ram(available, floor) {
            let why = format!(
                "RAM: {} MiB available, under the {floor} MiB floor",
                available.unwrap_or(0)
            );
            self.evict_parked(&mut park, &key, &why);
        }
    }

    /// End a parked model: the books first, then its engine (Python's `_evict`). Caller holds the
    /// park guard. Every engine of that name is ended; one that will not end is warned about and
    /// the others still end.
    pub(super) fn evict_parked(&self, park: &mut Park, key: &str, why: &str) {
        let Some(cache) = park.cache.as_mut() else {
            return;
        };
        let held = cache.take(key).unwrap_or(0);
        let units: Vec<Arc<dyn RouterUnit>> = self.state.lock().unwrap().engines.clone();
        for unit in units.iter().filter(|unit| unit.model() == key) {
            if let Err(cause) = unit.evict() {
                println!("[server] warning: ending parked {key} failed ({cause})");
            }
        }
        let total = cache.total_mib();
        let budget = cache.budget_mib;
        println!(
            "[server] unparked {key}: {why}, {} freed, {} of {} parked",
            gib(held),
            gib(total),
            gib(budget)
        );
    }

    /// Keep the machine's RAM above the floor while models are parked (Python's
    /// `start_guard`): a detached thread sleeps `GUARD_BEAT_S` between looks and stops with the
    /// router.
    pub fn start_guard(self: &Arc<Self>) {
        let this = Arc::clone(self);
        thread::spawn(move || {
            while !this.is_stopping() {
                thread::sleep(Duration::from_secs_f64(GUARD_BEAT_S));
                this.guard_once();
            }
        });
    }

    /// Start every replica of `svc` (Python's `load`). The first replica's failure propagates,
    /// as Python's uncaught engine error does.
    pub fn load(&self, svc: &Arc<dyn RouterUnit>) -> Result<(), ServerFailure> {
        let replicas = self.state.lock().unwrap().replicas_for(svc);
        for replica in replicas {
            replica.load()?;
        }
        Ok(())
    }

    /// The loaded models, least recently used first (Python's `loaded_models`).
    pub fn loaded_models(&self) -> Vec<Arc<dyn RouterUnit>> {
        self.state.lock().unwrap().active.clone()
    }

    /// The most recently used loaded model, or None (Python's `current`).
    pub fn current(&self) -> Option<Arc<dyn RouterUnit>> {
        self.state.lock().unwrap().active.last().cloned()
    }

    /// Set the most recently used loaded model (Python's `current` setter).
    pub fn set_current(&self, svc: Option<Arc<dyn RouterUnit>>) {
        let mut state = self.state.lock().unwrap();
        state.active.clear();
        if let Some(svc) = svc {
            state.active.push(svc);
        }
    }

    /// The model an external owner parked last (the one the status routes show), or None
    /// (Python's `external_sleep`).
    pub fn external_sleep(&self) -> Option<Arc<dyn RouterUnit>> {
        self.state.lock().unwrap().slept.last().cloned()
    }

    /// The cards a model uses (Python's `cards`).
    pub fn cards(&self, svc: &Arc<dyn RouterUnit>) -> BTreeSet<i64> {
        self.state.lock().unwrap().cards_of(svc)
    }

    // ---- the reporting half (Python's `router_status.py` and router.py's report methods) ----

    /// The status routes show a swap target, an externally held model, the current model, or the
    /// first (Python's `shown`).
    pub fn shown(&self) -> Option<Arc<dyn RouterUnit>> {
        let state = self.state.lock().unwrap();
        let target = match &state.swap {
            Some(swap) => Some(swap.svc.clone()),
            None => state.slept.last().cloned().or_else(|| state.active.last().cloned()),
        };
        target.or_else(|| state.front.clone())
    }

    /// Every configured model's service, in registration order — Python's `router.services`, which
    /// handler.py's `/metrics` scrape iterates when no `?model=` names one.
    pub fn services(&self) -> Vec<Arc<dyn RouterUnit>> {
        self.state.lock().unwrap().services.clone()
    }

    /// The start-up registry's status (`{"state", "total", "checked", "failed"}`), None while no
    /// registry is attached. Python's `router.registry.status()`; handler.py's `/v1/status` fold
    /// carries it under "startup".
    pub fn registry_status(&self) -> Option<Value> {
        self.registry
            .lock()
            .unwrap()
            .as_ref()
            .map(|registry| registry.status())
    }

    /// Every configured model, loaded or not (Python's `models`). With a registry the slots that
    /// have not registered yet come from the config alone; a registered slot's row is the
    /// service's own, found among the router's services by its name (the registry keeps the
    /// service behind its narrow `Served` seam; the reporting seam reads the router's own
    /// services, which are the same objects).
    pub fn models(&self) -> Vec<Value> {
        if let Some(registry) = self.registry.lock().unwrap().clone() {
            let slots = registry.slots();
            let (created, services): (i64, Vec<Arc<dyn RouterUnit>>) = {
                let state = self.state.lock().unwrap();
                (state.created as i64, state.services.clone())
            };
            return slots
                .iter()
                .enumerate()
                .map(|(index, slot)| {
                    if slot.state == READY {
                        if let Some(svc) = services.iter().find(|svc| svc.model() == slot.name) {
                            return self.row(svc);
                        }
                    }
                    registry.placeholder(index, created)
                })
                .collect();
        }
        let services = self.state.lock().unwrap().services.clone();
        services.iter().map(|svc| self.row(svc)).collect()
    }

    /// One `/v1/models` row: the model's own entry with its load status, its parked MiB and,
    /// with several models allowed at once, its own run (Python's `_row`).
    pub(super) fn row(&self, svc: &Arc<dyn RouterUnit>) -> Value {
        let mut model = svc.model_entry();
        let several = {
            let state = self.state.lock().unwrap();
            let svc_key = unit_key(svc);
            if let Some(pool) = state.pools.get(&svc_key) {
                if pool.iter().any(|replica| replica.loading()) {
                    model["status"] = json!({ "value": "loading" });
                } else if pool.iter().any(|replica| replica.loaded()) {
                    model["status"] = json!({ "value": "loaded" });
                }
            }
            state.max_loaded > 1
        };
        // A model whose last load failed reads as failed while it stays unloaded. Python's
        // `if why` is falsy for an empty message, so an empty error leaves the row alone.
        let why = self.state.lock().unwrap().errors.get(&unit_key(svc)).cloned();
        if let Some(why) = why {
            let is_unloaded = model.pointer("/status/value").and_then(Value::as_str) == Some("unloaded");
            if !why.is_empty() && is_unloaded {
                model["status"] = json!({ "value": "failed", "error": why });
            }
        }
        // The parked models' held MiB (Python's `sum(held)` over the replicas the cache holds).
        // The cache is keyed by model name (parking.rs), so a pool's replicas share one entry:
        // the model's parked MiB counts once. Per-replica keying lands with the park flow.
        let replicas = self.state.lock().unwrap().replicas_for(svc);
        let park = self.park.lock().unwrap();
        if let Some(cache) = &park.cache {
            let mut held: i64 = 0;
            let mut any = false;
            let mut counted: BTreeSet<String> = BTreeSet::new();
            for replica in &replicas {
                let key = replica.model();
                if cache.contains(&key) && !counted.contains(&key) {
                    counted.insert(key.clone());
                    held += cache.held_mib(&key).unwrap_or(0);
                    any = true;
                }
            }
            model["parked_mib"] = if any { json!(held) } else { Value::Null };
        }
        if several {
            // Each loaded model's own load: its requests granted and waiting.
            let state = self.state.lock().unwrap();
            model["running"] = json!(state.busy.get(&unit_key(svc)).copied().unwrap_or(0));
            model["queued"] = json!(state.queue.iter().filter(|turn| turn.holds && unit_eq(&turn.svc, svc)).count());
        }
        model
    }

    /// What the page shows before any model is registered (Python's `starting_frame`). Python
    /// requires the registry here; without one there is no start-up report.
    pub fn starting_frame(&self) -> Value {
        let startup = match self.registry.lock().unwrap().clone() {
            Some(registry) => registry.status(),
            None => Value::Null,
        };
        json!({
            "live": { "state": "starting" },
            "engine": {},
            "history": {},
            "requests": [],
            "slots": [],
            "models": self.models(),
            "swap": Value::Null,
            "startup": startup,
            "build": self.build(),
        })
    }

    /// The engine binary's `{"version", "commit"}`, known before any model loads; None when it
    /// could not be read (Python's `build`, reading the shared settings' `build`). The shared
    /// settings default to the first model's; an explicit shared object lands with the handler.
    pub fn build(&self) -> Option<Value> {
        let front = self.state.lock().unwrap().front.clone();
        front.and_then(|svc| svc.build_info())
    }

    /// The model's pool replicas, or the model itself (Python's `replicas_for`, router.py): the
    /// console's `/props` sums their slot totals.
    pub fn replicas_for(&self, svc: &Arc<dyn RouterUnit>) -> Vec<Arc<dyn RouterUnit>> {
        self.state.lock().unwrap().replicas_for(svc)
    }

    /// The swap under way, for `/metrics` and `/health` (Python's `swap_status`). The elapsed
    /// figure reads the wall clock, as Python's does, not the router's injected clock.
    pub fn swap_status(&self) -> Value {
        let state = self.state.lock().unwrap();
        match &state.swap {
            None => Value::Null,
            Some(swap) => json!({
                "from": swap.from,
                "to": swap.svc.model(),
                "phase": swap.phase,
                "elapsed_s": py_round(wall_clock() - swap.since, 1),
                "waiting": state.queue.len(),
            }),
        }
    }

    /// What the status routes add for the settings that change the router (Python's
    /// `extra_fields`).
    pub fn extra_fields(&self) -> Value {
        let mut out = Map::new();
        let state = self.state.lock().unwrap();
        if state.max_loaded > 1 {
            out.insert(
                "loaded_models".to_string(),
                json!(state.active.iter().map(|svc| svc.model()).collect::<Vec<String>>()),
            );
        }
        if state.max_queue != 0 || state.queue_timeout != 0.0 {
            out.insert(
                "queue_limits".to_string(),
                json!({
                    "max": if state.max_queue == 0 { Value::Null } else { json!(state.max_queue) },
                    "timeout_s": if state.queue_timeout == 0.0 { Value::Null } else { json!(state.queue_timeout) },
                    "waiting": state.queue.iter().filter(|turn| turn.holds).count(),
                    "refused": { "full": state.refused.full, "timeout": state.refused.timeout },
                }),
            );
        }
        if state.paused {
            out.insert("paused".to_string(), json!(true));
        }
        Value::Object(out)
    }

    /// The speeds the hardware history records: the shown model's, summed with every other loaded
    /// model's (Python's `telemetry_extra`).
    pub fn telemetry_extra(&self) -> Value {
        let Some(shown) = self.shown() else {
            // Python reads the attribute off `None`; a router with no model has nothing to say.
            return Value::Object(Map::new());
        };
        let mut sample = shown.telemetry_extra();
        let (pool, others) = {
            let state = self.state.lock().unwrap();
            let pool = state.pools.get(&unit_key(&shown)).cloned();
            let others: Vec<Vec<Arc<dyn RouterUnit>>> = if state.active.len() > 1 {
                state
                    .active
                    .iter()
                    .filter(|svc| !unit_eq(svc, &shown))
                    .map(|svc| state.replicas_for(svc))
                    .collect()
            } else {
                Vec::new()
            };
            (pool, others)
        };
        // A pool's own slot rows ride its shown model's figures; the other replicas' join them.
        if let Some(pool) = &pool {
            let slot_list = slot_list_of(&mut sample);
            for replica in pool.iter().skip(1) {
                for row in replica.slot_table_rows() {
                    slot_list.push(row.get("tok_s").cloned().unwrap_or(Value::Null));
                }
            }
        }
        for replicas in others {
            for replica in &replicas {
                let extra = replica.telemetry_extra();
                let current = sample.get("tok_s").and_then(Value::as_f64).unwrap_or(0.0);
                let added = extra.get("tok_s").and_then(Value::as_f64).unwrap_or(0.0);
                sample["tok_s"] = json!(current + added);
                let slot_list = slot_list_of(&mut sample);
                if let Some(extra_slots) = extra.get("slot_tok_s").and_then(Value::as_array) {
                    slot_list.extend(extra_slots.iter().cloned());
                }
            }
        }
        sample
    }

    /// Each replica's first slot number across the pool (Python's `_slot_offsets`).
    pub(super) fn slot_offsets(&self, svc: &Arc<dyn RouterUnit>) -> Vec<(Arc<dyn RouterUnit>, usize)> {
        let state = self.state.lock().unwrap();
        let mut offsets = Vec::new();
        let mut start = 0usize;
        for replica in state.replicas_for(svc) {
            offsets.push((replica.clone(), start));
            start += state.replica_slots(&replica) as usize;
        }
        offsets
    }

    /// Slot rows numbered across the pool (Python's `_rows_at`).
    pub(super) fn rows_at(rows: &[Value], offset: usize) -> Vec<Value> {
        rows.iter()
            .map(|row| {
                let mut row = row.clone();
                if let Some(object) = row.as_object_mut() {
                    let id = object.get("id").and_then(Value::as_i64).unwrap_or(0);
                    object.insert("id".to_string(), json!(offset as i64 + id));
                }
                row
            })
            .collect()
    }
}
