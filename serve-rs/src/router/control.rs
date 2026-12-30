#[allow(unused_imports)]
use super::*;

impl Router {
    /// Every loaded model's engine trims; the reply is the shown model's (Python's `trim`).
    pub fn trim(&self) -> Result<Value, ControlFailure> {
        let Some(active) = self.shown() else {
            // Python reads `.trim` off `None`; a router with no model has nothing to trim.
            return Err(ControlFailure::Refused("no model is shown".to_string()));
        };
        let engines = { self.state.lock().unwrap().engines.clone() };
        for engine in &engines {
            if !unit_eq(engine, &active) && engine.loaded() {
                // A model that will not trim must not stop the shown model's answer; Python
                // catches `(ValueError, EngineDied)`. A timeout is not caught and rides out.
                if let Err(error) = engine.trim() {
                    if !error.is_refused_or_death() {
                        return Err(error);
                    }
                }
            }
        }
        active.trim()
    }

    /// The shown model's flight recorder dump (Python's `trace`).
    pub fn trace(&self) -> Result<Value, ControlFailure> {
        let Some(shown) = self.shown() else {
            // Python reads `.trace` off `None`; a router with no model has nothing to dump.
            return Err(ControlFailure::Refused("no model is shown".to_string()));
        };
        shown.trace()
    }

    /// Every loaded model's engine empties its conversation cache. The totals are over the
    /// models that answered; `models` has each one's figures, or the reason it did not answer
    /// (Python's `clear_cache`).
    pub fn clear_cache(&self) -> Result<Value, ControlFailure> {
        let Some(active) = self.shown() else {
            // Python iterates `(None,)` and reads `.clear_cache` off it; a router with no model
            // has nothing to empty.
            return Err(ControlFailure::Refused("no model is shown".to_string()));
        };
        // The replicas to empty, the shown model's first, then the other loaded models'.
        let (others, plan) = {
            let state = self.state.lock().unwrap();
            let others: Vec<Arc<dyn RouterUnit>> = if state.active.len() > 1 {
                state.active.iter().filter(|s| !unit_eq(s, &active)).cloned().collect()
            } else {
                Vec::new()
            };
            let mut plan = state.replicas_for(&active);
            for svc in &others {
                plan.extend(state.replicas_for(svc));
            }
            (others, plan)
        };
        // The totals' keys, in the order Python's dict states them.
        let mut totals: [(&str, i64); 4] =
            [("conversations", 0), ("ram_mib", 0), ("disk_conversations", 0), ("disk_mib", 0)];
        let mut rows = Vec::new();
        for replica in &plan {
            match replica.clear_cache() {
                Ok(got) => {
                    let mut row = Map::new();
                    row.insert("model".to_string(), json!(replica.model()));
                    row.insert("status".to_string(), json!("ok"));
                    insert_figures(&mut row, &got);
                    for slot in &mut totals {
                        slot.1 += figure_or_zero(&got, slot.0);
                    }
                    rows.push(Value::Object(row));
                }
                // Python catches all three families here. The shown model alone: its refusal is
                // the answer (Python's `if r is active and not others: raise`).
                Err(error) => {
                    if unit_eq(replica, &active) && others.is_empty() {
                        return Err(error);
                    }
                    rows.push(json!({
                        "model": replica.model(),
                        "status": "error",
                        "error": error.message(),
                    }));
                }
            }
        }
        let mut out = Map::new();
        out.insert("status".to_string(), json!("ok"));
        for (key, value) in &totals {
            out.insert((*key).to_string(), json!(value));
        }
        out.insert("models".to_string(), Value::Array(rows));
        Ok(Value::Object(out))
    }

    // ---- the ownership controls (Python's `sleep_control`, `pause`, `sleep_model`, `unload`,
    // `_unload_pool`) ----

    /// An external owner takes or returns the GPU between turns, for every loaded model at once;
    /// no swap or request may overlap (Python's `sleep_control`).
    pub fn sleep_control(&self, wake: bool) -> Result<Outcome, ControlFailure> {
        // The registry's slot count is read before the claim: Python reads it lock-free inside
        // the condition variable, and it only changes while models register, never mid-transition.
        let slots = self
            .registry
            .lock()
            .unwrap()
            .as_ref()
            .map(|registry| registry.slots().len())
            .unwrap_or(0);
        // The claim: no swap, unload or request under way, and the models to hand over.
        let (svcs, generation) = {
            let mut state = self.state.lock().unwrap();
            if state.stopping
                || state.swap.is_some()
                || state.unloading.is_some()
                || state.running > 0
                || !state.queue.is_empty()
            {
                return Ok(Outcome::new(
                    "busy",
                    Some("another model is swapping, unloading or serving a request"),
                    Map::new(),
                ));
            }
            let generation = state.pause_generation;
            let multi = state.services.len().max(slots) > 1;
            if (multi || !state.pools.is_empty()) && state.slept.is_empty() && state.active.is_empty() {
                // Nothing is loaded to hand over.
                if wake && state.paused {
                    // A pause unloaded everything; the next request can load its model.
                    state.paused = false;
                    self.notify();
                    return Ok(plain("awake"));
                }
                return Ok(plain("not loaded"));
            }
            let svcs: Vec<Arc<dyn RouterUnit>> = if !state.slept.is_empty() {
                state.slept.clone()
            } else if !state.active.is_empty() {
                state.active.clone()
            } else {
                // Python's `[self.front]`; a router with no model at all has none (see below).
                state.front.iter().cloned().collect()
            };
            state.sleep_control = true;
            state.unloading = svcs.last().cloned();
            (svcs, generation)
        };
        let replicas: Vec<Arc<dyn RouterUnit>> = {
            let state = self.state.lock().unwrap();
            svcs.iter().flat_map(|svc| state.replicas_for(svc)).collect()
        };
        // The device calls, with Python's two finallys: a part held is no hold (the inner one),
        // and the hold book ends either way (the outer one).
        let outcome = if wake {
            let mut result = plain("not loaded");
            let mut raised: Option<ControlFailure> = None;
            for replica in &replicas {
                match replica.wake() {
                    Ok(answer) => {
                        let done = answer.status == "awake";
                        result = answer;
                        if !done {
                            break;
                        }
                    }
                    Err(failure) => {
                        raised = Some(failure);
                        break;
                    }
                }
            }
            match raised {
                Some(failure) => Err(failure),
                None => {
                    let mut state = self.state.lock().unwrap();
                    if result.status == "awake" {
                        for svc in &svcs {
                            // Python's `self.active[svc] = None`: a model that left the loaded
                            // set joins it again, as the most recent one; one still in it keeps
                            // its place.
                            if !state.active.iter().any(|s| unit_eq(s, svc)) {
                                state.active.push(svc.clone());
                            }
                        }
                    }
                    // A failed wake leaves admission paused. A newer pause during the device
                    // call also wins.
                    if state.paused
                        && generation == state.pause_generation
                        && (result.status == "awake" || result.status == "not loaded")
                    {
                        state.paused = false;
                        self.notify();
                        Ok(plain("awake"))
                    } else {
                        Ok(result)
                    }
                }
            }
        } else {
            let mut results: Vec<Outcome> = Vec::new();
            let mut raised: Option<ControlFailure> = None;
            // Python's `result` while the sleep calls run: the initial "not loaded" until the
            // aggregation assigns it. A sleep call that raises leaves that initial value for the
            // part-held check below.
            for replica in &replicas {
                match replica.sleep(true) {
                    Ok(answer) => {
                        let terminal = answer.status == "asleep" || answer.status == "not loaded";
                        results.push(answer);
                        if !terminal {
                            break;
                        }
                    }
                    Err(failure) => {
                        raised = Some(failure);
                        break;
                    }
                }
            }
            // The aggregation (Python's `result = results[-1] if ... else (...)`).
            let aggregated = match results.last() {
                Some(last) if last.status != "asleep" && last.status != "not loaded" => last.clone(),
                Some(_) => {
                    if results.iter().any(|row| row.status == "asleep") {
                        plain("asleep")
                    } else {
                        plain("not loaded")
                    }
                }
                // Python's `results[-1]` on an empty list is an IndexError (a 500); a router
                // with no model has nothing to hold.
                None => plain("not loaded"),
            };
            // The inner finally: a part held is no hold — the others wake on their next request.
            // When a sleep call raised, Python's `result` is still the initial "not loaded".
            let held = if raised.is_some() {
                plain("not loaded")
            } else {
                aggregated.clone()
            };
            if replicas.len() > 1 && held.status != "asleep" {
                for replica in &replicas {
                    replica.set_external_sleep(false);
                }
            }
            match raised {
                // The with-cv block does nothing on this path: sleep never answers "awake", and
                // the paused check needs `wake`.
                Some(failure) => Err(failure),
                None => Ok(aggregated),
            }
        };
        // The outer finally: the hold book ends either way.
        {
            let mut state = self.state.lock().unwrap();
            state.slept = svcs
                .iter()
                .filter(|svc| state.replicas_for(svc).iter().any(|replica| replica.external_sleep()))
                .cloned()
                .collect();
            state.sleep_control = false;
            state.unloading = None;
            self.notify();
        }
        outcome
    }

    /// POST /pause: new requests are refused from now on until POST /wake; `unload` also unloads
    /// every loaded model through the regular unload path, which defers ("busy") while a request
    /// runs or waits (Python's `pause`).
    pub fn pause(&self, unload: bool) -> Result<Outcome, ControlFailure> {
        {
            let mut state = self.state.lock().unwrap();
            state.paused = true;
            state.pause_generation += 1;
            self.notify();
            // Already admitted turns can load a model after the active set is sampled, even when
            // it is empty.
            let defers = !state.queue.is_empty()
                || state.swap.is_some()
                || state.unloading.is_some()
                || state.sleep_control
                || state.busy.values().any(|&count| count > 0);
            if unload && defers {
                return Ok(plain("busy"));
            }
        }
        if !unload {
            return Ok(plain("paused"));
        }
        let mut results: Vec<Outcome> = Vec::new();
        for svc in self.loaded_models() {
            match self.unload(&svc, None) {
                Ok(answer) => results.push(answer),
                // The unload failed: the pause stands, a later one retries it. Python catches
                // `(EngineDied, EngineStuck)`; the EngineDied family rides with them.
                Err(ControlFailure::Engine(failure))
                    if failure.is_engine_death() || matches!(failure, ServerFailure::EngineStuck(_)) =>
                {
                    results.push(plain("busy"));
                }
                // A refusal or a timeout is not caught: it rides out.
                Err(other) => return Err(other),
            }
        }
        if results.iter().any(|row| row.status == "busy") {
            return Ok(plain("busy"));
        }
        if results.iter().any(|row| row.status == "unloaded") {
            return Ok(plain("unloaded"));
        }
        Ok(plain("not loaded"))
    }

    /// One model sleeps as idle-sleep does (its VRAM freed, its next request wakes it) or wakes,
    /// every loaded replica of a pool, while the others serve. It holds the model like an unload:
    /// no swap, unload, load or hold overlaps it (Python's `sleep_model`).
    pub fn sleep_model(&self, svc: &Arc<dyn RouterUnit>, wake: bool) -> Result<Outcome, ControlFailure> {
        let replicas: Vec<Arc<dyn RouterUnit>> = {
            let mut state = self.state.lock().unwrap();
            if state.stopping || !state.slept.is_empty() || state.sleep_control {
                return Ok(Outcome::new(
                    "busy",
                    Some("GPU control is held; POST /wake before using the models"),
                    Map::new(),
                ));
            }
            if state.swap.is_some() || state.unloading.is_some() {
                return Ok(Outcome::new("busy", Some("another model is swapping or unloading"), Map::new()));
            }
            let queued = state.queue.iter().any(|turn| unit_eq(&turn.svc, svc));
            if state.busy.get(&unit_key(svc)).copied().unwrap_or(0) > 0 || queued {
                return Ok(Outcome::new("busy", Some("a request is running or queued"), Map::new()));
            }
            // A parked model wakes through a load, which swaps it in.
            if !state.active.iter().any(|s| unit_eq(s, svc)) {
                return Ok(plain("not loaded"));
            }
            let replicas: Vec<Arc<dyn RouterUnit>> = state
                .replicas_for(svc)
                .into_iter()
                .filter(|replica| replica.loaded())
                .collect();
            if replicas.is_empty() {
                return Ok(plain("not loaded"));
            }
            // Its new requests wait, and no swap starts.
            state.unloading = Some(svc.clone());
            replicas
        };
        let want = if wake { "awake" } else { "asleep" };
        // Python builds the whole list first, then answers the first result that differs from
        // what it wanted; a call that raises ends the list and rides out after the finally.
        let outcome = (|| {
            let mut odd: Option<Outcome> = None;
            for replica in &replicas {
                let answer = if wake { replica.wake()? } else { replica.sleep(false)? };
                if odd.is_none() && answer.status != want {
                    odd = Some(answer);
                }
            }
            Ok(odd.unwrap_or_else(|| plain(want)))
        })();
        {
            let mut state = self.state.lock().unwrap();
            state.unloading = None;
            self.notify();
        }
        outcome
    }

    /// Unload `svc`: evict a parked model without waking it; else stop its engine and drop it
    /// from the loaded (Python's `unload`). `idle_for` is the idle time an unload waits for.
    pub fn unload(&self, svc: &Arc<dyn RouterUnit>, idle_for: Option<f64>) -> Result<Outcome, ControlFailure> {
        let primary = {
            let state = self.state.lock().unwrap();
            state.primary.get(&unit_key(svc)).cloned().unwrap_or_else(|| svc.clone())
        };
        let pooled = {
            let state = self.state.lock().unwrap();
            state.pools.contains_key(&unit_key(&primary))
        };
        if pooled {
            return self.unload_pool(&primary, svc, idle_for);
        }
        if !self.multi() {
            return svc.unload(idle_for);
        }
        if !svc.supports_unload() {
            return Ok(plain("unsupported"));
        }
        let claimed = {
            let mut state = self.state.lock().unwrap();
            if let Some(swap) = &state.swap {
                // Python's precedence: the swap's own model, or a victim that is still loaded.
                let victim = swap.victims.iter().any(|v| unit_eq(v, svc))
                    && state.active.iter().any(|s| unit_eq(s, svc));
                if unit_eq(&swap.svc, svc) || victim {
                    return Ok(plain("busy"));
                }
            }
            let queued = state.queue.iter().any(|turn| unit_eq(&turn.svc, svc));
            if state.unloading.is_some() || queued {
                return Ok(plain("busy"));
            }
            if state.active.iter().any(|s| unit_eq(s, svc)) {
                if state.busy.get(&unit_key(svc)).copied().unwrap_or(0) > 0 {
                    return Ok(plain("busy"));
                }
                state.unloading = Some(svc.clone());
                true
            } else {
                false
            }
        };
        if claimed {
            let outcome = svc.unload(idle_for);
            // The finally: the model leaves the loaded set when the engine did, and the hold ends.
            {
                let mut state = self.state.lock().unwrap();
                if let Ok(answer) = &outcome {
                    if answer.status == "unloaded" || answer.status == "not loaded" {
                        state.active.retain(|s| !unit_eq(s, svc));
                    }
                }
                state.unloading = None;
                self.notify();
            }
            return outcome;
        }
        if self.park.lock().unwrap().cache.is_some() {
            let mut park = self.park.lock().unwrap();
            self.prune_park(&mut park);
            // The cache is keyed by model name (parking.rs), where Python's is keyed by the
            // Service object; a replica of a pooled model shares its model's entry.
            let cached = park
                .cache
                .as_ref()
                .is_some_and(|cache| cache.contains(&svc.model()));
            if cached {
                {
                    let state = self.state.lock().unwrap();
                    let swap_busy =
                        state.swap.as_ref().is_some_and(|swap| unit_eq(&swap.svc, svc));
                    let queued = state.queue.iter().any(|turn| unit_eq(&turn.svc, svc));
                    if swap_busy || queued {
                        return Ok(plain("busy"));
                    }
                }
                if let Some(idle_for) = idle_for {
                    // Python's `svc.last_request_at or svc.started_at`; the clock is the router's
                    // (Python reads `time.time()` here).
                    let last = svc.last_request_at().unwrap_or_else(|| svc.started_at());
                    if (self.clock)() - last < idle_for {
                        return Ok(plain("busy"));
                    }
                }
                let why = match idle_for {
                    None => "unloaded".to_string(),
                    Some(idle_for) => format!("idle {idle_for:.0} s"),
                };
                self.evict_parked(&mut park, &svc.model(), &why);
                return Ok(plain("unloaded"));
            }
        }
        {
            let state = self.state.lock().unwrap();
            let swap_busy = state.swap.as_ref().is_some_and(|swap| unit_eq(&swap.svc, svc));
            let queued = state.queue.iter().any(|turn| unit_eq(&turn.svc, svc));
            if swap_busy || queued {
                return Ok(plain("busy"));
            }
        }
        Ok(plain("not loaded"))
    }

    /// A pool's replicas unload together (or the one named, for an idle unload); parked replicas
    /// are evicted without waking (Python's `_unload_pool`).
    pub(super) fn unload_pool(
        &self,
        primary: &Arc<dyn RouterUnit>,
        svc: &Arc<dyn RouterUnit>,
        idle_for: Option<f64>,
    ) -> Result<Outcome, ControlFailure> {
        let replicas: Vec<Arc<dyn RouterUnit>> = match idle_for {
            // An idle unload touches the one model, never the others.
            Some(_) => vec![svc.clone()],
            None => {
                let state = self.state.lock().unwrap();
                state.pools.get(&unit_key(primary)).cloned().unwrap_or_default()
            }
        };
        {
            let mut state = self.state.lock().unwrap();
            let primary_active = state.active.iter().any(|s| unit_eq(s, primary));
            let queued = state.queue.iter().any(|turn| unit_eq(&turn.svc, primary));
            if state.swap.is_some()
                || state.unloading.is_some()
                || (primary_active && state.busy.get(&unit_key(primary)).copied().unwrap_or(0) > 0)
                || queued
            {
                return Ok(plain("busy"));
            }
            if idle_for.is_some() && !primary_active {
                return Ok(plain("not loaded"));
            }
            state.unloading = Some(primary.clone());
        }
        let outcome = (|| {
            let mut results: Vec<Outcome> = Vec::new();
            if idle_for.is_none() && self.park.lock().unwrap().cache.is_some() {
                let mut park = self.park.lock().unwrap();
                self.prune_park(&mut park);
                for replica in &replicas {
                    let cached = park
                        .cache
                        .as_ref()
                        .is_some_and(|cache| cache.contains(&replica.model()));
                    if cached {
                        self.evict_parked(&mut park, &replica.model(), "unloaded");
                        results.push(plain("unloaded"));
                    }
                }
            }
            for replica in &replicas {
                results.push(replica.unload(idle_for)?);
            }
            if results.iter().any(|row| row.status == "busy") {
                return Ok(plain("busy"));
            }
            if results.iter().any(|row| row.status == "unloaded") {
                return Ok(plain("unloaded"));
            }
            Ok(plain("not loaded"))
        })();
        {
            let mut state = self.state.lock().unwrap();
            if idle_for.is_none() && replicas.iter().all(|replica| !replica.loaded()) {
                state.active.retain(|s| !unit_eq(s, primary));
            }
            state.unloading = None;
            self.notify();
        }
        outcome
    }
}
