#[allow(unused_imports)]
use super::*;

impl Router {
    /// The model's slot rows, numbered across its pool (Python's `slot_rows`).
    pub fn slot_rows(&self, svc: &Arc<dyn RouterUnit>) -> Vec<Value> {
        let pooled = {
            let state = self.state.lock().unwrap();
            state.pools.contains_key(&unit_key(svc))
        };
        if !pooled {
            return if svc.loaded() { svc.slot_table_rows() } else { Vec::new() };
        }
        let mut rows = Vec::new();
        for (replica, offset) in self.slot_offsets(svc) {
            if replica.loaded() {
                rows.extend(Self::rows_at(&replica.slot_table_rows(), offset));
            }
        }
        rows
    }

    /// A pool's requests with their slots numbered across the pool, as its slot rows are
    /// (Python's `_pool_slots`).
    pub(super) fn pool_slots(&self, svc: &Arc<dyn RouterUnit>, reqs: &[Value]) -> Vec<Value> {
        let pooled = {
            let state = self.state.lock().unwrap();
            state.pools.contains_key(&unit_key(svc))
        };
        if !pooled {
            return reqs.to_vec();
        }
        // Each replica's card maps to its first slot number; a card two replicas share reads the
        // later one's, as Python's dict comprehension keeps the last. The key is the gpu index as
        // Python holds it — a replica without one reads as None, not as 0.
        let mut gpu_offset: HashMap<Option<i64>, usize> = HashMap::new();
        for (replica, offset) in self.slot_offsets(svc) {
            gpu_offset.insert(replica.gpu_index(), offset);
        }
        reqs.iter()
            .map(|req| {
                let mut req = req.clone();
                // Python's guard is `req.get("gpu") in gpu_offset and req.get("slot") is not
                // None`: an absent gpu reads as the None key, which is how a replica without a
                // card is mapped (Python's `gpu_offset[req["gpu"]]` would raise on that edge;
                // this remaps it instead).
                let gpu = req.get("gpu").and_then(Value::as_i64);
                let slot = req.get("slot").and_then(Value::as_i64);
                if let Some(offset) = gpu_offset.get(&gpu).copied() {
                    if let Some(slot) = slot {
                        if let Some(object) = req.as_object_mut() {
                            object.insert("slot".to_string(), json!(offset as i64 + slot));
                        }
                    }
                }
                req
            })
            .collect()
    }

    /// A model's recent finished requests, newest first (Python's `_requests_of`).
    pub(super) fn requests_of(&self, svc: &Arc<dyn RouterUnit>) -> Vec<Value> {
        let mut history = svc.history();
        history.reverse();
        history.truncate(REQUESTS_SHOWN);
        self.pool_slots(svc, &history)
    }

    /// What a model does now: its pool's busiest replica, with the rate of every replica
    /// (Python's `_run_state`).
    pub(super) fn run_state_of(&self, svc: &Arc<dyn RouterUnit>) -> Value {
        let replicas = {
            let state = self.state.lock().unwrap();
            state.replicas_for(svc)
        };
        let runs: Vec<Value> = replicas
            .iter()
            .map(|replica| replica.run_state_report())
            .collect();
        let mut lead = runs
            .iter()
            .min_by_key(|run| live_order_rank(run.get("state").and_then(Value::as_str).unwrap_or("")))
            .cloned()
            .unwrap_or_else(|| Value::Object(Map::new()));
        let rates: Vec<f64> = runs.iter().filter_map(|run| run.get("tok_s").and_then(Value::as_f64)).collect();
        if let Some(object) = lead.as_object_mut() {
            object.insert(
                "tok_s".to_string(),
                if rates.is_empty() { Value::Null } else { json!(py_round(rates.iter().sum::<f64>(), 1)) },
            );
        }
        lead
    }

    /// The `/metrics` report (Python's `metrics`).
    pub fn metrics(&self, svc: &Arc<dyn RouterUnit>, opts: &MetricsOpts) -> Value {
        let mut m = svc.metrics_report(opts.include_slots);
        let pool = {
            let state = self.state.lock().unwrap();
            state.pools.get(&unit_key(svc)).cloned()
        };
        if let Some(pool) = &pool {
            // The pool's replica reports; the first is the model's own, cloned so the fold below
            // reads the figures it was granted while `m` carries the pool's updates.
            let mut reports = vec![m.clone()];
            for replica in pool.iter().skip(1) {
                reports.push(replica.metrics_report(opts.include_slots));
            }
            let live: Vec<Value> = reports
                .iter()
                .map(|report| report.get("live").cloned().unwrap_or_else(|| Value::Object(Map::new())))
                .collect();
            // Each replica's own figures, for the console's per-replica table.
            let mut replica_rows = Vec::new();
            for (replica, state) in pool.iter().zip(live.iter()) {
                replica_rows.push(json!({
                    "gpu": replica.gpu_index(),
                    "state": state.get("state").cloned().unwrap_or(Value::Null),
                    "queued": state.get("queued").cloned().unwrap_or(Value::Null),
                    "tok_s": state.get("tok_s").cloned().unwrap_or(Value::Null),
                    "load": state.get("load").cloned().unwrap_or(Value::Null),
                    "slots": state.get("slots").cloned().unwrap_or(Value::Null),
                }));
            }
            // A pool shows its busiest replica; the tie goes to the first, as Python's `min` does.
            let lead = live
                .iter()
                .min_by_key(|state| live_order_rank(state.get("state").and_then(Value::as_str).unwrap_or("")))
                .cloned()
                .unwrap_or_else(|| Value::Object(Map::new()));
            let mut total = [0i64; 3]; // total, active, queue_depth
            let mut cells = Vec::new();
            let mut preempted: Vec<i64> = Vec::new();
            let mut queued = 0i64;
            let mut queue: Vec<Value> = Vec::new();
            let mut rates: Vec<f64> = Vec::new();
            for state in &live {
                if let Some(slots) = state.get("slots").and_then(Value::as_object) {
                    total[0] += slots.get("total").and_then(Value::as_i64).unwrap_or(0);
                    total[1] += slots.get("active").and_then(Value::as_i64).unwrap_or(0);
                    total[2] += slots.get("queue_depth").and_then(Value::as_i64).unwrap_or(0);
                }
                cells.push(kv_cell_of(state.get("kv")));
                if let Some(count) = state.get("preempted").and_then(Value::as_i64) {
                    preempted.push(count);
                }
                queued += state.get("queued").and_then(Value::as_i64).unwrap_or(0);
                if let Some(rows) = state.get("queue").and_then(Value::as_array) {
                    queue.extend(rows.iter().cloned());
                }
                if let Some(rate) = state.get("tok_s").and_then(Value::as_f64) {
                    rates.push(rate);
                }
            }
            if let Some(object) = m.as_object_mut() {
                object.insert("replicas".to_string(), Value::Array(replica_rows));
                // The lead's entries go over the model's own live figure.
                if let Some(live_object) = lead.as_object() {
                    if let Some(live) = object.get_mut("live").and_then(|live| live.as_object_mut()) {
                        for (key, value) in live_object {
                            live.insert(key.clone(), value.clone());
                        }
                    }
                }
                if let Some(live) = object.get_mut("live").and_then(|live| live.as_object_mut()) {
                    live.insert(
                        "slots".to_string(),
                        json!({ "total": total[0], "active": total[1], "queue_depth": total[2] }),
                    );
                    let summed = pool_kv(&cells);
                    live.insert(
                        "kv".to_string(),
                        json!({ "used_tokens": summed.used_tokens, "capacity_tokens": summed.capacity_tokens }),
                    );
                    live.insert(
                        "preempted".to_string(),
                        if preempted.is_empty() { Value::Null } else { json!(preempted.iter().sum::<i64>()) },
                    );
                    live.insert("queued".to_string(), json!(queued));
                    live.insert("queue".to_string(), Value::Array(queue));
                    live.insert(
                        "tok_s".to_string(),
                        if rates.is_empty() { Value::Null } else { json!(py_round(rates.iter().sum::<f64>(), 1)) },
                    );
                }
                // The slot rows keep each engine's identity and are numbered across the pool.
                if opts.include_slots {
                    let offsets = self.slot_offsets(svc);
                    let mut rows = Vec::new();
                    for (report, (_, offset)) in reports.iter().zip(offsets.iter()) {
                        let snapshot_rows =
                            report.get("slots").and_then(Value::as_array).cloned().unwrap_or_default();
                        rows.extend(Self::rows_at(&snapshot_rows, *offset));
                    }
                    object.insert("slots".to_string(), Value::Array(rows));
                }
                // The pool's requests number their slots across the pool.
                let requests = object.get("requests").and_then(Value::as_array).cloned().unwrap_or_default();
                object.insert("requests".to_string(), Value::Array(self.pool_slots(svc, &requests)));
                // The model's own engine figures for its Prometheus series.
                if opts.model_queue {
                    if let Some(engine) = object.get_mut("engine").and_then(|engine| engine.as_object_mut()) {
                        for key in ["ram_experts_mib", "resident_budget_requested_bytes"] {
                            let reported: Vec<i64> = reports
                                .iter()
                                .filter_map(|report| report.get("engine"))
                                .filter_map(|engine| engine.get(key))
                                .filter(|value| value.is_i64() && value.as_i64() >= Some(0))
                                .filter_map(Value::as_i64)
                                .collect();
                            if !reported.is_empty() {
                                engine.insert(key.to_string(), json!(reported.iter().sum::<i64>()));
                            }
                        }
                    }
                }
            }
        }
        // The console's combined figure: every loaded model's rate is one figure.
        let several = {
            let state = self.state.lock().unwrap();
            state.max_loaded > 1
        };
        if opts.combined && several {
            let target = svc;
            let (others, active) = {
                let state = self.state.lock().unwrap();
                let others: Vec<Arc<dyn RouterUnit>> = state
                    .active
                    .iter()
                    .filter(|other| !unit_eq(other, &target))
                    .map(|other| state.replicas_for(other))
                    .flatten()
                    .collect();
                (others, state.active.clone())
            };
            let rate: f64 = others
                .iter()
                .map(|replica| replica.telemetry_extra().get("tok_s").and_then(Value::as_f64).unwrap_or(0.0))
                .sum();
            if rate > 0.0 {
                // Another model generates: the figure is the sum, like a pool's.
                if let Some(live) = m.get_mut("live").and_then(|live| live.as_object_mut()) {
                    let current = live.get("tok_s").and_then(Value::as_f64).unwrap_or(0.0);
                    live.insert("tok_s".to_string(), json!(py_round(current + rate, 1)));
                    let state = live.get("state").and_then(Value::as_str).unwrap_or("");
                    if matches!(state, "idle" | "asleep" | "unloaded") {
                        live.insert("state".to_string(), json!("generating"));
                    }
                }
            }
            if active.len() > 1 {
                // The Requests table: each loaded model's own run and requests.
                let mut models = Vec::new();
                let mut loaded_requests: Vec<Value> = Vec::new();
                for loaded in &active {
                    let mut row = Map::new();
                    row.insert("model".to_string(), json!(loaded.model()));
                    if let Some(run) = self.run_state_of(loaded).as_object() {
                        for (key, value) in run {
                            row.insert(key.clone(), value.clone());
                        }
                    }
                    models.push(Value::Object(row));
                    for mut request in self.requests_of(loaded) {
                        if let Some(object) = request.as_object_mut() {
                            object.insert("model".to_string(), json!(loaded.model()));
                        }
                        loaded_requests.push(request);
                    }
                }
                // Newest first; a stable sort keeps equal times in arrival order, as Python's
                // `sorted(..., reverse=True)` does.
                loaded_requests.sort_by(|left, right| {
                    let left = left.get("time").and_then(Value::as_f64).unwrap_or(0.0);
                    let right = right.get("time").and_then(Value::as_f64).unwrap_or(0.0);
                    right.partial_cmp(&left).unwrap_or(Ordering::Equal)
                });
                loaded_requests.truncate(REQUESTS_SHOWN);
                if let Some(object) = m.as_object_mut() {
                    if let Some(live) = object.get_mut("live").and_then(|live| live.as_object_mut()) {
                        live.insert("models".to_string(), Value::Array(models));
                    }
                    object.insert("loaded_requests".to_string(), Value::Array(loaded_requests));
                }
            }
        }
        // The router's own queue: the waiting requests, this model's or all of them.
        let now = (self.clock)();
        let waiting: Vec<Value> = {
            let state = self.state.lock().unwrap();
            state
                .queue
                .iter()
                .filter(|turn| turn.holds && (!opts.model_queue || unit_eq(&turn.svc, svc)))
                .map(|turn| {
                    let mut row = json!({
                        "api": Value::Null,
                        "model": turn.svc.model(),
                        "prompt_tokens": Value::Null,
                        "waited_s": py_round(now - turn.at, 1),
                    });
                    // Python's `if t.request_id` is a truthiness check: an empty id is no id.
                    if let Some(request_id) = &turn.request_id {
                        if !request_id.is_empty() {
                            if let Some(object) = row.as_object_mut() {
                                object.insert("request_id".to_string(), json!(request_id));
                                object.insert("request_state".to_string(), json!("queued"));
                            }
                        }
                    }
                    row
                })
                .collect()
        };
        if let Some(live) = m.get_mut("live").and_then(|live| live.as_object_mut()) {
            let queued = live.get("queued").and_then(Value::as_i64).unwrap_or(0);
            live.insert("queued".to_string(), json!(queued + waiting.len() as i64));
            match live.get_mut("queue") {
                Some(queue_value) if queue_value.is_array() => {
                    if let Some(queue) = queue_value.as_array_mut() {
                        queue.extend(waiting);
                    }
                }
                _ => {
                    live.insert("queue".to_string(), Value::Array(waiting));
                }
            }
        }
        let mut out = m.as_object().cloned().unwrap_or_default();
        out.insert("models".to_string(), Value::Array(self.models()));
        out.insert("swap".to_string(), self.swap_status());
        if let Some(registry) = self.registry.lock().unwrap().clone() {
            out.insert("startup".to_string(), registry.status());
        }
        for (key, value) in self.extra_fields().as_object().cloned().unwrap_or_default() {
            out.insert(key, value);
        }
        out.insert("build".to_string(), self.build().unwrap_or(Value::Null));
        Value::Object(out)
    }

    /// The model's Prometheus snapshot, summing engine-scoped counters across pooled replicas
    /// (Python's `prom_snapshot`).
    pub fn prom_snapshot(&self, svc: &Arc<dyn RouterUnit>) -> Value {
        let mut snap = svc.prom_report();
        let pool = {
            let state = self.state.lock().unwrap();
            state.pools.get(&unit_key(svc)).cloned()
        };
        let Some(pool) = pool else {
            return snap;
        };
        let mut snaps = vec![snap.clone()];
        for replica in pool.iter().skip(1) {
            snaps.push(replica.prom_report());
        }
        // The expert lookups: a dict per replica that states one, summed by key.
        let lookups: Vec<&Value> = snaps
            .iter()
            .filter_map(|snap| snap.get("expert_lookups"))
            .filter(|value| value.is_object())
            .collect();
        if !lookups.is_empty() {
            let mut summed = Map::new();
            for key in ["vram", "peer", "ram", "ssd"] {
                let total: i64 = lookups
                    .iter()
                    .map(|lookup| lookup.get(key).and_then(Value::as_i64).unwrap_or(0))
                    .sum();
                summed.insert(key.to_string(), json!(total));
            }
            snap["expert_lookups"] = Value::Object(summed);
        }
        // The accepted positions: a `[count, tokens]` pair list per replica, summed column-wise.
        let accepted: Vec<&Vec<Value>> = snaps
            .iter()
            .filter_map(|snap| snap.get("accept_pos"))
            .filter_map(Value::as_array)
            .filter(|rows| !rows.is_empty())
            .collect();
        if !accepted.is_empty() {
            let width = accepted.iter().map(|rows| rows.len()).max().unwrap_or(0);
            let mut totals = Vec::new();
            for column in 0..width {
                let present: Vec<&&Vec<Value>> =
                    accepted.iter().filter(|rows| column < rows.len()).collect();
                let counts: i64 = present
                    .iter()
                    .map(|rows| rows[column].get(0).and_then(Value::as_i64).unwrap_or(0))
                    .sum();
                let tokens: i64 = present
                    .iter()
                    .map(|rows| rows[column].get(1).and_then(Value::as_i64).unwrap_or(0))
                    .sum();
                totals.push(json!([counts, tokens]));
            }
            snap["accept_pos"] = Value::Array(totals);
        }
        // The preemptions and the conversation totals: counted and timed, summed.
        let preemptions: Vec<&Value> = snaps
            .iter()
            .filter_map(|snap| snap.get("preemptions"))
            .filter(|value| value.is_object())
            .collect();
        if !preemptions.is_empty() {
            let count: i64 = preemptions
                .iter()
                .map(|entry| entry.get("count").and_then(Value::as_i64).unwrap_or(0))
                .sum();
            let seconds: f64 = preemptions
                .iter()
                .map(|entry| entry.get("seconds").and_then(Value::as_f64).unwrap_or(0.0))
                .sum();
            snap["preemptions"] = json!({ "count": count, "seconds": seconds });
        }
        let conversations: Vec<&Value> = snaps
            .iter()
            .filter_map(|snap| snap.get("conversation_totals"))
            .filter(|value| value.is_object())
            .collect();
        if !conversations.is_empty() {
            let restores: i64 = conversations
                .iter()
                .map(|entry| entry.get("restores").and_then(Value::as_i64).unwrap_or(0))
                .sum();
            let restored_tokens: i64 = conversations
                .iter()
                .map(|entry| entry.get("restored_tokens").and_then(Value::as_i64).unwrap_or(0))
                .sum();
            let restored_ms: f64 = conversations
                .iter()
                .map(|entry| entry.get("restored_ms").and_then(Value::as_f64).unwrap_or(0.0))
                .sum();
            snap["conversation_totals"] =
                json!({ "restores": restores, "restored_tokens": restored_tokens, "restored_ms": restored_ms });
        }
        snap
    }

    /// `note_peaks` in `serve/prometheus.py`: raise every model's high-water marks to its figures
    /// now, counted as `prom_entries` counts them (a pool's replicas summed, the router's turns
    /// waiting for the model added); the telemetry sampler's tick, once a second.
    pub fn note_peaks(&self) {
        let services: Vec<Arc<dyn RouterUnit>> = self.state.lock().unwrap().services.clone();
        for svc in services {
            let replicas: Vec<Arc<dyn RouterUnit>> = self.state.lock().unwrap().replicas_for(&svc);
            // The engine figures are read without the router's lock, as Python reads them outside
            // its condition; only the router's own turns are counted under it.
            let stats: Vec<SlotStats> = replicas.iter().map(|r| r.slot_stats()).collect();
            let cells: Vec<KvCell> = replicas.iter().map(|r| r.kv_cells()).collect();
            let running: i64 = stats.iter().map(|s| s.active).sum();
            let engine_waiting: i64 = stats.iter().map(|s| s.queue_depth).sum();
            let kv_used: i64 = cells.iter().map(|k| k.used_tokens).sum();
            let turns = self
                .state
                .lock()
                .unwrap()
                .queue
                .iter()
                .filter(|turn| turn.holds && unit_eq(&turn.svc, &svc))
                .count() as i64;
            self.state.lock().unwrap().peaks.note(
                &svc.model(),
                &[
                    ("running", Some(running)),
                    ("waiting", Some(engine_waiting + turns)),
                    ("kv_used_tokens", Some(kv_used)),
                ],
            );
        }
    }

    /// `prom_entries` in `serve/prometheus.py`: what GET /metrics renders for `svcs`: each model's
    /// figures (its high-water marks raised to them first) and its counters.
    pub fn prom_entries(&self, svcs: &[Arc<dyn RouterUnit>]) -> Vec<(Value, Value)> {
        let mut entries = Vec::with_capacity(svcs.len());
        for svc in svcs {
            let mut m = self.metrics(svc, &MetricsOpts { model_queue: true, ..MetricsOpts::default() });
            let live = m.get("live").cloned().unwrap_or(Value::Null);
            // Python's `or 0`: an absent or null figure reads zero; a missing KV cell stays None.
            let active = live
                .get("slots")
                .and_then(|slots| slots.get("active"))
                .and_then(Value::as_i64)
                .unwrap_or(0);
            let queued = live.get("queued").and_then(Value::as_i64).unwrap_or(0);
            let used = live
                .get("kv")
                .and_then(|kv| kv.get("used_tokens"))
                .and_then(Value::as_i64);
            let marks = self.state.lock().unwrap().peaks.note(
                &svc.model(),
                &[("running", Some(active)), ("waiting", Some(queued)), ("kv_used_tokens", used)],
            );
            let mut peaks = Map::new();
            for (key, value) in marks {
                peaks.insert(key, Value::from(value));
            }
            if let Some(object) = m.as_object_mut() {
                object.insert("peaks".to_string(), Value::Object(peaks));
            }
            entries.push((m, self.prom_snapshot(svc)));
        }
        entries
    }

    /// The model's high-water marks as they stand (Python reads them through `prom_entries`'
    /// `m["peaks"]`; the tests read them here).
    pub fn peak_marks(&self, model: &str) -> Vec<(String, i64)> {
        self.state.lock().unwrap().peaks.marks_of(model).into_iter().collect()
    }

    /// The running hardware sampler (Python's `shared.telemetry`), when one has been started.
    pub fn telemetry(&self) -> Option<Arc<Telemetry>> {
        self.telemetry.lock().unwrap().clone()
    }
}
