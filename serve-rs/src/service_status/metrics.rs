#[allow(unused_imports)]
use super::*;

impl<T: CoreTokenizer + ControlSource + DetokSource> ServiceCore<T> {
    /// `kv_cells` in `serve/service_status.py`: the KV cells in use — `used_tokens`, the context
    /// the running requests hold on the cards, and `capacity_tokens`, the cells all sessions
    /// together can hold before a request is refused when the engine states one. `rows`/`info`:
    /// the caller's own reads when it has them (the `/metrics` path reads both once); otherwise
    /// this method reads them itself, as Python does.
    pub fn kv_cells(&self, rows: Option<&[Value]>, info: Option<&Map<String, Value>>) -> KvCell {
        // Python's `rows = self.slot_table()[0] if self.loaded() else []`.
        let built;
        let rows: &[Value] = match rows {
            Some(rows) => rows,
            None => {
                built = if self.loaded() { self.slot_table(now()).0 } else { Vec::new() };
                &built
            }
        };
        // Python's `info = getattr(self.engine, "info", {}) or {}`.
        let owned;
        let info: &Map<String, Value> = match info {
            Some(info) => info,
            None => {
                owned = self.engine.info().unwrap_or_default();
                &owned
            }
        };
        // Python's `sum(int(r["ctx_used"] or 0) for r in rows if r["is_processing"] and
        // r["state"] != "preempted")`: a null or absent figure reads as 0.
        let used: i64 = rows
            .iter()
            .filter(|row| {
                row.get("is_processing").and_then(Value::as_bool).unwrap_or(false)
                    && row.get("state").and_then(Value::as_str) != Some("preempted")
            })
            .map(|row| row.get("ctx_used").and_then(Value::as_i64).unwrap_or(0))
            .sum();
        // Python's `ceiling if isinstance(ceiling, int) and ceiling >= 0 else None`: a float or a
        // negative reads as none. (`as_i64` also refuses a bool, which Python's `isinstance(True,
        // int)` accepts; an engine states a number.)
        let capacity = info
            .get("elastic_kv_ceiling")
            .and_then(Value::as_i64)
            .filter(|ceiling| *ceiling >= 0);
        KvCell {
            used_tokens: used,
            capacity_tokens: capacity,
        }
    }

    /// `telemetry_extra` in `serve/service_status.py`: this model's speeds, for the hardware
    /// sampler behind GET /metrics. `now`: the clock the rates are read at.
    pub fn telemetry_extra(&self, now: f64) -> Value {
        // Python reads `time.time()` once per call to `_tok_s` and `slot_table`; one `now` reads
        // all of them, as the module's clock convention states.
        let tok_s = self.tok_s(now);
        let prefill = self.prefill_tok_s_mean();
        let rows = self.slot_table(now).0;
        let slot_tok_s: Vec<Value> = rows
            .iter()
            .map(|row| row.get("tok_s").cloned().unwrap_or(Value::Null))
            .collect();
        json!({
            "tok_s": json!(tok_s),
            "prefill_tok_s_mean": prefill.map_or(Value::Null, |v| json!(v)),
            "slot_tok_s": slot_tok_s,
        })
    }

    /// `prom_snapshot` in `serve/service_status.py`: a thread-safe snapshot of the Prometheus
    /// counters and latency histograms, with the engine's own figures merged over them.
    pub fn prom_snapshot(&self) -> Value {
        // Python holds the status lock around the PromStats snapshot; PromStats is not behind a
        // lock here (the `&self` split is the compiler's), so the snapshot reads it directly.
        let mut snap = prom_base_value(&self.prom.snapshot());
        // Python's `if console is not None and hasattr(console, "prom_totals")`: the Rust console
        // always carries prom_totals, so the console's presence is the whole guard.
        if let Some(console) = self.engine.console() {
            if let Some(object) = console.prom_totals().as_object() {
                for (key, value) in object {
                    snap.insert(key.clone(), value.clone());
                }
            }
        }
        // Python's `ct = getattr(self.engine, "conversation_totals", None); if isinstance(ct, dict)`.
        if let Some(totals) = self.engine.conversation_totals() {
            snap.insert(
                "conversation_totals".to_string(),
                json!({
                    "restores": totals.restores,
                    "restored_tokens": totals.restored_tokens,
                    "restored_ms": totals.restored_ms,
                }),
            );
        }
        // Python's `isinstance(info.get("preemptions"), int) and clock is not None`: a batch
        // scheduler that preempts.
        let info = self.engine.info().unwrap_or_default();
        if let Some(clock) = self.engine.preempts() {
            if let Some(count) = info.get("preemptions").and_then(Value::as_i64) {
                snap.insert(
                    "preemptions".to_string(),
                    json!({ "count": count, "seconds": clock.seconds() }),
                );
            }
        }
        Value::Object(snap)
    }

    /// `metrics` in `serve/service_status.py`: GET /metrics — engine facts, live state, recent
    /// requests, hardware and speed history. `include_slots`: the console's `/metrics` with slots.
    /// `telemetry`: the hardware sampler (Python mirrors it onto every service —
    /// `router.py`'s `svc.telemetry = sampler`; the Rust slice keeps it on the router, so the
    /// caller passes it). `now`: the clock the rates and the staleness are read at.
    pub fn metrics(&self, now: f64, include_slots: bool, telemetry: Option<&Telemetry>) -> Value {
        let tel = telemetry.map(Telemetry::snapshot);
        self.metrics_with_snapshot(now, include_slots, tel)
    }

    pub(crate) fn metrics_with_snapshot(
        &self,
        now: f64,
        include_slots: bool,
        tel: Option<Value>,
    ) -> Value {
        // Python's `account = self.accounting`: the accounting is inlined into the core.
        let (hist_rows, mut totals) = {
            let _guard = self.status_lock.lock().unwrap();
            if let Some(shared) = &self.pool_accounting {
                let acc = shared.lock().unwrap_or_else(|e| e.into_inner());
                let hist_rows: Vec<Value> = acc.history.iter().map(|row| row.to_json()).collect();
                let mut totals = Map::new();
                totals.insert("since".to_string(), json!(acc.totals_since as i64));
                totals.insert("requests".to_string(), json!(acc.requests_done));
                for (key, value) in &acc.totals {
                    totals.insert(key.clone(), value.clone());
                }
                (hist_rows, totals)
            } else {
                let hist_rows: Vec<Value> = self.history.iter().map(|row| row.to_json()).collect();
                // Python's `{"since": int(account.totals_since), "requests": account.requests_done,
                // **account.totals}`: the totals' own keys go over the two.
                let mut totals = Map::new();
                totals.insert("since".to_string(), json!(self.totals_since as i64));
                totals.insert("requests".to_string(), json!(self.requests_done));
                for (key, value) in &self.totals {
                    totals.insert(key.clone(), value.clone());
                }
                (hist_rows, totals)
            }
        };
        totals_with_cost(
            &mut totals,
            self.cost_input_per_million,
            self.cost_output_per_million,
            self.cost_cache_write_per_million,
            self.cost_cache_hit_per_million,
        );
        let run = self.run_state(now);
        let slots = self.slot_stats();
        let (rows, queue) = self.slot_table(now);
        let mut info = self.engine.info().unwrap_or_default();
        // Python reads `info["preempted"]` and `kv_cells(rows, info)` off the info block before
        // `spill_of`/`engine_facts` pop their words; both keys survive the pops, but the reads
        // happen here first, in Python's order.
        let live_preempted = info.get("preempted").and_then(Value::as_i64);
        let kv = self.kv_cells(Some(&rows), Some(&info));
        let mut live = run.as_object().cloned().unwrap_or_default();
        live.insert("load".to_string(), self.load_progress().map_or(Value::Null, Value::Object));
        live.insert("queued".to_string(), json!(slots.queue_depth));
        live.insert(
            "slots".to_string(),
            json!({ "total": slots.total, "active": slots.active, "queue_depth": slots.queue_depth }),
        );
        live.insert("queue".to_string(), Value::Array(queue));
        live.insert(
            "kv".to_string(),
            json!({ "used_tokens": kv.used_tokens, "capacity_tokens": kv.capacity_tokens }),
        );
        // The batch scheduler's slots preempted now (its INFO running= line); none when it never said.
        live.insert("preempted".to_string(), live_preempted.map_or(Value::Null, |v| json!(v)));
        // Every routed (layer, expert) pair, on the SSD or not.
        let experts_total = info.get("spill_total").and_then(Value::as_i64);
        let spill = spill_of(&mut info);
        let (cards, l3) = engine_facts(&mut info);
        // A start under way reads 0; the last READY's context stands in until the new one arrives.
        let max_context = {
            let stated = self.engine.max_context();
            if stated != 0 { stated } else { self.engine.known_ctx() }
        };
        let mut engine_block = Map::new();
        engine_block.insert("model".to_string(), json!(self.model));
        engine_block.insert("max_context".to_string(), json!(max_context));
        for (key, value) in &info {
            engine_block.insert(key.clone(), value.clone());
        }
        engine_block.insert("spill".to_string(), spill.map_or(Value::Null, Value::Object));
        engine_block.insert(
            "expert_total".to_string(),
            experts_total.map_or(Value::Null, |v| json!(v)),
        );
        // Python's `tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else
        // {"now": {"gpus": []}, "history": {}, "static": {"gpus": []}}`.
        let tel: Value = tel
            .unwrap_or_else(|| json!({ "now": { "gpus": [] }, "history": {}, "static": { "gpus": [] } }));
        // Python's `_drop_stale_best` then `{k: dict(v) for k, v in self.best.items()}`. The book
        // is behind `&self` here, so the staleness clearing works on a clone: the reported figures
        // are the same (a stale book clears on every read), and `note_best` persists the book on
        // the `&mut` path as Python does.
        let best = {
            let _guard = self.status_lock.lock().unwrap();
            let mut book = self.best.clone();
            let gen = self.engine.gen().unwrap_or(book.best_gen);
            book.drop_stale_best(gen);
            let mut out = Map::new();
            for (key, record) in &book.best {
                let mut entry = Map::new();
                entry.insert("tok_s".to_string(), json!(record.tok_s));
                entry.insert("id".to_string(), json!(record.id));
                entry.insert("time".to_string(), json!(record.time));
                match record.output_tokens {
                    Some(output) => {
                        entry.insert("output_tokens".to_string(), json!(output));
                    }
                    None => {
                        entry.insert("read_tokens".to_string(), json!(record.read_tokens.unwrap_or(0)));
                    }
                }
                out.insert(key.clone(), Value::Object(entry));
            }
            out
        };
        let console = self.engine.console();
        let experts_map = console
            .as_ref()
            .map_or(Value::Null, |console| console.expert_map(now));
        let gaps = console.as_ref().map_or(Value::Null, |console| console.gaps());
        // The configured tier sizes under the engine's reported figures: the panel shows a tier as
        // off from the start, and the engine's CONV lines overwrite the figures when they arrive.
        let mut conversation = Map::new();
        if let Some(cfg) = self.engine.conv_cfg() {
            for (key, value) in cfg {
                conversation.insert(key, value);
            }
        }
        if let Some(conversation_live) = self.engine.conversation() {
            for (key, value) in conversation_live {
                conversation.insert(key, value);
            }
        }
        let hardware = hardware_view(
            tel.get("now").unwrap_or(&Value::Null),
            tel.get("static").unwrap_or(&Value::Null),
            &info,
            &cards,
            &l3,
        );
        let mut out = Map::new();
        if include_slots {
            out.insert("slots".to_string(), if self.loaded() { Value::Array(rows) } else { Value::Array(Vec::new()) });
        }
        out.insert("engine".to_string(), Value::Object(engine_block));
        out.insert("live".to_string(), Value::Object(live));
        // Python's `hist[::-1][:REQUESTS_SHOWN]`: newest first, the newest few.
        let mut requests = hist_rows;
        requests.reverse();
        requests.truncate(REQUESTS_SHOWN);
        out.insert("requests".to_string(), Value::Array(requests));
        out.insert("best".to_string(), Value::Object(best));
        out.insert("experts_map".to_string(), experts_map);
        out.insert("gaps".to_string(), gaps);
        // Python's `int(self.started_at)`; the core's `started_at` is `totals_since` (the unit's
        // `started_at` seam reports the same figure).
        out.insert("started".to_string(), json!(self.totals_since as i64));
        out.insert("totals".to_string(), Value::Object(totals));
        out.insert("conversation".to_string(), Value::Object(conversation));
        out.insert("hardware".to_string(), hardware);
        out.insert("hardware_static".to_string(), tel.get("static").cloned().unwrap_or(Value::Null));
        out.insert("history".to_string(), tel.get("history").cloned().unwrap_or(Value::Null));
        Value::Object(out)
    }

    /// `vram_state` in `serve/service_load.py`: the VRAM reserve's pending reservation, its applied
    /// figure and its last error. An empty applied dict is Python's falsy and reads as none.
    pub fn vram_state(&self) -> Value {
        let pending = self.vram_cv.queued();
        // Python's `applied or None`: an empty dict is falsy.
        let applied = self.vram_cv.applied().filter(|map| !map.is_empty());
        let error = self.vram_cv.error();
        json!({
            "pending": pending.map_or(Value::Null, Value::Object),
            "applied": applied.map_or(Value::Null, Value::Object),
            "error": error.map_or(Value::Null, Value::String),
        })
    }
}
