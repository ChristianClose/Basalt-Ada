#[allow(unused_imports)]
use super::*;

impl<T: CoreTokenizer + ControlSource + DetokSource> ServiceCore<T> {
    /// `v1_status` in `serve/service_status.py`: GET /v1/status — model, context, APIs, activity
    /// and last timings, for clients that poll status. `telemetry`: the hardware sampler (as
    /// [`metrics`]); `now`: the clock the uptimes are read at.
    pub fn v1_status(&self, now: f64, telemetry: Option<&Telemetry>) -> Value {
        let tel = telemetry.map(Telemetry::current);
        self.v1_status_with_telemetry(now, tel)
    }

    pub(crate) fn v1_status_with_telemetry(
        &self,
        now: f64,
        tel: Option<(Value, Value)>,
    ) -> Value {
        let (status, last_timings, last_request_at) = {
            let _guard = self.status_lock.lock().unwrap();
            let lt = match &self.pool_accounting {
                Some(shared) => shared.lock().unwrap_or_else(|e| e.into_inner()).last_timings.clone(),
                None => self.last_timings.clone(),
            };
            (
                self.status.lock().unwrap().clone(),
                lt,
                self.last_request_at,
            )
        };
        // Python's `now, static = self.telemetry.current() if getattr(self, "telemetry", None)
        // else ({}, {})`.
        let (now_tel, static_tel) =
            tel.unwrap_or_else(|| (Value::Object(Map::new()), Value::Object(Map::new())));
        let gpus = now_tel.get("gpus").and_then(Value::as_array).cloned().unwrap_or_default();
        let gpus_static = static_tel
            .get("gpus")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        // Python's `hw, name = (gpus[0] if gpus else {}), (gpus_static[0].get("name") if
        // gpus_static else None)`.
        let hw = gpus.first().cloned().unwrap_or(Value::Object(Map::new()));
        let name = gpus_static
            .first()
            .and_then(|gpu| gpu.get("name"))
            .cloned()
            .unwrap_or(Value::Null);
        // Python's `scaled(v, unit, digits) = round(v / unit, digits) if isinstance(v, (int,
        // float)) else None`.
        let scaled = |value: &Value, unit: f64, digits: usize| -> Value {
            value
                .as_f64()
                .map_or(Value::Null, |v| json!(py_round(v / unit, digits)))
        };
        let busy = status.busy;
        let ctx = self.engine.max_context() as i64;
        let images = self.vision.is_some();
        let info = self.engine.info().unwrap_or_default();
        let serving = (self.engine.batch() as i64).max(1);
        let asked = fact_int(&info, "batch_slots_asked");
        // The engine's asked slots stand when it stated any; its serving slots otherwise.
        let requested = if asked > 0 { asked } else { serving };
        let sched = self.scheduler();
        // Python's `last_t = dict(self.last_timings)` — the timings plus the `at` stamp the finish
        // wrote (`service_finish.py`: `dict(timings, at=int(time.time()))`).
        let last_t = last_timings.map(|(timings, at)| {
            let mut value = timings_value(&timings);
            if let Some(object) = value.as_object_mut() {
                object.insert("at".to_string(), json!(at));
            }
            value
        });
        // Python's `dict(info.get("vram") or {}, elastic=bool(...), **self.vram_state())`.
        let mut vram = info
            .get("vram")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        vram.insert(
            "elastic".to_string(),
            json!(py_truthy(info.get("vram_elastic").unwrap_or(&Value::Null))),
        );
        if let Some(state) = self.vram_state().as_object() {
            for (key, value) in state {
                vram.insert(key.clone(), value.clone());
            }
        }
        // Python's gpu block rides only when a static name is truthy; the ram block only when the
        // sampler states a total.
        let machine_gpu = if py_truthy(&name) {
            json!({
                "name": name,
                "used_mib": scaled(hw.get("mem_used").unwrap_or(&Value::Null), (1u64 << 20) as f64, 0),
                "total_mib": scaled(hw.get("mem_total").unwrap_or(&Value::Null), (1u64 << 20) as f64, 0),
                "util_pct": hw.get("util").cloned().unwrap_or(Value::Null),
                "temp_c": hw.get("temp").cloned().unwrap_or(Value::Null),
                "power_w": hw.get("power").cloned().unwrap_or(Value::Null),
            })
        } else {
            Value::Null
        };
        let ram_total = now_tel.get("ram_total");
        let machine_ram = if py_truthy(ram_total.unwrap_or(&Value::Null)) {
            json!({
                "used_gib": scaled(now_tel.get("ram_used").unwrap_or(&Value::Null), (1u64 << 30) as f64, 1),
                "total_gib": scaled(ram_total.unwrap_or(&Value::Null), (1u64 << 30) as f64, 1),
            })
        } else {
            Value::Null
        };
        json!({
            "service": "basalt",
            "model": self.model,
            "loaded": self.loaded(),
            "loading": self.loading,
            "load": self.load_progress().map_or(Value::Null, Value::Object),
            "asleep": self.engine.asleep(),
            // Python's `hasattr(self.engine, "restart") and not self.external_sleep`: the Rust
            // EngineFacts::restart always exists (it defaults to Ok(())), so the hasattr half is
            // always true and auto_load reads as `not external_sleep`.
            "auto_load": !self.external_sleep,
            "external_sleep": self.external_sleep,
            "structured_output": {
                "formats": ["json_object", "json_schema"],
                "method": "grammar",
                "constrained_decoding": self.grammar_engine,
                "stream_buffered": false,
            },
            // Python's `int(self.started_at)`; the core's `started_at` is `totals_since`.
            "started": json!(self.totals_since as i64),
            "uptime_s": json!((now - self.totals_since) as i64),
            "cache_max_tokens": json!(ctx),
            // The cells of K/V all sessions together can hold before a request is refused (none:
            // no elastic KV).
            "context": {
                "native": json!(ctx),
                "max_positions": json!(ctx),
                "elastic_kv_ceiling": info.get("elastic_kv_ceiling").cloned().unwrap_or(Value::Null),
            },
            "concurrency": {
                "serving": json!(serving),
                "requested": json!(requested),
                "running": json!(sched.running),
                "queued": json!(sched.queued),
                "preempted": json!(sched.preempted),
                "preemptions": json!(sched.preemptions),
            },
            "dialects": ["/v1/chat/completions", "/v1/messages", "/v1/responses"],
            "vision": { "enabled": images, "available": images, "error": null },
            "activity": {
                "requests": json!(self.requests_done + busy as i64),
                "in_flight": json!(busy as i64 + status.queued),
                "last_request_at": last_request_at
                    .filter(|at| *at != 0.0)
                    .map_or(Value::Null, |at| json!(at as i64)),
            },
            "last_timings": last_t.unwrap_or(Value::Null),
            "vram": Value::Object(vram),
            "machine": {
                "at": json!(now as i64),
                "gpu": machine_gpu,
                "ram": machine_ram,
            },
        })
    }

    /// The `/status` body (handler.py's `/status` branch): the service's status, the newest live
    /// request's fields over it, the rate figures while a request decodes, and `started` /
    /// `first_token` dropped. Python inlines this over the service's state in the handler; the
    /// Rust handler reaches the core only through a seam, so the body lands here. `now`: the clock
    /// the elapsed time and the rate window are read at.
    pub fn status_body(&self, now: f64) -> Value {
        let mut shown: Map<String, Value>;
        let decoding: bool;
        let busy: bool;
        let started: f64;
        {
            let _guard = self.status_lock.lock().unwrap();
            let service = self.status.lock().unwrap().clone();
            // Python's `live = list(shown.live_reqs.values())`: the (status, rate) pairs; the
            // handler reads the statuses, the newest last.
            let handles: Vec<Arc<Mutex<RequestStatus>>> =
                self.live_reqs.iter().map(|entry| entry.status.clone()).collect();
            let live: Vec<RequestStatus> =
                handles.iter().map(|handle| handle.lock().unwrap().clone()).collect();
            shown = status_to_map(&service);
            // Python's `if live or s.get("busy")`: the shown request's live fields. `current` is
            // the newest live status, or the service's own in the serial path.
            if !live.is_empty() || service.busy {
                let addr = handles
                    .last()
                    .map_or_else(|| Arc::as_ptr(&self.status) as usize, |handle| Arc::as_ptr(handle) as usize);
                let live_req = self
                    .slot_requests
                    .iter()
                    .find(|(address, _)| *address == addr)
                    .and_then(|(_, req)| req.clone());
                if let Some(fields) = request_fields(live_req.as_deref()).as_object() {
                    for (key, value) in fields {
                        shown.insert(key.clone(), value.clone());
                    }
                }
            }
            if let Some(newest) = live.last() {
                // Python's `st.setdefault("started", shown.status.get("started"))`: a status that
                // never recorded a start (the Rust zero) borrows the service's.
                let mut newest = newest.clone();
                if newest.started == 0.0 {
                    newest.started = service.started;
                }
                for (key, value) in status_to_map(&newest) {
                    shown.insert(key, value);
                }
            } else if !service.busy {
                // Python's `elif not s.get("busy")`: no request running — a finished copy is stale.
                shown.insert("phase".to_string(), Value::Null);
                shown.insert("generated".to_string(), json!(0));
            }
            // Python's `decoding`: any live request decoding, though the one shown may still be
            // reading its prompt.
            decoding = live.iter().any(|status| status.first_token.is_some())
                || (live.is_empty()
                    && shown
                        .get("first_token")
                        .and_then(Value::as_f64)
                        .is_some_and(|first| first != 0.0));
            busy = shown.get("busy").and_then(Value::as_bool).unwrap_or(false);
            started = shown.get("started").and_then(Value::as_f64).unwrap_or(0.0);
        }
        let mut out = shown;
        if busy {
            // Python's `s["elapsed_s"] = round(now - s["started"], 1)`.
            out.insert("elapsed_s".to_string(), json!(py_round(now - started, 1)));
            if decoding {
                // Python's `s["tokens_per_s"]` / `s["tokens_per_s_mean"]`: the service's rate
                // figures, rounded.
                out.insert("tokens_per_s".to_string(), json!(py_round(self.tok_s(now), 1)));
                out.insert("tokens_per_s_mean".to_string(), json!(py_round(self.tok_s_mean(now), 1)));
            }
        }
        // Python's `for k in ("started", "first_token"): s.pop(k, None)`.
        out.remove("started");
        out.remove("first_token");
        Value::Object(out)
    }
}

/// Python's truthiness of a status figure: `null` and an absent key are false, a bool is itself,
/// a number is false at zero, and an empty string / list / dict is false. The status body and the
/// `/v1/status` machine blocks read these guards (`if name`, `if now.get("ram_total")`).
pub(super) fn py_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|number| number != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(object) => !object.is_empty(),
    }
}

/// One histogram as Python's `Histogram.snapshot()` tuple: `(buckets, counts, sum, count)`, which
/// JSON renders as a four-element array (`prometheus.py`'s `PromStats.snapshot`).
pub(super) fn hist_value(snapshot: &HistSnap) -> Value {
    json!([snapshot.buckets, snapshot.counts, snapshot.sum, snapshot.count])
}

/// Python's `PromStats.snapshot()` dict: the four histograms as their `(buckets, counts, sum,
/// count)` tuples and the counters as they stand. The engine-scoped figures (`expert_lookups`,
/// `accept_pos`, `preemptions`, `conversation_totals`) are merged over this by [`ServiceCore::prom_snapshot`],
/// as Python merges `console.prom_totals()` and the engine's own counts.
pub(super) fn prom_base_value(snapshot: &PromSnapshot) -> Map<String, Value> {
    let mut out = Map::new();
    out.insert("ttft".to_string(), hist_value(&snapshot.ttft));
    out.insert("e2e".to_string(), hist_value(&snapshot.e2e));
    out.insert("tpot".to_string(), hist_value(&snapshot.tpot));
    out.insert("queue".to_string(), hist_value(&snapshot.queue));
    out.insert("kv_refused".to_string(), json!(snapshot.kv_refused));
    out.insert("finished".to_string(), json!(snapshot.finished));
    out.insert("drafts_offered".to_string(), json!(snapshot.drafts_offered));
    out.insert("drafts_accepted".to_string(), json!(snapshot.drafts_accepted));
    out
}

/// The status dict as JSON: Python's `dict(shown.status)` — every field the status carries, under
/// Python's status-dict key names (`service_finish.py`'s `st.update(...)`). Deviation: Python's
/// status dict carries only the keys a request has set (it starts `{"busy": False, "queued": 0}`
/// and pops `tail`/`tool` at the end); the Rust status is a struct whose fields are always present,
/// so this states every field, `null`/empty standing in for an unset one.
pub(super) fn status_to_map(status: &RequestStatus) -> Map<String, Value> {
    let mut pass_counts = Map::new();
    if status.pass_counts.is_counted() {
        // Python's `pass_counts` after the first pass: every counter of the groups, `None` when a
        // completed pass omitted it.
        pass_counts.insert(
            "drafts_offered".to_string(),
            status.pass_counts.drafts_offered.map_or(Value::Null, |v| json!(v)),
        );
        pass_counts.insert(
            "drafts_accepted".to_string(),
            status.pass_counts.drafts_accepted.map_or(Value::Null, |v| json!(v)),
        );
        pass_counts.insert("hits".to_string(), status.pass_counts.hits.map_or(Value::Null, |v| json!(v)));
        pass_counts.insert("lookups".to_string(), status.pass_counts.lookups.map_or(Value::Null, |v| json!(v)));
        pass_counts.insert(
            "offloaded".to_string(),
            status.pass_counts.offloaded.map_or(Value::Null, |v| json!(v)),
        );
        pass_counts.insert(
            "file_reads".to_string(),
            status.pass_counts.file_reads.map_or(Value::Null, |v| json!(v)),
        );
    }
    let mut out = Map::new();
    out.insert("busy".to_string(), json!(status.busy));
    out.insert("queued".to_string(), json!(status.queued));
    // Python's status dict carries only the keys a request has set, so an unset figure reads as
    // `None` through `.get()`; the Rust struct's empty string is its unset state and serialises as
    // null, as the dict's absent key does.
    let word = |text: &str| -> Value {
        if text.is_empty() { Value::Null } else { json!(text) }
    };
    out.insert("phase".to_string(), word(&status.phase));
    out.insert("prompt_tokens".to_string(), json!(status.prompt_tokens));
    out.insert("generated".to_string(), json!(status.generated));
    out.insert("started".to_string(), json!(status.started));
    out.insert("first_token".to_string(), status.first_token.map_or(Value::Null, |v| json!(v)));
    out.insert(
        "tool".to_string(),
        status.tool.as_ref().map_or(Value::Null, |tool| json!(tool)),
    );
    out.insert("tail".to_string(), word(&status.tail));
    out.insert("path".to_string(), word(&status.path));
    out.insert("prompt_ms".to_string(), status.prompt_ms.map_or(Value::Null, |v| json!(v)));
    out.insert("decode_ms".to_string(), status.decode_ms.map_or(Value::Null, |v| json!(v)));
    out.insert("decoded".to_string(), status.decoded.map_or(Value::Null, |v| json!(v)));
    out.insert("passes".to_string(), status.passes.map_or(Value::Null, |v| json!(v)));
    out.insert("windows".to_string(), status.windows.map_or(Value::Null, |v| json!(v)));
    out.insert("window_tokens".to_string(), status.window_tokens.map_or(Value::Null, |v| json!(v)));
    out.insert("pass_counts".to_string(), Value::Object(pass_counts));
    out.insert("max_tokens".to_string(), json!(status.max_tokens));
    out.insert("slot".to_string(), status.slot.map_or(Value::Null, |slot| json!(slot)));
    out.insert("reused".to_string(), status.reused.map_or(Value::Null, |v| json!(v)));
    out.insert("thread".to_string(), json!(status.thread));
    out.insert("api".to_string(), word(&status.api));
    out.insert("model".to_string(), word(&status.model));
    out.insert("run_tokens".to_string(), json!(status.run_tokens));
    out.insert("run_windows".to_string(), json!(status.run_windows));
    out
}
