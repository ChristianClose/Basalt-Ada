#[allow(unused_imports)]
use super::*;

impl<T: CoreTokenizer + ControlSource + DetokSource> ServiceCore<T> {
    /// `slot_table` in `serve/service_status.py`: per-slot rows and the waiting requests. Row N is
    /// the engine's slot N when the engine says which request runs where (an idle row then shows
    /// what its slot holds for the next turn); otherwise the oldest running requests take the rows,
    /// each keeping its row until it ends. The rest of the live requests wait for admission.
    /// `now`: the clock the waited times are read at (Python reads `time.time()` inside the method).
    pub fn slot_table(&self, now: f64) -> (Vec<Value>, Vec<Value>) {
        let base = self.slot_stats();
        let total = base.total;
        let active = base.active;
        // Python's `_engine_slots`: the engine's own slot view when it carries one row per slot,
        // else none (`slot_view` is the EngineFacts seam's `getattr(engine, "slot_view", None)`).
        let view: Option<Vec<SlotView>> = self.engine.slot_view().filter(|v| v.len() as i64 == total);
        // Python's `owners = {v["owner"]: b for b, v in enumerate(view or []) if v["owner"] is not None}`.
        let mut owners: HashMap<u64, usize> = HashMap::new();
        if let Some(view) = &view {
            for (b, row) in view.iter().enumerate() {
                if let Some(owner) = row.owner {
                    owners.insert(owner, b);
                }
            }
        }
        // ---- the status lock: the live snapshot, the slot assignment, the queue and the last holds
        // One live entry: its status handle (the slot assignment writes back, as Python's
        // `st["slot"] = ...` mutates the shared status dict), its rate window and its address in
        // `slot_requests` (Python keys that dict by `id(st)`).
        let (by_slot, queue, last) = {
            let _guard = self.status_lock.lock().unwrap();
            let mut entries: Vec<(Arc<Mutex<RequestStatus>>, Arc<Mutex<VecDeque<(f64, i64)>>>, usize)> =
                if !self.live_reqs.is_empty() {
                    self.live_reqs
                        .iter()
                        .map(|entry| {
                            (
                                entry.status.clone(),
                                entry.rate.clone(),
                                Arc::as_ptr(&entry.status) as usize,
                            )
                        })
                        .collect()
                } else if self.status.lock().unwrap().busy {
                    // Python's serial path: the service's own status and rate window.
                    vec![(
                        self.status.clone(),
                        self.rate.clone(),
                        Arc::as_ptr(&self.status) as usize,
                    )]
                } else {
                    Vec::new()
                };
            // Python's `live.sort(key=lambda st: st.get("started") or 0)`: oldest first, stable.
            entries.sort_by(|a, b| {
                let sa = a.0.lock().unwrap().started;
                let sb = b.0.lock().unwrap().started;
                sa.partial_cmp(&sb).unwrap_or(Ordering::Equal)
            });
            // Python's owners split: a request in no slot waits for one; the rest keep their slots.
            let (running, waiting): (
                Vec<(Arc<Mutex<RequestStatus>>, Arc<Mutex<VecDeque<(f64, i64)>>>, usize)>,
                Vec<(Arc<Mutex<RequestStatus>>, Arc<Mutex<VecDeque<(f64, i64)>>>, usize)>,
            ) = if !owners.is_empty() {
                let mut run = Vec::new();
                let mut wait = Vec::new();
                for entry in entries {
                    if owners.contains_key(&entry.0.lock().unwrap().thread) {
                        run.push(entry);
                    } else {
                        wait.push(entry);
                    }
                }
                // Python's `st["slot"] = owners[st["thread"]]` on the shared status dicts.
                for entry in &run {
                    let thread = entry.0.lock().unwrap().thread;
                    let slot = owners.get(&thread).copied();
                    entry.0.lock().unwrap().slot = slot;
                }
                (run, wait)
            } else {
                let cut = (active.max(0) as usize).min(entries.len());
                (entries.drain(..cut).collect(), entries)
            };
            // Python's `taken` and the free-slot assignment; `st["slot"] = next(free, None)`.
            let mut taken: HashSet<usize> = HashSet::new();
            for entry in &running {
                if let Some(slot) = entry.0.lock().unwrap().slot {
                    if (slot as i64) < total {
                        taken.insert(slot);
                    }
                }
            }
            for entry in &running {
                let needs = {
                    let slot = entry.0.lock().unwrap().slot;
                    slot.is_none() || (slot.unwrap() as i64) >= total
                };
                if needs {
                    let next_free = (0..total.max(0) as usize).find(|i| !taken.contains(i));
                    entry.0.lock().unwrap().slot = next_free;
                    if let Some(i) = next_free {
                        taken.insert(i);
                    }
                }
            }
            // by_slot: slot -> (the status, its rate window, the request's live fields), in the
            // running order. A repeated slot key overwrites the value and keeps the position, as
            // Python's dict comprehension does (an exhausted `next(...)` hands out `None` twice).
            let mut by_slot: IndexMap<Option<usize>, (RequestStatus, Vec<(f64, i64)>, Value)> =
                IndexMap::new();
            for entry in &running {
                let status = entry.0.lock().unwrap().clone();
                let rate = entry.1.lock().unwrap().iter().copied().collect();
                let live_req = self
                    .slot_requests
                    .iter()
                    .find(|(addr, _)| *addr == entry.2)
                    .and_then(|(_, req)| req.clone());
                by_slot.insert(status.slot, (status, rate, request_fields(live_req.as_deref())));
            }
            // The queue: the waiting live statuses, then the admission-waiting rows by arrival.
            let mut queue: Vec<Value> = Vec::new();
            let mut push_queue = |status: &RequestStatus, live_req: Option<&crate::live::LiveRequest>| {
                // Python's `request_fields(self.slot_requests.get(id(st)) or st.get("live"))`: a
                // live status is always in slot_requests; the `st.get("live")` fallback stands for
                // the admission-waiting rows, whose `live` the Rust [`WaitingRow`] carries.
                let mut row = Map::new();
                row.insert("api".to_string(), json!(status.api));
                row.insert("model".to_string(), json!(status.model));
                row.insert("prompt_tokens".to_string(), json!(status.prompt_tokens));
                if let Some(fields) = request_fields(live_req).as_object() {
                    for (key, value) in fields {
                        row.insert(key.clone(), value.clone());
                    }
                }
                // Python's `round(now - (st.get("started") or now), 1)`: a zero start reads as now.
                let started = if status.started != 0.0 { status.started } else { now };
                row.insert("waited_s".to_string(), json!(py_round(now - started, 1)));
                queue.push(Value::Object(row));
            };
            for entry in &waiting {
                let status = entry.0.lock().unwrap().clone();
                let live_req = self
                    .slot_requests
                    .iter()
                    .find(|(addr, _)| *addr == entry.2)
                    .and_then(|(_, req)| req.clone());
                push_queue(&status, live_req.as_deref());
            }
            let mut waiting_rows: Vec<crate::service_finish::WaitingRow> =
                self.waiting.values().cloned().collect();
            // Python's `sorted(self.waiting.values(), key=lambda w: w["started"])`.
            waiting_rows.sort_by(|a, b| a.started.partial_cmp(&b.started).unwrap_or(Ordering::Equal));
            for row in &waiting_rows {
                let status = RequestStatus {
                    api: row.api.clone(),
                    model: row.model.clone(),
                    prompt_tokens: row.prompt_tokens,
                    started: row.started,
                    ..RequestStatus::default()
                };
                push_queue(&status, row.live.as_deref());
            }
            // Python's `last = {k: dict(v) for k, v in self.slot_last.items()}`.
            let last = self.slot_last.clone();
            (by_slot, queue, last)
        };
        // ---- outside the lock: the engine's figures ----
        // Python's `reading`: the slots whose request has no first token yet, in by_slot order.
        let reading: Vec<Option<usize>> = by_slot
            .iter()
            .filter(|(_, (status, _, _))| status.first_token.is_none())
            .map(|(slot, _)| *slot)
            .collect();
        // Python's `pre = str((info or {}).get("preempted_slots") or "")` and the digit split.
        let info = self.engine.info().unwrap_or_default();
        let pre = match info.get("preempted_slots") {
            None | Some(Value::Null) => String::new(),
            Some(Value::String(word)) => word.clone(),
            // Python's `str(...)` of a non-string figure; a JSON scalar renders as its str reads.
            Some(other) => other.to_string(),
        };
        // Python's `{int(x) for x in pre.split(",") if x.strip().isdigit()}`. `is_ascii_digit`
        // narrows Python's Unicode `isdigit`; an engine's INFO word carries ASCII digits.
        let preempted: HashSet<usize> = pre
            .split(',')
            .filter_map(|word| {
                let trimmed = word.trim();
                if !trimmed.is_empty() && trimmed.chars().all(|c| c.is_ascii_digit()) {
                    trimmed.parse().ok()
                } else {
                    None
                }
            })
            .collect();
        // Python's `progress = getattr(self.engine, "progress", None)`.
        let progress = self.engine.progress();
        // Python's `console = getattr(self.engine, "console", None)`.
        let console = self.engine.console();
        // Python's second status-lock read: each slot's last request's start, for an idle slot's
        // console figures. A row states its pool GPU only when the service shares one; the None
        // key stands for a service without one, as Python's `r.get("gpu") == self.pool_gpu` does.
        let mut last_start: HashMap<usize, f64> = HashMap::new();
        {
            let _guard = self.status_lock.lock().unwrap();
            for row in self.history.iter() {
                if let Some(slot) = row.slot {
                    if row.gpu == self.pool_gpu {
                        last_start.insert(slot, row.time);
                    }
                }
            }
        }
        // Python's `drafts`: one snapshot per call — the callable, or the `slot_drafts` attribute
        // the production impl falls back to — states one dict generation.
        let drafts: HashMap<usize, (Option<i64>, Option<i64>, f64)> =
            self.engine.get_slot_drafts().unwrap_or_default();
        let mut rows: Vec<Value> = Vec::new();
        for i in 0..total.max(0) as usize {
            let mut row = Map::new();
            // Python's `held = dict(last.get(i, {}))` and a batch slot's own counts when newer
            // than a solo request's (`bd[2] >= held.get("at", 0)`).
            let held = last.get(&i).copied();
            let ctx_used = held.map_or(0, |hold| hold.ctx);
            let mut drafts_offered = held.and_then(|hold| hold.offered);
            let mut drafts_accepted = held.and_then(|hold| hold.accepted);
            if let Some(&(accepted, offered, at)) = drafts.get(&i) {
                let held_at = held.map_or(0.0, |hold| hold.at);
                if at >= held_at {
                    drafts_accepted = accepted;
                    drafts_offered = offered;
                }
            }
            // Python's `cons`: the engine's own figures of the slot's current or last request.
            let since = match by_slot.get(&Some(i)) {
                Some((status, _, _)) => Some(status.started),
                None => last_start.get(&i).copied(),
            };
            let cons: Value = match &console {
                Some(console) => console.slot(i as i64, since, now),
                // Python's default when the engine has no console.
                None => json!({ "accept_pos": null, "accept_hist": null, "hit": null }),
            };
            let cons_has_offered = cons
                .as_object()
                .is_some_and(|object| object.contains_key("drafts_offered"));
            let cons_has_accepted = cons
                .as_object()
                .is_some_and(|object| object.contains_key("drafts_accepted"));
            row.insert("id".to_string(), json!(i));
            row.insert("n_ctx".to_string(), json!(self.engine.max_context()));
            row.insert("is_processing".to_string(), json!(by_slot.contains_key(&Some(i))));
            row.insert("state".to_string(), json!("idle"));
            row.insert("api".to_string(), Value::Null);
            row.insert("model".to_string(), Value::Null);
            row.insert("tok_s".to_string(), json!(0.0));
            row.insert("generated".to_string(), json!(0));
            row.insert("max_tokens".to_string(), Value::Null);
            row.insert("prompt_tokens".to_string(), json!(0));
            row.insert("prefill_done".to_string(), json!(0));
            row.insert("reused".to_string(), Value::Null);
            row.insert("ttft_s".to_string(), Value::Null);
            row.insert("draft_len".to_string(), Value::Null);
            row.insert("ctx_used".to_string(), json!(ctx_used));
            row.insert(
                "drafts_offered".to_string(),
                drafts_offered.map_or(Value::Null, |v| json!(v)),
            );
            // Draft counts are the slot's last finished request's.
            row.insert(
                "drafts_accepted".to_string(),
                drafts_accepted.map_or(Value::Null, |v| json!(v)),
            );
            row.insert("started".to_string(), Value::Null);
            row.insert("path".to_string(), Value::Null);
            row.insert("prompt_ms".to_string(), Value::Null);
            // Python's `**cons`: the engine's own figures overwrite the base row's.
            if let Some(object) = cons.as_object() {
                for (key, value) in object {
                    row.insert(key.clone(), value.clone());
                }
            }
            // Python's `if view: row["ctx_used"] = view[i]["held"]`.
            if let Some(view) = &view {
                row.insert("ctx_used".to_string(), json!(view[i].held as i64));
            }
            if let Some((status, rate, fields)) = by_slot.get(&Some(i)) {
                // Python's `if "request_id" in st: row.update(...)`: the merged status carries the
                // live request's fields.
                if let Some(object) = fields.as_object() {
                    if object.contains_key("request_id") {
                        row.insert(
                            "request_id".to_string(),
                            object.get("request_id").cloned().unwrap_or(Value::Null),
                        );
                        row.insert(
                            "request_state".to_string(),
                            object.get("request_state").cloned().unwrap_or(Value::Null),
                        );
                    }
                }
                let prompt = status.prompt_tokens;
                let generated = status.generated;
                let decoding = status.first_token.is_some();
                // Python's `done`: the whole prompt once decoding; the engine's read figure while
                // this slot is the only one still reading.
                let done: Option<i64> = if decoding {
                    Some(prompt)
                } else if let Some((read, _)) = progress {
                    if reading.len() == 1 && reading[0] == Some(i) {
                        Some(read.min(prompt))
                    } else {
                        None
                    }
                } else {
                    None
                };
                // Python's `(st.get("windows") or 0) + (st.get("run_windows") or 0)`, the window
                // tokens likewise: the finished passes' windows and the run in progress.
                let windows = status.windows.unwrap_or(0) + status.run_windows;
                let win_tokens = status.window_tokens.unwrap_or(0) + status.run_tokens;
                row.insert(
                    "state".to_string(),
                    json!(if decoding { "decoding" } else { "prefill" }),
                );
                row.insert("api".to_string(), json!(status.api));
                row.insert("model".to_string(), json!(status.model));
                row.insert(
                    "tok_s".to_string(),
                    json!(py_round(
                        rate_of(
                            &LiveStatus {
                                busy: status.busy,
                                first_token: status.first_token,
                                generated: status.generated,
                            },
                            rate,
                            now,
                        ),
                        1,
                    )),
                );
                row.insert("generated".to_string(), json!(generated));
                row.insert("max_tokens".to_string(), json!(status.max_tokens));
                row.insert("prompt_tokens".to_string(), json!(prompt));
                row.insert("prefill_done".to_string(), done.map_or(Value::Null, |v| json!(v)));
                row.insert("ctx_used".to_string(), json!(prompt + generated));
                row.insert("reused".to_string(), status.reused.map_or(Value::Null, |v| json!(v)));
                // Python's `round(st["first_token"] - st["started"], 2) if decoding and
                // st.get("started")`: a zero start is Python's falsy.
                row.insert(
                    "ttft_s".to_string(),
                    match (decoding, status.first_token, status.started != 0.0) {
                        (true, Some(first_token), true) => {
                            json!(py_round(first_token - status.started, 2))
                        }
                        _ => Value::Null,
                    },
                );
                row.insert(
                    "draft_len".to_string(),
                    if windows != 0 {
                        json!(py_round(win_tokens as f64 / windows as f64, 2))
                    } else {
                        Value::Null
                    },
                );
                row.insert("started".to_string(), json!(status.started));
                row.insert("path".to_string(), json!(status.path));
                row.insert("prompt_ms".to_string(), status.prompt_ms.map_or(Value::Null, |v| json!(v)));
                // Python's `drafts_offered=row.get(...) if console is None or "drafts_offered" in
                // cons else None`: a running request's own drafts (the engine's XSLOT counts), none
                // before its first window.
                if console.is_some() && !cons_has_offered {
                    row.insert("drafts_offered".to_string(), Value::Null);
                }
                if console.is_some() && !cons_has_accepted {
                    row.insert("drafts_accepted".to_string(), Value::Null);
                }
            }
            // Python's `if i in preempted`: its cells wait in RAM for the KV pool's room.
            if preempted.contains(&i) {
                row.insert("state".to_string(), json!("preempted"));
            }
            rows.push(Value::Object(row));
        }
        (rows, queue)
    }
}
