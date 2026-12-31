#[allow(unused_imports)]
use super::*;

// ─── The request accounting (Python's `ServiceFinish`) ────────────────────────

impl<T: CoreTokenizer + ControlSource + DetokSource> ServiceCore<T> {
    /// Python's `_start_request`: the request leaves the queue and the engine starts reading its
    /// prompt. `par`: the request keeps its own status and rate window (the parallel case); otherwise
    /// `st`/`rate` are the service's own (Python's `st = self.status`, `rate = self.rate`). `wait_key`:
    /// this request's entry in `waiting`. `live`: its answer-now state, when it registered one.
    #[allow(clippy::too_many_arguments)]
    pub fn start_request(
        &mut self,
        st: &Arc<Mutex<RequestStatus>>,
        rate: &Arc<Mutex<VecDeque<(f64, i64)>>>,
        par: bool,
        wait_key: usize,
        path: &str,
        ids: &[u32],
        max_new: i64,
        live: Option<Arc<LiveRequest>>,
    ) {
        self.start_request_n(st, rate, par, wait_key, path, ids.len() as i64, max_new, live);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn start_request_n(
        &mut self,
        st: &Arc<Mutex<RequestStatus>>,
        rate: &Arc<Mutex<VecDeque<(f64, i64)>>>,
        par: bool,
        wait_key: usize,
        path: &str,
        prompt_tokens: i64,
        max_new: i64,
        live: Option<Arc<LiveRequest>>,
    ) {
        let lock = self.status_lock.clone();
        let _guard = lock.lock().unwrap();
        let key = Arc::as_ptr(st) as usize;
        // The server's queue loses one (Python's `self.status["queued"] -= 1`, always the service's).
        {
            let mut server = self.status.lock().unwrap();
            server.queued -= 1;
        }
        self.waiting.remove(&wait_key);
        self.slot_requests.push((key, live));
        let started = now();
        // Python's `getattr(self.request_ctx, "model", None) or self.model`.
        let model = match &self.request_ctx.model {
            Some(m) if !m.is_empty() => m.clone(),
            _ => self.model.clone(),
        };
        let api = if path == "/v1/messages" { "anthropic" } else { "openai" };
        {
            let mut s = st.lock().unwrap();
            s.busy = true;
            s.phase = "reading the prompt".to_string();
            s.prompt_tokens = prompt_tokens;
            s.generated = 0;
            s.started = started;
            s.first_token = None;
            s.tool = None;
            s.tail.clear();
            s.path = path.to_string();
            s.prompt_ms = None;
            s.decode_ms = None;
            s.decoded = None;
            s.passes = None;
            s.windows = None;
            s.window_tokens = None;
            s.pass_counts = PassCounts::default();
            s.max_tokens = max_new;
            s.slot = None;
            s.reused = None;
            s.thread = thread_id();
            s.api = api.to_string();
            s.model = model;
        }
        if par {
            // The request keeps its own status and rate window; the service's status mirrors it.
            self.live_reqs.push(LiveEntry { status: st.clone(), rate: rate.clone() });
            let queued = {
                let src = st.lock().unwrap();
                let mut dst = self.status.lock().unwrap();
                let queued = dst.queued;
                *dst = src.clone();
                // Python's `self.status.update(st)` copies the request's keys; the request's status
                // carries no `queued`, so the service's own counter survives the update.
                dst.queued = queued;
                queued
            };
            let _ = queued;
        }
        self.last_request_at = Some(now());
        rate.lock().unwrap().clear(); // drop the previous request's samples
    }

    /// Python's `_count_pass`: count this pass once after draining its generator, including a soft
    /// stop or disconnect. `run_last` is the engine's `last` after the pass; `pass_last0_gen` the
    /// generation it had before (Python's `run_last is pass_last0`: a differing generation means a
    /// fresh DONE line, the same one means the engine did not rebind `last`). `pass_tokens` is the
    /// tokens this pass wrote.
    pub fn count_pass(
        &mut self,
        st: &Arc<Mutex<RequestStatus>>,
        run_last: Option<&RunState>,
        pass_last0_gen: Option<u64>,
        pass_tokens: i64,
    ) {
        let lock = self.status_lock.clone();
        let _guard = lock.lock().unwrap();
        {
            let mut s = st.lock().unwrap();
            s.run_tokens = 0;
            s.run_windows = 0;
        }
        // `not isinstance(run_last, dict)`: no engine `last` at all.
        let run = match run_last {
            Some(rs) => rs,
            None => return,
        };
        // `run_last is pass_last0`: no new DONE line.
        if pass_last0_gen == Some(run.last_gen) {
            return;
        }
        let mut s = st.lock().unwrap();
        let run = &run.last;
        // A partial numerator or denominator would give a misleading rate. Keep a group unknown once
        // any completed pass omits one of its counters. Older engines report file reads against
        // lookups alone: don't mix the two denominators.
        if s.pass_counts.counted && (s.pass_counts.offloaded.is_none() != run.offloaded.is_none()) {
            s.pass_counts.file_reads = None;
        }
        // (drafts_offered, drafts_accepted)
        let complete = s.pass_counts.known(s.pass_counts.drafts_offered)
            && s.pass_counts.known(s.pass_counts.drafts_accepted)
            && run.drafts_offered.is_some()
            && run.drafts_accepted.is_some();
        if complete {
            let offered = s.pass_counts.current(s.pass_counts.drafts_offered) + run.drafts_offered.unwrap();
            let accepted = s.pass_counts.current(s.pass_counts.drafts_accepted) + run.drafts_accepted.unwrap();
            s.pass_counts.drafts_offered = Some(offered);
            s.pass_counts.drafts_accepted = Some(accepted);
        } else {
            s.pass_counts.drafts_offered = None;
            s.pass_counts.drafts_accepted = None;
        }
        // (hits, lookups)
        let complete =
            s.pass_counts.known(s.pass_counts.hits) && s.pass_counts.known(s.pass_counts.lookups) && run.hits.is_some() && run.lookups.is_some();
        if complete {
            let hits = s.pass_counts.current(s.pass_counts.hits) + run.hits.unwrap();
            let lookups = s.pass_counts.current(s.pass_counts.lookups) + run.lookups.unwrap();
            s.pass_counts.hits = Some(hits);
            s.pass_counts.lookups = Some(lookups);
        } else {
            s.pass_counts.hits = None;
            s.pass_counts.lookups = None;
        }
        // (offloaded,)
        let complete = s.pass_counts.known(s.pass_counts.offloaded) && run.offloaded.is_some();
        s.pass_counts.offloaded = if complete {
            Some(s.pass_counts.current(s.pass_counts.offloaded) + run.offloaded.unwrap())
        } else {
            None
        };
        // (file_reads,)
        let complete = s.pass_counts.known(s.pass_counts.file_reads) && run.file_reads.is_some();
        s.pass_counts.file_reads = if complete {
            Some(s.pass_counts.current(s.pass_counts.file_reads) + run.file_reads.unwrap())
        } else {
            None
        };
        s.pass_counts.counted = true;
        // The pass's windows as the engine counted them over all its runs (solo and slot).
        if run.windows.unwrap_or(0) != 0 {
            s.windows = Some(s.windows.unwrap_or(0) + run.windows.unwrap());
            s.window_tokens = Some(s.window_tokens.unwrap_or(0) + pass_tokens);
        }
        // A request that took several passes decoded in all of them: its rate is every pass's tokens
        // over every pass's time, not the last pass's.
        if run.decode_ms.is_some() {
            s.decode_ms = Some(s.decode_ms.unwrap_or(0.0) + run.decode_ms.unwrap());
            s.decoded = Some(s.decoded.unwrap_or(0) + run.generated.unwrap_or(0));
            s.passes = Some(s.passes.unwrap_or(0) + 1);
        }
    }

    /// Python's `_settle_request`: settle status and history under the fifo, before the next request
    /// sets its own; the request's timings (`None` when no DONE line arrived). `cut_thinking`: the cap
    /// ended the reply inside the thinking. `raw_ids`: the generated ids to print (`--debug`).
    #[allow(clippy::too_many_arguments)]
    pub fn settle_request(
        &mut self,
        st: &Arc<Mutex<RequestStatus>>,
        par: bool,
        path: &str,
        ids: &[u32],
        n: i64,
        finish: &str,
        cancel_set: bool,
        before_gen: Option<u64>,
        reused0: Option<i64>,
        prompt_ms0: Option<f64>,
        arrived: f64,
        admitted: Option<f64>,
        kv_refused: Option<&str>,
        cut_thinking: bool,
        raw_ids: Option<&[u32]>,
    ) -> Option<Timings> {
        self.settle_request_n(
            st,
            par,
            path,
            ids.len() as i64,
            n,
            finish,
            cancel_set,
            before_gen,
            reused0,
            prompt_ms0,
            arrived,
            admitted,
            kv_refused,
            cut_thinking,
            raw_ids,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn settle_request_n(
        &mut self,
        st: &Arc<Mutex<RequestStatus>>,
        par: bool,
        path: &str,
        prompt_tokens: i64,
        n: i64,
        finish: &str,
        cancel_set: bool,
        before_gen: Option<u64>,
        reused0: Option<i64>,
        prompt_ms0: Option<f64>,
        arrived: f64,
        admitted: Option<f64>,
        kv_refused: Option<&str>,
        cut_thinking: bool,
        raw_ids: Option<&[u32]>,
    ) -> Option<Timings> {
        let lock = self.status_lock.clone();
        let _guard = lock.lock().unwrap();
        let key = Arc::as_ptr(st) as usize;
        self.slot_requests.retain(|(k, _)| *k != key);
        let mut timings = None;
        let busy = {
            let s = st.lock().unwrap();
            s.busy
        };
        if busy {
            // Only a new DONE populates pass_counts. Leave the engine's own last pass intact.
            let mut last = RunStats::default();
            let (counted, passes, st_decode_ms, st_decoded) = {
                let s = st.lock().unwrap();
                (s.pass_counts.counted, s.passes.unwrap_or(0), s.decode_ms, s.decoded)
            };
            if counted {
                if let Some(fresh) = self.engine.last() {
                    last = fresh.last;
                }
                let s = st.lock().unwrap();
                last.drafts_offered = s.pass_counts.drafts_offered;
                last.drafts_accepted = s.pass_counts.drafts_accepted;
                last.hits = s.pass_counts.hits;
                last.lookups = s.pass_counts.lookups;
                last.offloaded = s.pass_counts.offloaded;
                last.file_reads = s.pass_counts.file_reads;
            }
            // A request that took several passes decoded in all of them.
            if passes > 1 && last.decode_ms.is_some() {
                last.decode_ms = st_decode_ms;
                last.generated = st_decoded;
            }
            timings = self.finish_request(
                st,
                path,
                prompt_tokens,
                n,
                finish,
                cancel_set,
                last,
                before_gen,
                reused0,
                prompt_ms0,
                arrived,
                admitted,
                kv_refused,
            );
            if cut_thinking {
                println!(
                    "[server] warning: max tokens reached while thinking, no answer \
                     (set reasoning_budget_tokens, or start with --reasoning-budget-tokens)"
                );
            }
            if let Some(raw) = raw_ids {
                if !raw.is_empty() {
                    let decoded = self.tok.decode_all(raw);
                    println!("[server] raw: {decoded:?}");
                }
            }
        }
        {
            let mut s = st.lock().unwrap();
            s.busy = false;
            s.tail.clear(); // drop the tail once done
            s.tool = None;
        }
        if par {
            self.live_reqs.retain(|e| !Arc::ptr_eq(&e.status, st));
            match self.live_reqs.last() {
                // The newest request still running: the service's status mirrors it.
                Some(newest) => {
                    let queued = {
                        let src = newest.status.lock().unwrap();
                        let mut dst = self.status.lock().unwrap();
                        let queued = dst.queued;
                        *dst = src.clone();
                        dst.queued = queued;
                        queued
                    };
                    let _ = queued;
                }
                None => {
                    let mut dst = self.status.lock().unwrap();
                    dst.busy = false;
                    dst.tail.clear();
                    dst.tool = None;
                }
            }
        }
        timings
    }

    /// Python's `_finish_request`: settle a finished request before the next one sets its status.
    /// Call with `status_lock` held (the caller holds it). `admitted`: when the engine began reading
    /// its prompt (`None`: it never did); `kv_refused`: "admit" or "grow" when the KV pool had no
    /// room. An "admit" refusal never read its prompt, so it has no queue time. `before_gen`: the
    /// engine `last`'s generation before the request (Python's `before`; a differing generation means
    /// a DONE line arrived for this request).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish_request(
        &mut self,
        st: &Arc<Mutex<RequestStatus>>,
        path: &str,
        prompt_tokens: i64,
        n: i64,
        finish: &str,
        cancel_set: bool,
        mut last: RunStats,
        before_gen: Option<u64>,
        reused0: Option<i64>,
        prompt_ms0: Option<f64>,
        arrived: f64,
        admitted: Option<f64>,
        kv_refused: Option<&str>,
    ) -> Option<Timings> {
        // The first run's reuse and read time, when the engine reported them.
        if reused0.is_some() && last.reused.is_some() {
            last.reused = reused0;
            if let Some(p) = prompt_ms0 {
                last.prompt_ms = Some(p);
            }
        }
        let (started, first_token, slot_before) = {
            let s = st.lock().unwrap();
            (s.started, s.first_token, s.slot)
        };
        let hit_rate = match last.lookups {
            Some(l) if l != 0 => Some(py_round(last.hits.unwrap_or(0) as f64 / l as f64, 3)),
            _ => None,
        };
        // experts read over PCIe or computed elsewhere are not in the hit rate's lookups
        let routed = match last.lookups {
            Some(l) => l + last.offloaded.unwrap_or(0),
            None => 0,
        };
        let pcie_share = match (last.offloaded, routed) {
            (Some(off), r) if r != 0 => Some(py_round(off as f64 / r as f64, 3)),
            _ => None,
        };
        let ssd_share = match (last.file_reads, routed) {
            (Some(fr), r) if fr != 0 && r != 0 => Some(py_round(fr as f64 / r as f64, 3)),
            _ => None,
        };
        let seen = prompt_tokens_seen(prompt_tokens, &last);
        // The request's accounting. Python accounts against `self.accounting` (a replica shares the
        // primary's counters); that indirection lands with the router port, so a service accounts
        // against itself until then.
        self.requests_done += 1;
        add_total_int(&mut self.totals, "prompt", seen);
        add_total_int(&mut self.totals, "reused", last.reused.unwrap_or(0));
        add_total_int(&mut self.totals, "written", n);
        add_total_f64(&mut self.totals, "prompt_ms", last.prompt_ms.unwrap_or(0.0));
        add_total_f64(&mut self.totals, "decode_ms", last.decode_ms.unwrap_or(0.0));
        if let Some(shared) = self.pool_accounting.as_ref().map(Arc::clone) {
            let mut acc = shared.lock().unwrap_or_else(|e| e.into_inner());
            acc.requests_done += 1;
            add_total_int(&mut acc.totals, "prompt", seen);
            add_total_int(&mut acc.totals, "reused", last.reused.unwrap_or(0));
            add_total_int(&mut acc.totals, "written", n);
            add_total_f64(&mut acc.totals, "prompt_ms", last.prompt_ms.unwrap_or(0.0));
            add_total_f64(&mut acc.totals, "decode_ms", last.decode_ms.unwrap_or(0.0));
            self.requests_done = acc.requests_done;
            self.totals = acc.totals.clone();
            if let Some(path) = acc.totals_path.clone() {
                if !acc.totals_broken {
                    let mut snap = acc.totals.clone();
                    snap.insert("since".into(), serde_json::json!(acc.totals_since as i64));
                    snap.insert("requests".into(), serde_json::json!(acc.requests_done));
                    crate::totals::totals_with_cost(
                        &mut snap,
                        acc.cost_input_per_million,
                        acc.cost_output_per_million,
                        acc.cost_cache_write_per_million,
                        acc.cost_cache_hit_per_million,
                    );
                    snap.insert(
                        "cost_cache_write_per_million".into(),
                        acc.cost_cache_write_per_million.map_or(Value::Null, |v| serde_json::json!(v)),
                    );
                    snap.insert(
                        "cost_cache_hit_per_million".into(),
                        acc.cost_cache_hit_per_million.map_or(Value::Null, |v| serde_json::json!(v)),
                    );
                    match crate::totals::totals_write_file(&path, &snap) {
                        Ok(()) => acc.totals_warned = false,
                        Err(e) => {
                            acc.totals_broken = e.kind() != std::io::ErrorKind::PermissionDenied;
                            if acc.totals_broken || !acc.totals_warned {
                                acc.totals_warned = true;
                                println!("[server] warning: could not write totals to {}: {e}", path.display());
                            }
                        }
                    }
                }
            }
        } else {
            self.save_totals();
        }
        if let Some(slot) = slot_before {
            self.slot_last.insert(
                slot,
                SlotLast { ctx: seen + n, offered: last.drafts_offered, accepted: last.drafts_accepted, at: now() },
            );
        }
        // Python's `ft - st["started"] if ft and st.get("started")`: a zero first-token time or a zero
        // start reads as absent.
        let ttft = match (first_token, started) {
            (Some(ft), s) if ft != 0.0 && s != 0.0 => Some(ft - s),
            _ => None,
        };
        let now_done = now();
        let queue_s = match admitted {
            Some(adm) if kv_refused != Some("admit") => Some(adm - arrived),
            _ => None,
        };
        self.prom.record(Record {
            finish: Some(finish),
            ttft_s: first_token.filter(|ft| *ft != 0.0).map(|ft| ft - arrived),
            duration_s: Some(now_done - arrived),
            decode_ms: last.decode_ms,
            output_tokens: n,
            drafts_offered: last.drafts_offered,
            drafts_accepted: last.drafts_accepted,
            queue_s,
            kv_refused,
        });
        let (windows, window_tokens) = {
            let s = st.lock().unwrap();
            (s.windows.unwrap_or(0), s.window_tokens.unwrap_or(0))
        };
        let dl = if windows != 0 { Some(window_tokens as f64 / windows as f64) } else { None };
        let slot = self.slot_of(st);
        let decode_tok_s = match (n, last.generated, last.decode_ms) {
            (nn, Some(g), Some(d)) if nn != 0 && g != 0 && d != 0.0 => Some(py_round(g as f64 / (d / 1000.0), 1)),
            _ => None,
        };
        let row = HistoryRow {
            gpu: self.pool_gpu,
            id: format!("r_{:04}", self.requests_done),
            path: path.to_string(),
            slot,
            time: started,
            duration_s: py_round(now_done - started, 1),
            finish: finish.to_string(),
            prompt_tokens: seen,
            reused: last.reused,
            output_tokens: n,
            prompt_ms: last.prompt_ms,
            decode_tok_s,
            hit_rate,
            pcie_share,
            ssd_share,
            drafts_offered: last.drafts_offered,
            drafts_accepted: last.drafts_accepted,
            ttft_s: ttft.map(|t| py_round(t, 2)),
            draft_len: dl.map(|d| py_round(d, 2)),
        };
        self.history.push_back(row.clone());
        if self.history.len() > HISTORY_MAX {
            self.history.pop_front();
        }
        // A best belongs to the engine that made it: a restarted engine starts its own.
        let gen = self.engine.gen().unwrap_or(self.best.best_gen);
        let best_row = row.to_best_row();
        self.best.note_best(gen, &best_row);
        let mut timings = None;
        // A DONE line arrived for this request: a fresh `last` the request's own generation replaced.
        if let Some(fresh) = self.engine.last() {
            if before_gen != Some(fresh.last_gen) {
                timings = request_timings(seen, n, &last, windows, window_tokens);
                self.last_timings = match &timings {
                    Some(t) => Some((t.clone(), now() as i64)),
                    None => None,
                };
            }
        }
        if let Some(shared) = &self.pool_accounting {
            let mut acc = shared.lock().unwrap_or_else(|e| e.into_inner());
            acc.history.push_back(row);
            if acc.history.len() > HISTORY_MAX {
                acc.history.pop_front();
            }
            acc.best.note_best(gen, &best_row);
            if let Some(lt) = &self.last_timings {
                acc.last_timings = Some(lt.clone());
            }
        }
        self.last_request_at = Some(now());
        let rate = match first_token {
            Some(ft) if ft != 0.0 => n as f64 / (now() - ft).max(1e-6),
            _ => 0.0,
        };
        println!(
            "{}",
            done_line(
                slot,
                seen,
                n,
                finish,
                cancel_set,
                timings.as_ref(),
                ttft,
                rate,
                dl,
                hit_rate,
                pcie_share,
                ssd_share
            )
        );
        timings
    }

    /// Python's `_slot_of`: the slot a running request holds, as the slot table shows it (the lowest
    /// free one, kept to its end). Call with `status_lock` held.
    pub(crate) fn slot_of(&mut self, st: &Arc<Mutex<RequestStatus>>) -> Option<usize> {
        let total = (self.engine.batch() as usize).max(1);
        let key = Arc::as_ptr(st) as usize;
        let cur = {
            let s = st.lock().unwrap();
            s.slot
        };
        if cur.is_none() || cur.unwrap() >= total {
            // The slots the request's siblings hold.
            let taken: HashSet<usize> = self
                .live_reqs
                .iter()
                .filter(|e| (Arc::as_ptr(&e.status) as usize) != key)
                .filter_map(|e| {
                    let s = e.status.lock().unwrap();
                    s.slot.filter(|sl| *sl < total)
                })
                .collect();
            let free = (0..total).find(|i| !taken.contains(i));
            let mut s = st.lock().unwrap();
            s.slot = free;
            free
        } else {
            cur
        }
    }
}
