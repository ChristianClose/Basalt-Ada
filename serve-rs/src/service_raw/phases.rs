#[allow(unused_imports)]
use super::*;

impl<T: ControlSource + DetokSource + CoreTokenizer> ServiceCore<T> {
    /// The raw-completion path (`/v1/completions`, `/api/v1/generate`): `text` is the model's prompt
    /// as sent — no template, no thinking, no tool parsing; what the model writes is what the client
    /// gets. Emits [`RawItem::Piece`] per decoded piece, [`RawItem::Ping`] as heartbeat, and
    /// [`RawItem::Done`] last. `ids` may be a [`PromptText`](crate::prompt::PromptText) (the engine
    /// tokenizes) or token ids. The server's sampling defaults fill the fields the request leaves
    /// out, as on the chat path.
    ///
    /// The run is phased so its caller can release the core's mutex across the two blocking
    /// phases — the turn wait and the engine generation (hang suspect 2's fix): the setup, the
    /// admission and the settle take the lock for themselves; this bare-core form runs the phases
    /// back to back, exactly as the monolithic `run_raw` they replaced did.
    /// [`crate::service_unit`'s `RouterUnit::run_raw`] drives the same phases with the lock
    /// released between them.
    pub fn run_raw(
        &mut self,
        req: RawRequest,
        emit: &mut dyn FnMut(RawItem) -> ServiceFlow,
    ) -> Result<(), SoloFailure> {
        let mut run = self.run_raw_begin(req)?;
        // ── The turn wait (service_raw.py:53-91): the VRAM gate then the FIFO. The unqueue of the
        // Cancelled/Closed paths goes through the closure below, exactly as `self.unqueue` did. ──
        let turn = run.wait_turn_shared(&mut |key: usize| self.unqueue(key));
        match turn {
            TurnWait::Acquired(guard) => run.adopt_turn(guard),
            TurnWait::Cancelled => {
                // Cancelled while queued: a minimal cancel-done, no settle (service_raw.py:60-66).
                let _ = emit(RawItem::Done(run.cancelled_done()));
                // The outer `finally` (service_raw.py:251-253) unlinks on every exit path.
                run.unlink_emb();
                return Ok(());
            }
            TurnWait::Closed => {
                // The consumer closed us at a ping: unqueued, the request ends (GeneratorExit).
                // The outer `finally` (service_raw.py:251-253) still unlinks the embeddings file.
                run.unlink_emb();
                return Ok(());
            }
        }
        // ── The request body (the `with turn:` / `try:` block, service_raw.py:92-250) ────────────
        self.run_raw_admit(&mut run);
        let gen = run.generate(emit);
        let settle = self.run_raw_settle(&mut run, gen);
        // The consumer left: wind down without emitting Done (service_raw.py:226-228).
        if settle.disconnected {
            return Ok(());
        }
        if let Some(e) = settle.body_err {
            return Err(e);
        }
        run.emit_tail(emit);
        Ok(())
    }

    /// The raw run's setup phase — the sampling defaults, the per-request state and the queue
    /// bookkeeping (service_raw.py:30-51) — under the caller's lock. Returns the owned
    /// [`RawRun`] the lock-free phases and the settle run on. The stop-strings parse is the one
    /// early error return, and it lands before anything is registered, so an `Err` leaves no
    /// queue entry behind.
    pub fn run_raw_begin<'a>(
        &mut self,
        req: RawRequest<'a>,
    ) -> Result<RawRun<'a, T>, SoloFailure> {
        let RawRequest {
            mut ids,
            max_new,
            sampling,
            cancel,
            session,
            live,
            pin_session,
        } = req;

        // `sampling = self.with_defaults(sampling)` (service_raw.py:30).
        let sampling = self.with_defaults(sampling);
        let par = self.engine.batch() != 0;

        // `st = {} if par else self.status` + `rate = deque(...) if par else self.rate` (31-33).
        let engine: Arc<dyn EngineFacts> = Arc::clone(&self.engine);
        let st: Arc<Mutex<RequestStatus>> = if par {
            Arc::new(Mutex::new(RequestStatus::default()))
        } else {
            Arc::clone(&self.status)
        };
        let rate: Arc<Mutex<VecDeque<(f64, i64)>>> = if par {
            Arc::new(Mutex::new(VecDeque::new()))
        } else {
            Arc::clone(&self.rate)
        };
        let wait_key = WaitKey::new();

        // `detok, n, finish = Detokenizer(self.tok), 0, "length"` (36) — the raw path's Detokenizer
        // carries no marks.
        let detok = Detokenizer::new(self.tok.clone(), HashMap::new());
        let n: i64 = 0;
        let finish = "length".to_string();

        // `stop_list = stop_strings(sampling)` + `stops = StopMatcher(stop_list) if stop_list` (37-38).
        let stop_list = stop_strings(if sampling.is_null() { None } else { Some(&sampling) })
            .map_err(|e| SoloFailure::Request(RequestError::Client(e)))?;
        let stops = if stop_list.is_empty() {
            None
        } else {
            Some(StopMatcher::new(&stop_list))
        };

        // `timings, before, reused0, prompt_ms0 = None, None, None, None` (39).
        let timings: Option<Timings> = None;
        let reused0: Option<i64> = None;
        let prompt_ms0: Option<f64> = None;

        // `engine_last0 = getattr(self.engine, "last", None)` + `counted_last = engine_last0` (40-41).
        // The raw path is single-pass, so Python's `counted_last` is only ever compared against
        // `engine_last0` here — its per-pass rebind never happens.
        let engine_last0 = engine.last();
        let engine_last0_gen = engine_last0.as_ref().map(|r| r.last_gen).unwrap_or(u64::MAX);

        // `path = ... or "/v1/completions"` + `arrived = ... or time.time()` (42-43).
        let path = self
            .request_ctx
            .path
            .clone()
            .unwrap_or_else(|| "/v1/completions".to_string());
        let arrived = self.request_ctx.arrived.unwrap_or_else(crate::service_core::now);

        // `stamps, takes_stamps = {}, "stamps" in params` (45) — the port always hands stamps over.
        let stamps: HashMap<String, f64> = HashMap::new();
        let kv_refused: Option<&'static str> = None;

        // `emb = getattr(self.embeddings, "path", None)` (47).
        let emb: Option<String> = self.embeddings.borrow().clone();

        // Queue bookkeeping: `self.status["queued"] += 1` + the `waiting` entry (48-51).
        let len_ids = ids.len();
        {
            let mut status = self.status.lock().unwrap();
            status.queued += 1;
        }
        self.waiting.insert(
            wait_key.id(),
            WaitingRow {
                api: "completions".to_string(),
                model: self.model.clone(),
                prompt_tokens: len_ids,
                started: crate::service_core::now(),
                live: live.clone(),
            },
        );

        // The stop-id set, captured once (Python reads `self.stop_ids` per token).
        let stop_ids = self.stop_ids();

        Ok(RawRun {
            ids,
            max_new,
            sampling,
            cancel: Arc::clone(cancel),
            session: session.map(|s| s.to_string()),
            live,
            pin_session,
            par,
            engine,
            st,
            rate,
            fifo: Arc::clone(&self.fifo),
            vram_cv: Arc::clone(&self.vram_cv),
            stopping: Arc::clone(&self.stopping),
            wait_key,
            len_ids,
            path,
            arrived,
            emb,
            engine_last0_gen,
            stop_ids,
            stamps,
            kv_refused,
            timings,
            reused0,
            prompt_ms0,
            body_err: None,
            before: None,
            pass_last0: None,
            cap: 0,
            turn: None,
            detok,
            n,
            finish,
            stops,
        })
    }

    /// The raw run's admission phase — the dequeue, `ensure_loaded` and the status registration
    /// (service_raw.py:94-117) — under the caller's lock: it writes the core's plain fields
    /// (`slot_requests`, `live_reqs`, `last_request_at`, the load state).
    pub fn run_raw_admit(&mut self, run: &mut RawRun<'_, T>) {
        // The dequeue + `ensure_loaded` + the status registration (service_raw.py:94-109). `run_raw`
        // registers inline — not through `start_request` — because its `api` is `"completions"` and
        // its `model` is the service's own, neither of which `start_request` derives.
        self.unqueue(run.wait_key.key());
        match self.ensure_loaded() {
            Ok(()) => {}
            Err(e) => {
                run.body_err = Some(server_to_solo(e));
            }
        }
        if run.body_err.is_none() {
            let key = Arc::as_ptr(&run.st) as usize;
            let started = crate::service_core::now();
            let path_ref: &str = &run.path;
            {
                let lock = self.status_lock.lock().unwrap();
                let _guard = &lock;
                self.slot_requests.push((key, run.live.clone()));
                {
                    let mut s = run.st.lock().unwrap();
                    s.busy = true;
                    s.phase = "reading the prompt".to_string();
                    s.prompt_tokens = run.len_ids;
                    s.generated = 0;
                    s.started = started;
                    s.first_token = None;
                    s.tool = None;
                    s.tail.clear();
                    s.path = path_ref.to_string();
                    s.max_tokens = run.max_new;
                    s.slot = None;
                    s.reused = None;
                    s.thread = crate::service_finish::thread_id();
                    s.api = "completions".to_string();
                    s.model = self.model.clone();
                }
                if run.par {
                    self.live_reqs.push(LiveEntry {
                        status: Arc::clone(&run.st),
                        rate: Arc::clone(&run.rate),
                    });
                    let queued = {
                        let src = run.st.lock().unwrap();
                        let mut dst = self.status.lock().unwrap();
                        let queued = dst.queued;
                        *dst = src.clone();
                        // The request's status carries no `queued`; the service's counter survives.
                        dst.queued = queued;
                        queued
                    };
                    let _ = queued;
                }
                self.last_request_at = Some(started);
                run.rate.lock().unwrap().clear();
            }
        }

        // `if not takes_stamps: stamps["admitted"] = st["started"]` (110-111) — the staged port
        // always hands `stamps` over; self-heal `admitted` for an engine that leaves it empty.
        if run.stamps.is_empty() {
            if let Some(started) = run.st.lock().unwrap().first_token {
                let _ = started;
            }
            run.stamps.insert(
                "admitted".to_string(),
                run.st.lock().unwrap().started,
            );
        }

        // `before = getattr(self.engine, "last", None)` (115) + `live.state = "prompt"` (116-117).
        run.before = run.engine.last();
        if let Some(l) = &run.live {
            l.set_state(LiveState::Prompt);
        }
    }

    /// The raw run's settle phase — the engine-failure family, the post-pass and the `finally:`
    /// blocks (service_raw.py:172-250) — under the caller's lock: the settle writes the core's
    /// plain fields (`slot_requests`, `live_reqs`, the books). The turn is given back at the end,
    /// after the settle has mirrored into the shared status, so the next request's registration
    /// lands after this one's.
    pub fn run_raw_settle(
        &mut self,
        run: &mut RawRun<'_, T>,
        gen: RawGenOutcome,
    ) -> RawSettleOutcome {
        let disconnected = gen.disconnected;
        let mut body_err = run.body_err.take();
        let mut kv_refused = run.kv_refused;
        let mut reused0 = run.reused0;
        let mut prompt_ms0 = run.prompt_ms0;

        // ── The engine failure family + the post-pass (service_raw.py:172-224) ──────────────────
        if disconnected {
            // GeneratorExit out of a yield: the reply ended mid-stream (service_raw.py:182-184).
            run.finish = "disconnect".to_string();
        } else if let Err(e) = gen.result {
            run.finish = "error".to_string();
            match e {
                SoloFailure::Died(msg) => {
                    self.say_died(&ServerFailure::EngineDied(msg.clone()));
                    body_err = Some(SoloFailure::Died(msg));
                }
                SoloFailure::Silent(msg) => {
                    self.say_died(&ServerFailure::EngineSilent(msg.clone()));
                    body_err = Some(SoloFailure::Silent(msg));
                }
                SoloFailure::Request(req_err) => {
                    if let RequestError::KvRoom(_) = &req_err {
                        kv_refused = Some("admit");
                    }
                    println!("[server] error: engine reported {}", req_err.message());
                    body_err = Some(SoloFailure::Request(req_err));
                }
            }
        } else {
            let drained = gen.drained || (!gen.broke && gen.result.is_ok());
            let run_last = run.engine.last();

            // `_, _, hit_cap = pass_effective(...)` (service_raw.py:199-201). `rest_of_ctx` and
            // `live` take Python's defaults (`False`); the raw path passes neither.
            let fresh_last = fresh_last_for(run.pass_last0.as_ref(), run_last.as_ref());
            let pp: ProgressState = run.engine.prompt_progress().unwrap_or_default();
            let ctx_now = (run.engine.max_context() as i64).max(run.engine.known_ctx() as i64);
            let (_, _, hit_cap) = pass_effective(
                fresh_last.as_ref(),
                &pp,
                ctx_now,
                run.cap,
                run.max_new,
                run.n,
                gen.seg_len,
                false,
                drained,
                false,
            );

            // The window bookkeeping (service_raw.py:202-207).
            {
                let mut s = run.st.lock().unwrap();
                s.run_windows = 0;
                s.run_tokens = 0;
                if let Some(rl) = run_last.as_ref() {
                    if rl.last_gen != run.engine_last0_gen {
                        if let Some(w) = rl.last.windows {
                            s.windows = Some(s.windows.unwrap_or(0) + w);
                            s.window_tokens = Some(s.window_tokens.unwrap_or(0) + run.n);
                        }
                    }
                }
            }

            // The engine ended the request itself (service_raw.py:208-215).
            let mut engine_end = false;
            if let Some(rl) = run_last.as_ref() {
                if rl.last_gen != run.engine_last0_gen {
                    let fin = rl.last.finish.as_deref().unwrap_or("");
                    if fin == "error" || fin == "room" {
                        run.finish = "error".to_string();
                        if fin == "room" {
                            kv_refused = Some("grow");
                        }
                        let err = if fin == "room" {
                            crate::service_core::KV_GROW_ERR.to_string()
                        } else {
                            "the engine ended the request itself (the grammar allowed no token?)"
                                .to_string()
                        };
                        println!("[server] error: engine reported {err}");
                        body_err = Some(SoloFailure::Request(RequestError::Engine(err)));
                        engine_end = true;
                    }
                }
            }

            if !engine_end {
                // The prefix reuse, once the engine reports it (service_raw.py:216-219).
                if reused0.is_none() {
                    if let Some(rl) = run_last.as_ref() {
                        if rl.last_gen != run.engine_last0_gen {
                            if let Some(reused) = rl.last.reused {
                                reused0 = Some(reused.min(run.len_ids));
                                prompt_ms0 = rl.last.prompt_ms;
                            }
                        }
                    }
                }
                // The cancel / stopping check (service_raw.py:220-224).
                if run.cancel.is_set() {
                    run.finish = "cancel".to_string();
                } else if run.finish == "length"
                    && !hit_cap
                    && run.stopping.load(std::sync::atomic::Ordering::Relaxed)
                {
                    run.finish = "error".to_string();
                    body_err = Some(SoloFailure::Died("the server is stopping".to_string()));
                }
            }
        }

        // ── The `finally:` (service_raw.py:229-250): `live.state = "finished"` + the settle. ─────
        if let Some(l) = &run.live {
            l.set_state(LiveState::Finished);
        }
        if body_err.is_none() {
            let ids_for_settle = current_prompt_ids(&mut run.ids, None);
            run.timings = self.settle_request(
                &run.st,
                run.par,
                &run.path,
                &ids_for_settle,
                run.n,
                &run.finish,
                run.cancel.is_set(),
                run.before.as_ref().map(|b| b.last_gen),
                reused0,
                prompt_ms0,
                run.arrived,
                run.stamps.get("admitted").copied(),
                kv_refused,
                false,
                None,
            );
        }

        // ── The outer `finally:` (service_raw.py:251-253): unlink the embeddings file. ───────────
        run.unlink_emb();
        self.waiting.remove(&run.wait_key.id());
        run.drop_turn();

        RawSettleOutcome {
            body_err,
            disconnected,
        }
    }
}/// Map an [`ServerFailure`] from `ensure_loaded` onto the `run` failure family: the engine-death
/// family stays, anything else is a request error. Mirrors `run`'s `server_to_solo`.
fn server_to_solo(e: ServerFailure) -> SoloFailure {
    match e {
        ServerFailure::EngineDied(msg) => SoloFailure::Died(msg),
        ServerFailure::EngineSilent(msg) => SoloFailure::Silent(msg),
        other => SoloFailure::Request(RequestError::Engine(other.message().to_string())),
    }
}
// ---------------------------------------------------------------------------
// Tests — the run-level mirror of serve/tests/test_raw_api.py's behavioural core. The two raw
// test files drive the HTTP handler, so their status-code/sampler-mapping assertions land with
// p4-handler; what `run_raw` itself owes is mirrored here over a scripted engine, exactly as
// serve/tests/test_tool_markup_retry.py's `Retry` is mirrored in service_run.rs.
// ---------------------------------------------------------------------------
