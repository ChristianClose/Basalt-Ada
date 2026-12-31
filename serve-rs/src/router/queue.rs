#[allow(unused_imports)]
use super::*;

impl Router {
    /// Python's `Router(services, cache_mib, ram_floor_mib, ..., pools, max_loaded, max_queue,
    /// queue_timeout, pool_spread)`; `shared` and `registry` land with their own batches. The
    /// `ValueError` of a model cache under 1 MiB propagates as the `Err`.
    pub fn new(
        services: Vec<Arc<dyn RouterUnit>>,
        config: RouterConfig,
    ) -> Result<Arc<Self>, String> {
        Self::with_clock(services, config, None)
    }

    /// The constructor with the clock injected (Python's `Router.clock`, which the tests set).
    /// The router comes back as an `Arc` so the worker thread can hold an owned handle to it
    /// (Python's daemon thread holds the router itself).
    pub fn with_clock(
        services: Vec<Arc<dyn RouterUnit>>,
        config: RouterConfig,
        clock: Option<Arc<dyn Fn() -> f64 + Send + Sync>>,
    ) -> Result<Arc<Self>, String> {
        let clock: Arc<dyn Fn() -> f64 + Send + Sync> = match clock {
            Some(clock) => clock,
            None => Arc::new(wall_clock),
        };
        let cache = if config.cache_mib != 0 {
            Some(ModelCache::new(config.cache_mib)?)
        } else {
            None
        };
        let created = clock();
        let state = RouterState::new(services, &config, created);
        // `new_cyclic` hands the weak self-reference over before the `Arc` is finished; the
        // worker upgrades it to an owned `Arc` when it starts (Python's `_start_worker`).
        Ok(Arc::new_cyclic(|weak| Self {
            state: Mutex::new(state),
            cv: Condvar::new(),
            wake: watch::channel(0).0,
            clock,
            park: Mutex::new(Park { cache }),
            registry: Mutex::new(None),
            seams: Mutex::new(RouterSeams {
                ram_reader: Arc::new(|| crate::service_sleep::available_ram_mib().map(|mib| mib as i64)),
                register_wait_s: REGISTER_WAIT_S,
            }),
            self_ref: weak.clone(),
            worker: Mutex::new(None),
            worker_enabled: AtomicBool::new(true),
            telemetry: Mutex::new(None),
        }))
    }

    /// Attach the start-up registry (Python's constructor `registry`). `models` and
    /// `starting_frame` read it; without one the router lists its services as they are.
    pub fn attach_registry(&self, registry: Arc<Registry>) {
        *self.registry.lock().unwrap() = Some(registry);
    }

    /// The model cache of a router whose models came after its start (Python's `set_cache`).
    pub fn set_cache(&self, cache_mib: i64, ram_floor_mib: i64) -> Result<(), String> {
        let cache = if cache_mib != 0 {
            Some(ModelCache::new(cache_mib)?)
        } else {
            None
        };
        *self.park.lock().unwrap() = Park { cache };
        self.state.lock().unwrap().ram_floor_mib = ram_floor_mib;
        Ok(())
    }

    /// Whether this router carries a model cache (Python's `router.cache is not None`). The park
    /// guard (`start_guard`) only runs when one exists; the constructor's `cache_mib` and
    /// [`Self::set_cache`] are what create it.
    pub fn has_cache(&self) -> bool {
        self.park.lock().unwrap().cache.is_some()
    }

    /// The first model, shown while none is loaded; ServerStarting before one is registered
    /// (Python's `front`).
    pub fn front(&self) -> Result<Arc<dyn RouterUnit>, ServerFailure> {
        self.state
            .lock()
            .unwrap()
            .front
            .clone()
            .ok_or_else(|| ServerFailure::ServerStarting(self.starting_text()))
    }

    /// Whether more than one model is configured, services or slots alike (Python's `multi`).
    pub fn multi(&self) -> bool {
        let services = self.state.lock().unwrap().services.len();
        let slots = self
            .registry
            .lock()
            .unwrap()
            .as_ref()
            .map(|registry| registry.slots().len())
            .unwrap_or(0);
        services.max(slots) > 1
    }

    /// Whether models are still registering (Python's `registering`).
    pub fn registering(&self) -> bool {
        self.registry
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|registry| !registry.done())
    }

    /// What the start-up page says while a model is still registering (Python's
    /// `starting_text`).
    pub fn starting_text(&self) -> String {
        let status = self
            .registry
            .lock()
            .unwrap()
            .as_ref()
            .map(|registry| registry.status());
        let (checked, total) = match &status {
            Some(status) => (
                status.get("checked").and_then(Value::as_u64).unwrap_or(0),
                status.get("total").and_then(Value::as_u64).unwrap_or(0),
            ),
            None => (0, 0),
        };
        format!("the server is starting: {checked} of {total} models checked; try again shortly")
    }

    /// Register the model of slot `index`: from now on requests are served by it (Python's
    /// `add_service`). A router without a registry keeps its books only — the slot is the
    /// registry's to mark.
    pub fn add_service(
        &self,
        svc: Arc<dyn RouterUnit>,
        index: usize,
        replicas: Vec<Arc<dyn RouterUnit>>,
    ) {
        let registry = {
            let mut state = self.state.lock().unwrap();
            if !replicas.is_empty() {
                state.pools.insert(unit_key(&svc), replicas.clone());
                for replica in &replicas {
                    state.primary.insert(unit_key(replica), svc.clone());
                }
            }
            let replicas = state.replicas_for(&svc);
            state.engines.extend(replicas);
            state.services.push(svc.clone());
            if state.front.is_none() {
                state.front = Some(svc.clone());
            }
            // Python's `multi` reads the services AFTER the append, so the first registered model
            // of several is not made current.
            let slots = self
                .registry
                .lock()
                .unwrap()
                .as_ref()
                .map(|registry| registry.slots().len())
                .unwrap_or(0);
            let multi = state.services.len().max(slots) > 1;
            if !multi && !state.pools.contains_key(&unit_key(&svc)) {
                state.active.clear();
                state.active.push(svc.clone());
            }
            self.registry.lock().unwrap().clone()
        };
        if let Some(registry) = registry {
            registry.ready(
                index,
                Arc::new(RegisteredUnit {
                    names: svc.served_names(),
                    model: svc.model(),
                }),
            );
        }
    }

    /// Hold a request for `name` until that model is registered, at most `REGISTER_WAIT_S`:
    /// ServerStarting (a 503 with Retry-After) when it is not by then, ModelUnavailable when its
    /// checks failed (Python's `await_model`).
    pub fn await_model(&self, name: &str) -> Result<(), ServerFailure> {
        let registry = self.registry.lock().unwrap().clone();
        let Some(registry) = registry else {
            return Ok(());
        };
        if registry.done() && registry.slot_for(name).is_none() {
            return Ok(());
        }
        let register_wait_s = self.seams.lock().unwrap().register_wait_s;
        let (outcome, index) = registry.wait(name, register_wait_s);
        if outcome == FAILED {
            let slots = registry.slots();
            let slot = index.and_then(|index| slots.get(index));
            let (name, error) = match slot {
                Some(slot) => (slot.name.clone(), slot.error.clone().unwrap_or_else(|| "None".to_string())),
                None => (name.to_string(), "None".to_string()),
            };
            return Err(ServerFailure::ModelUnavailable(format!(
                "{name} did not start: {error}"
            )));
        }
        if outcome == STARTING {
            return Err(ServerFailure::ServerStarting(self.starting_text()));
        }
        Ok(())
    }

    /// The service answering to `name`: a listed name or a model file's name. A request that names
    /// no model goes to the only one configured; with several configured it names nothing and the
    /// request is the caller's 404 (Python's `service_for`).
    pub fn service_for(&self, name: Option<&str>) -> Result<Option<Arc<dyn RouterUnit>>, ServerFailure> {
        match name {
            None => {
                if self.multi() {
                    Ok(None)
                } else {
                    self.front().map(Some)
                }
            }
            Some(name) => {
                let services = self.state.lock().unwrap().services.clone();
                Ok(services
                    .iter()
                    .find(|svc| svc.served_names().iter().any(|served| served == name))
                    .cloned())
            }
        }
    }

    /// Take a turn for a model. Select the generation replica when the turn is granted.
    /// (Python's `join`.)
    pub fn join(&self, svc: &Arc<dyn RouterUnit>, opts: &JoinOpts) -> Arc<Turn> {
        // Python computes the session key before taking the lock; an empty session is none.
        let pooled = self.state.lock().unwrap().pools.contains_key(&unit_key(svc));
        let key = match opts.session.filter(|session| !session.is_empty()) {
            Some(session) if pooled => Some(session_key(session)),
            _ => None,
        };
        let mut turn = Turn::new(
            svc.clone(),
            true,
            opts.generation,
            key,
            opts.prefix,
            opts.forced,
            Some((self.clock)()),
        );
        if let Some(request_id) = opts.request_id {
            // Python assigns after construction; `Arc` has no `DerefMut` in this toolchain, so
            // the unique borrow is taken before the turn reaches the queue or the grant.
            Arc::get_mut(&mut turn)
                .expect("the turn is not shared before it is queued or granted")
                .request_id = Some(request_id.to_string());
        }
        let mut state = self.state.lock().unwrap();
        if state.stopping {
            fail_turn(&turn, ServerFailure::EngineDied("the server is stopping".into()));
        } else if state.paused {
            fail_turn(
                &turn,
                ServerFailure::ServerPaused(
                    "the server is paused; POST /wake to serve requests again".into(),
                ),
            );
        } else if !state.slept.is_empty() || state.sleep_control {
            fail_turn(
                &turn,
                ServerFailure::GpuBusy("GPU control is held; POST /wake before using the model".into()),
            );
        } else if !state.held_back(svc)
            && !state.queue.iter().any(|t| unit_eq(&t.svc, svc))
            && state.has_slot(&turn)
        {
            state.grant(&turn);
        } else if state.max_queue > 0 && state.queue.iter().filter(|t| t.holds).count() >= state.max_queue {
            state.refused.full += 1;
            fail_turn(
                &turn,
                ServerFailure::QueueFull(format!(
                    "{} requests are waiting already (max-queue); try again shortly",
                    state.max_queue
                )),
            );
            println!(
                "{}",
                tagged(
                    "queue",
                    &format!(
                        "full: {} refused, {} waiting (max-queue)",
                        svc.model(),
                        state.max_queue
                    ),
                )
            );
        } else {
            state.queue.push_back(turn.clone());
            self.start_worker();
            self.notify();
        }
        turn
    }

    /// Load `svc` through the queue, with no request behind it. (Python's `preload`.)
    pub fn preload(&self, svc: &Arc<dyn RouterUnit>) -> Result<(), ServerFailure> {
        let mut state = self.state.lock().unwrap();
        if state.paused {
            return Err(ServerFailure::ServerPaused(
                "the server is paused; POST /wake before loading a model".into(),
            ));
        }
        if !state.slept.is_empty() || state.sleep_control {
            return Err(ServerFailure::GpuBusy(
                "GPU control is held; POST /wake before loading a model".into(),
            ));
        }
        state.queue.push_back(Turn::new(svc.clone(), false, false, None, "", false, None));
        self.start_worker();
        self.notify();
        Ok(())
    }

    /// Whether `turn` is granted after up to `timeout` seconds; raises the load's error when it
    /// failed. (Python's `wait`.) The timeout is a wall-clock wait, as Python's condition
    /// variable's is, not the router's clock.
    pub fn wait(&self, turn: &Arc<Turn>, timeout_s: Option<f64>) -> Result<bool, ServerFailure> {
        let mut state = self.state.lock().unwrap();
        let deadline = timeout_s
            .filter(|timeout| timeout.is_finite())
            .map(|timeout| Instant::now() + Duration::from_secs_f64(timeout.max(0.0)));
        loop {
            if turn.live.lock().unwrap().state != TurnState::Waiting {
                break;
            }
            match deadline {
                None => {
                    state = self.cv.wait(state).unwrap();
                }
                Some(deadline) => {
                    let now = Instant::now();
                    if now >= deadline {
                        break;
                    }
                    let (guard, result) = self.cv.wait_timeout(state, deadline - now).unwrap();
                    state = guard;
                    if result.timed_out() {
                        break;
                    }
                }
            }
        }
        let live = turn.live.lock().unwrap();
        match live.state {
            TurnState::Failed => Err(live
                .error
                .clone()
                .unwrap_or_else(|| ServerFailure::EngineDied("the turn failed".into()))),
            other => Ok(other == TurnState::Granted),
        }
    }

    /// Wakes both kinds of queue waiter at once: the condvar for the synchronous [`wait`] (the
    /// control routes and kobold) and the watch for the async [`wait_async`] (the chat handlers).
    /// Every site that wakes a waiter goes through here, or one kind of waiter sleeps past the
    /// change it needs to see. (Handoff 5.2 option 2.)
    pub(super) fn notify(&self) {
        self.cv.notify_all();
        // The generation is only a token: `watch` wakes `changed()` on any new value, and the
        // condvar notify above already carries the state. Bumping under a race is harmless — a
        // waiter that missed a wake still sees the granted state, and the `poll_s` beat is the
        // backstop either way.
        self.wake
            .send_modify(|generation| *generation = generation.wrapping_add(1));
    }

    /// The chat handlers' queue wait as an async task (handoff 5.2 option 2): instead of parking a
    /// blocking-pool thread on the condvar, it waits on `wake`, which every grant, leave and
    /// failure bumps, so a granted turn is noticed at once. The `poll_s` beat is a backstop that
    /// also carries the queue-timeout check. A client that disconnects drops this future, and the
    /// handler's turn guard then leaves the queue — there is no flag to set, because a cancelled
    /// task simply stops running.
    pub async fn wait_async(&self, turn: &Arc<Turn>) -> Result<(), ServerFailure> {
        let mut rx = self.wake.subscribe();
        loop {
            // A non-blocking check first: a turn already granted (or failed) returns at once.
            if self.wait(turn, Some(0.0))? {
                return Ok(());
            }
            let poll = Duration::from_secs_f64({
                let raw = self.poll_s(turn, crate::handler_routes::TURN_POLL_S);
                if raw.is_finite() {
                    raw.max(0.0)
                } else {
                    crate::handler_routes::TURN_POLL_S
                }
            });
            tokio::select! {
                changed = rx.changed() => {
                    if changed.is_err() {
                        // The router is gone; nothing will ever wake this waiter again.
                        return Err(ServerFailure::ClientGone(
                            "the server is shutting down".to_string(),
                        ));
                    }
                }
                _ = tokio::time::sleep(poll) => {}
            }
            self.check_timeout(turn)?;
        }
    }

    /// How long a waiting request sleeps before it looks again: `poll_s`, or less when its queue
    /// time ends sooner. (Python's `poll_s`.)
    pub fn poll_s(&self, turn: &Turn, poll_s: f64) -> f64 {
        let queue_timeout = self.state.lock().unwrap().queue_timeout;
        if queue_timeout <= 0.0 {
            return poll_s;
        }
        // Python: `max(0.0, min(poll_s, turn.at + self.queue_timeout - self.clock()))`.
        poll_s.min(turn.at + queue_timeout - (self.clock)()).max(0.0)
    }

    /// QueueTimeout once `turn` has waited `queue_timeout`; it leaves the queue then. A turn
    /// granted meanwhile goes on. (Python's `check_timeout`.)
    pub fn check_timeout(&self, turn: &Arc<Turn>) -> Result<(), ServerFailure> {
        let queue_timeout = self.state.lock().unwrap().queue_timeout;
        if queue_timeout <= 0.0 || (self.clock)() - turn.at < queue_timeout {
            return Ok(());
        }
        {
            let mut state = self.state.lock().unwrap();
            if turn.live.lock().unwrap().state != TurnState::Waiting {
                return Ok(());
            }
            remove_queued_from(&mut state.queue, turn);
            turn.live.lock().unwrap().state = TurnState::Left;
            state.refused.timeout += 1;
            self.notify();
        }
        // Python prints and raises outside the lock.
        let model = turn.svc.model();
        let waited = py_g(queue_timeout);
        println!(
            "{}",
            tagged(
                "queue",
                &format!("timeout: {model} waited {waited} s (queue-timeout), answered 503"),
            )
        );
        Err(ServerFailure::QueueTimeout(format!(
            "the request waited {waited} s for {model} (queue-timeout); try again shortly"
        )))
    }

    /// The request ended, or left while queued. (Python's `leave`.)
    pub fn leave(&self, turn: &Arc<Turn>) {
        let mut state = self.state.lock().unwrap();
        {
            let live = turn.live.lock().unwrap();
            if live.state == TurnState::Granted && turn.holds {
                state.running -= 1;
                *state.busy.entry(unit_key(&turn.svc)).or_insert(0) -= 1;
                if turn.generation {
                    *state.in_flight.entry(unit_key(&live.replica)).or_insert(0) -= 1;
                    if turn.forced {
                        *state.forced_in_flight.entry(unit_key(&turn.svc)).or_insert(0) -= 1;
                    }
                }
            } else if live.state == TurnState::Waiting {
                remove_queued_from(&mut state.queue, turn);
            }
        }
        turn.live.lock().unwrap().state = TurnState::Left;
        self.notify();
    }

    /// Register a running request under its response id (Python's `router.live.open`, which the
    /// handler's `_open_live` calls). The registry sits under the router's state lock here; Python
    /// reaches it as a plain attribute, but `open` is a short insert either way.
    pub fn live_open(
        &self,
        rid: &str,
        session: Option<&str>,
        client_id: Option<&str>,
    ) -> Arc<LiveRequest> {
        self.state.lock().unwrap().live.open(rid, session, client_id)
    }

    /// The request is over: mark it finished and remember its id (Python's `router.live.close`,
    /// which `_end_request` calls).
    pub fn live_close(&self, req: &Arc<LiveRequest>) {
        self.state.lock().unwrap().live.close(req);
    }

    /// Ask a running request to end its thinking and answer (Python's `router.live.answer_now`,
    /// which the handler's `/v1/answer_now` branch calls). The registry sits under the router's
    /// state lock here, as with `live_open`; `answer_now` is a short lookup and a signal either way.
    pub fn live_answer_now(
        &self,
        request_id: Option<&str>,
        session: Option<&str>,
    ) -> Result<Value, AnswerNowRefused> {
        self.state.lock().unwrap().live.answer_now(request_id, session)
    }

    /// Whether the server is stopping (Python's `router.stopping`), which the engine death's restart
    /// hint reads: a death while stopping carries no hint.
    pub fn stopping(&self) -> bool {
        self.state.lock().unwrap().stopping
    }

    /// Whether this service's model is a pool member (Python's `self.svc in router.pools`): the
    /// handler's `_take_turn` sends a pooled model's turn a prompt head for the pool to warm on.
    pub fn is_pooled(&self, svc: &Arc<dyn RouterUnit>) -> bool {
        self.state.lock().unwrap().pools.contains_key(&unit_key(svc))
    }
}
