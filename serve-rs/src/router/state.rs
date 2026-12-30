#[allow(unused_imports)]
use super::*;

impl RouterState {
    pub(super) fn new(services: Vec<Arc<dyn RouterUnit>>, config: &RouterConfig, created: f64) -> Self {
        let mut pools: HashMap<usize, Vec<Arc<dyn RouterUnit>>> = HashMap::new();
        let mut primary: HashMap<usize, Arc<dyn RouterUnit>> = HashMap::new();
        for (svc, replicas) in &config.pools {
            pools.insert(unit_key(svc), replicas.clone());
            for replica in replicas {
                primary.insert(unit_key(replica), svc.clone());
            }
        }
        let engines: Vec<Arc<dyn RouterUnit>> = services
            .iter()
            .flat_map(|svc| {
                pools
                    .get(&unit_key(svc))
                    .cloned()
                    .unwrap_or_else(|| vec![svc.clone()])
            })
            .collect();
        let front = services.first().cloned();
        // A lone model with no pool is loaded from the start.
        let mut active = Vec::new();
        if services.len() == 1 && pools.is_empty() {
            if let Some(front) = &front {
                active.push(front.clone());
            }
        }
        Self {
            max_loaded: config.max_loaded,
            max_queue: config.max_queue,
            queue_timeout: config.queue_timeout,
            refused: Refused::default(),
            active,
            busy: HashMap::new(),
            slept: Vec::new(),
            services,
            pools,
            pool_spread: config.pool_spread,
            engines,
            primary,
            in_flight: HashMap::new(),
            forced_in_flight: HashMap::new(),
            pool_sessions: HashMap::new(),
            pool_session_cursors: HashMap::new(),
            pool_prefixes: HashMap::new(),
            ram_floor_mib: config.ram_floor_mib,
            front,
            created,
            queue: VecDeque::new(),
            running: 0,
            swap: None,
            unloading: None,
            sleep_control: false,
            paused: false,
            pause_generation: 0,
            swaps: 0,
            errors: HashMap::new(),
            stopping: false,
            live: LiveRequests::new(),
            peaks: Peaks::new(),
        }
    }

    /// Python's `replicas_for`: the pool's replicas, or the service itself.
    pub(super) fn replicas_for(&self, svc: &Arc<dyn RouterUnit>) -> Vec<Arc<dyn RouterUnit>> {
        self.pools
            .get(&unit_key(svc))
            .cloned()
            .unwrap_or_else(|| vec![svc.clone()])
    }

    /// The cards a model uses: every replica's engine cards and its numbered vision sidecar's
    /// (Python's `cards`).
    pub(super) fn cards_of(&self, svc: &Arc<dyn RouterUnit>) -> BTreeSet<i64> {
        let mut cards = BTreeSet::new();
        for replica in self.replicas_for(svc) {
            let indices: Vec<i64> = match replica.gpu_indices() {
                Some(indices) if !indices.is_empty() => indices,
                _ => vec![replica.gpu_index().unwrap_or(0)],
            };
            cards.extend(indices);
            if let Some(vision) = replica.vision_card() {
                cards.insert(vision);
            }
        }
        cards
    }

    /// The loaded models that end before `svc` loads: every one on a card it needs, then while
    /// the count is full the least recently used idle ones (a busy one when none is idle, which
    /// then drains). Caller holds the lock. (Python's `_victims`.)
    pub(super) fn victims_of(&self, svc: &Arc<dyn RouterUnit>) -> Vec<Arc<dyn RouterUnit>> {
        let need = self.cards_of(svc);
        let mut out: Vec<Arc<dyn RouterUnit>> = self
            .active
            .iter()
            .filter(|s| !unit_eq(s, svc) && !self.cards_of(s).is_disjoint(&need))
            .cloned()
            .collect();
        let rest: Vec<Arc<dyn RouterUnit>> = self
            .active
            .iter()
            .filter(|s| !unit_eq(s, svc) && !out.iter().any(|o| unit_eq(o, s)))
            .cloned()
            .collect();
        let over = rest.len() as i64 + 1 - self.max_loaded as i64;
        if over > 0 {
            let busy_of = |s: &Arc<dyn RouterUnit>| self.busy.get(&unit_key(s)).copied().unwrap_or(0);
            // The idle ones first, then the busy ones, and only as many as the count is over.
            let mut idle_then_busy: Vec<Arc<dyn RouterUnit>> =
                rest.iter().filter(|s| busy_of(s) == 0).cloned().collect();
            idle_then_busy.extend(rest.iter().filter(|s| busy_of(s) != 0).cloned());
            out.extend(idle_then_busy.into_iter().take(over as usize));
        }
        out
    }

    /// Whether turns for `svc` wait rather than go: it is not loaded, being unloaded or swapped
    /// out, or the first waiting request for a model not loaded, queued before any of its own,
    /// needs it gone. Caller holds the lock. (Python's `_held_back`.)
    pub(super) fn held_back(&self, svc: &Arc<dyn RouterUnit>) -> bool {
        if !self.active.iter().any(|s| unit_eq(s, svc))
            || self.unloading.as_ref().is_some_and(|u| unit_eq(u, svc))
        {
            return true;
        }
        if let Some(swap) = &self.swap {
            if swap.victims.iter().any(|v| unit_eq(v, svc)) {
                return true;
            }
        }
        for turn in &self.queue {
            if unit_eq(&turn.svc, svc) {
                // Its own waiting request is ahead of any swap.
                return false;
            }
            if !self.active.iter().any(|s| unit_eq(s, &turn.svc)) {
                return self
                    .victims_of(&turn.svc)
                    .iter()
                    .any(|v| unit_eq(v, svc));
            }
        }
        false
    }

    /// The slots a replica generates at once: its engine's count (while it starts, the one it
    /// will have); one when it says nothing. (Python's `_replica_slots`.)
    pub(super) fn replica_slots(&self, replica: &Arc<dyn RouterUnit>) -> i64 {
        let stated = replica.expected_slots().unwrap_or(0) as i64;
        let slots = if stated > 0 { stated } else { replica.batch() as i64 };
        slots.max(1)
    }

    /// Whether `turn` finds a free slot for it on its model: a generation needs one on some
    /// replica, anything else none. Caller holds the lock. (Python's `_has_slot`.)
    pub(super) fn has_slot(&self, turn: &Turn) -> bool {
        let svc_key = unit_key(&turn.svc);
        // A forced call can release its engine slot between thinking and the tool pass. Keep
        // later generations here too until the whole turn ends, so they cannot take that slot
        // between passes.
        let wait_here = self.pools.contains_key(&svc_key)
            || self.max_queue > 0
            || self.queue_timeout > 0.0
            || turn.forced
            || self.forced_in_flight.get(&svc_key).copied().unwrap_or(0) > 0;
        if !(turn.generation && turn.holds && wait_here) {
            return true;
        }
        self.replicas_for(&turn.svc)
            .iter()
            .any(|r| {
                self.in_flight
                    .get(&unit_key(r))
                    .copied()
                    .unwrap_or(0)
                    < self.replica_slots(r) as i64
            })
    }

    /// Whether the replica a session or a prompt head prefers takes the turn from the least
    /// loaded one. It does while it has a free slot; once it is full the turn goes to a sibling
    /// with room. (Python's `_affinity_takes`.)
    pub(super) fn affinity_takes(&self, preferred: &Arc<dyn RouterUnit>, least: &Arc<dyn RouterUnit>) -> bool {
        let inflight =
            |r: &Arc<dyn RouterUnit>| self.in_flight.get(&unit_key(r)).copied().unwrap_or(0);
        if inflight(preferred) < self.replica_slots(preferred) as i64 {
            return true;
        }
        inflight(least) >= self.replica_slots(least) as i64
    }

    /// Grant `turn`: select the replica for a pooled generation, record the session or the
    /// prompt head, and take the turn's place. Caller holds the lock. (Python's `_grant`.)
    pub(super) fn grant(&mut self, turn: &Arc<Turn>) {
        let svc_key = unit_key(&turn.svc);
        // Python: `replicas = self.pools.get(turn.svc); if replicas and turn.generation:` — the
        // pool selection runs only for a pooled model's generation.
        let pooled: Option<Vec<Arc<dyn RouterUnit>>> = if turn.generation {
            self.pools.get(&svc_key).filter(|p| !p.is_empty()).cloned()
        } else {
            None
        };
        let mut chosen: Option<Arc<dyn RouterUnit>> = None;
        if let Some(pool) = pooled {
            let new_session = turn.session.as_ref().is_some_and(|session| {
                !self
                    .pool_sessions
                    .get(&svc_key)
                    .is_some_and(|book| book.contains(session))
            });
            let mut candidates = pool.clone();
            if new_session {
                // Rotate a local sequence so unseen sessions alternate across equal replicas.
                let cursor = *self.pool_session_cursors.entry(svc_key).or_insert(0) % candidates.len();
                let mut rotated: Vec<Arc<dyn RouterUnit>> = candidates[cursor..].to_vec();
                rotated.extend_from_slice(&candidates[..cursor]);
                candidates = rotated;
            }
            // The least loaded replica: one with a free slot, then one reading no prompt (an
            // engine reads one prompt at a time, so a turn sent to a reading card waits for that
            // read whatever slots are free), then by how full it is (requests over its slots),
            // so a card with fewer slots ("max-running": "16,8") gets its share and not half;
            // ties go to the one with more slots. Python's `min` keeps the first minimum.
            let reading: Vec<usize> = candidates.iter().map(|r| r.reading()).collect();
            let inflight =
                |r: &Arc<dyn RouterUnit>| self.in_flight.get(&unit_key(r)).copied().unwrap_or(0);
            let rank = |r: &Arc<dyn RouterUnit>, i: usize| LoadRank {
                full: inflight(r) >= self.replica_slots(r) as i64,
                reading: reading[i] > 0,
                load: inflight(r) as f64 / self.replica_slots(r) as f64,
                slots: -(self.replica_slots(r) as i64),
            };
            let mut least = 0usize;
            for i in 1..candidates.len() {
                if rank(&candidates[i], i) < rank(&candidates[least], least) {
                    least = i;
                }
            }
            let mut preferred: Option<Arc<dyn RouterUnit>> = None;
            if let Some(session) = &turn.session {
                preferred = self
                    .pool_sessions
                    .get(&svc_key)
                    .and_then(|book| book.get(session))
                    .cloned();
            } else if !turn.prefix.is_empty() {
                // A prompt head is a weak hint of where the K/V sits. Python's affinity tuples
                // are `(room, idle, -busy, length)` spread or `(length, idle, -busy)` packed;
                // the bools become 0/1 so both modes compare as one shape — Python never mixes
                // the two within a router.
                let affinity = |r: &Arc<dyn RouterUnit>, i: usize| -> [i64; 4] {
                    let length = self
                        .pool_prefixes
                        .get(&unit_key(r))
                        .map(|heads| {
                            heads
                                .iter()
                                .map(|head| prefix_length(&turn.prefix, head) as i64)
                                .max()
                                .unwrap_or(0)
                        })
                        .unwrap_or(0);
                    let busy = inflight(r);
                    let idle = (reading[i] == 0) as i64;
                    let room = (busy < self.replica_slots(r) as i64) as i64;
                    if self.pool_spread {
                        [room, idle, -busy, length]
                    } else {
                        [length, idle, -busy, 0]
                    }
                };
                // Python's `max` keeps the first maximum on ties.
                let mut best: Option<[i64; 4]> = None;
                let mut candidate = 0usize;
                for (i, r) in candidates.iter().enumerate() {
                    let value = affinity(r, i);
                    let better = match best {
                        None => true,
                        Some(previous) => value > previous,
                    };
                    if better {
                        best = Some(value);
                        candidate = i;
                    }
                }
                if self.pool_spread {
                    least = candidate;
                } else {
                    // Python reads `best[0] and not (reading[candidate] and not reading[least])`;
                    // `best[0]` is the winning affinity tuple — a non-empty tuple, always truthy —
                    // so the real test is the second half: a prompt head does not hold a turn
                    // behind a read while a card that reads nothing has room.
                    let holds_behind_read = reading[candidate] > 0 && reading[least] == 0;
                    if !holds_behind_read {
                        preferred = Some(candidates[candidate].clone());
                    }
                }
            }
            chosen = match &preferred {
                Some(preferred) if self.affinity_takes(preferred, &candidates[least]) => {
                    Some(preferred.clone())
                }
                _ => Some(candidates[least].clone()),
            };
            // The bookkeeping happens at the grant, on the chosen replica.
            if let Some(session) = &turn.session {
                if new_session {
                    // Advance past the selected replica in original order for unseen sessions only.
                    let index = pool.iter().position(|r| unit_eq(r, &chosen.clone().unwrap())).unwrap_or(0);
                    self.pool_session_cursors
                        .insert(svc_key, (index + 1) % pool.len());
                }
                let sessions = self.pool_sessions.entry(svc_key).or_default();
                sessions.put(session.clone(), chosen.clone().unwrap());
            } else if !turn.prefix.is_empty() {
                let replica = chosen.clone().unwrap();
                let recent = self.pool_prefixes.entry(unit_key(&replica)).or_default();
                if let Some(index) = recent.iter().position(|head| *head == turn.prefix) {
                    recent.remove(index);
                }
                recent.push_back(turn.prefix.clone());
                while recent.len() > POOL_PREFIX_LIMIT {
                    recent.pop_front();
                }
            }
        }
        let replica_key = {
            let mut live = turn.live.lock().unwrap();
            if let Some(chosen) = chosen {
                live.replica = chosen;
            }
            live.state = TurnState::Granted;
            unit_key(&live.replica)
        };
        if turn.generation && turn.holds {
            *self.in_flight.entry(replica_key).or_insert(0) += 1;
            if turn.forced {
                *self.forced_in_flight.entry(svc_key).or_insert(0) += 1;
            }
        }
        self.running += turn.holds as i64;
        *self.busy.entry(svc_key).or_insert(0) += turn.holds as i64;
        if let Some(index) = self.active.iter().position(|s| unit_eq(s, &turn.svc)) {
            let svc = self.active.remove(index);
            self.active.push(svc); // the most recently used
        }
    }

    /// The queued requests for `svc` go now, in order, while each finds a slot. Caller holds the
    /// lock; the caller notifies. (Python's `_grant_batch`.)
    pub(super) fn grant_batch(&mut self, svc: &Arc<dyn RouterUnit>) {
        let svc_key = unit_key(svc);
        let targets: Vec<Arc<Turn>> = self
            .queue
            .iter()
            .filter(|t| unit_eq(&t.svc, svc))
            .cloned()
            .collect();
        for turn in targets {
            if !self.has_slot(&turn) {
                if self.pools.contains_key(&svc_key) {
                    // A non-generation turn needs no replica slot.
                    continue;
                }
                break;
            }
            Self::remove_queued(&mut self.queue, &turn);
            self.grant(&turn);
        }
    }

    /// The queued requests for `svc` fail with the load's error. Caller holds the lock; the
    /// caller notifies. (Python's `_fail_batch`.)
    pub(super) fn fail_batch(&mut self, svc: &Arc<dyn RouterUnit>, error: &ServerFailure) {
        let targets: Vec<Arc<Turn>> = self
            .queue
            .iter()
            .filter(|t| unit_eq(&t.svc, svc))
            .cloned()
            .collect();
        for turn in targets {
            Self::remove_queued(&mut self.queue, &turn);
            fail_turn(&turn, error.clone());
        }
    }

    /// (the model to load next, the loaded models it ends) once its swap may start, else None;
    /// the queued requests of loaded models that nothing holds back go first. Caller holds the
    /// lock; the caller notifies. (Python's `_next_swap`.)
    pub(super) fn next_swap(&mut self) -> Option<(Arc<dyn RouterUnit>, Vec<Arc<dyn RouterUnit>>)> {
        // The queued requests of loaded models that nothing holds back go first.
        let mut ordered: Vec<Arc<dyn RouterUnit>> = Vec::new();
        for turn in &self.queue {
            if !ordered.iter().any(|s| unit_eq(s, &turn.svc)) {
                ordered.push(turn.svc.clone());
            }
        }
        for svc in &ordered {
            if !self.held_back(svc) {
                self.grant_batch(svc);
            }
        }
        let queued: Vec<Arc<dyn RouterUnit>> = self.queue.iter().map(|t| t.svc.clone()).collect();
        let head = queued
            .into_iter()
            .find(|svc| !self.active.iter().any(|s| unit_eq(s, svc)))?;
        if self.unloading.is_some() {
            return None;
        }
        let victims = self.victims_of(&head);
        if victims
            .iter()
            .any(|v| self.busy.get(&unit_key(v)).copied().unwrap_or(0) != 0)
        {
            return None;
        }
        Some((head, victims))
    }

    /// Python's `queue.remove(turn)`: by identity. Every path here removes a turn the router
    /// itself queued, so the miss is unreachable (Python's `deque.remove` would raise).
    pub(super) fn remove_queued(queue: &mut VecDeque<Arc<Turn>>, turn: &Arc<Turn>) {
        if let Some(index) = queue.iter().position(|t| Arc::ptr_eq(t, turn)) {
            queue.remove(index);
        }
    }
}

/// The machine's available RAM reader and the registration wait: the two seams production sets
/// once at construction and the tests override. See the `Router::seams` field.
pub(super) struct RouterSeams {
    /// The machine's available RAM in MiB, None when unreadable (Python's `available_ram_mib`).
    pub(super) ram_reader: Arc<dyn Fn() -> Option<i64> + Send + Sync>,
    /// How long a request waits for its model's registration before a 503 (Python's
    /// `REGISTER_WAIT_S`).
    pub(super) register_wait_s: f64,
}

/// The router: up to `max_loaded` models loaded at once, each with one or more replicas, and the
/// turn rule that keeps mixed traffic from starving or thrashing. Mirrors `Router`'s constructor,
/// joins, waits, leaves and the swap worker.
pub struct Router {
    pub(super) state: Mutex<RouterState>,
    /// Python's condition variable: the lock above plus the waiting requests' wakeup.
    pub(super) cv: Condvar,
    /// The async waiters' wakeup (handoff 5.2 option 2): every grant, leave and failure bumps
    /// it, so the async queue wait wakes its task at the grant instead of parking a blocking
    /// thread on `cv`. The condvar still serves the synchronous wait.
    pub(super) wake: watch::Sender<u64>,
    /// When a request arrived and how long it waited (Python's `clock`; tests set it).
    pub(super) clock: Arc<dyn Fn() -> f64 + Send + Sync>,
    /// The model cache and its guard (Python's `park_lock` + `cache`).
    pub(super) park: Mutex<Park>,
    /// The models still to register, or None when all are here (Python's `registry`). The handler
    /// attaches it while the start-up checks run; Python passes it to the constructor.
    pub(super) registry: Mutex<Option<Arc<Registry>>>,
    /// The machine's available RAM reader and the registration wait: the two seams production
    /// sets once at construction and the tests override (Python mocks
    /// `serve.router.available_ram_mib` and patches `REGISTER_WAIT_S`). A `Mutex` because the
    /// router is shared through an `Arc` and this toolchain's `Arc::get_mut` wants no outstanding
    /// weak — the worker's self-reference is one. A leaf lock: nothing nests under it.
    pub(super) seams: Mutex<RouterSeams>,
    /// The weak self-reference the worker thread upgrades to an owned `Arc` (Python's daemon
    /// thread holds the router itself; the worker thread here holds an `Arc` from this).
    pub(super) self_ref: Weak<Router>,
    /// The swap worker's thread handle; None when it has not been started (Python's `worker`).
    pub(super) worker: Mutex<Option<thread::JoinHandle<()>>>,
    /// Whether `join`/`preload` actually start the worker. The tests switch it off and drive
    /// `next_swap`/`grant_batch` by hand (the `complete_load` helper); the worker's own tests
    /// switch it back on. Production leaves it on.
    pub(super) worker_enabled: AtomicBool,
    /// The hardware sampler, when one has been started (Python's `shared.telemetry`; the Rust
    /// slice keeps it on the router — see `start_telemetry`).
    pub(super) telemetry: Mutex<Option<Arc<Telemetry>>>,
}
