#[allow(unused_imports)]
use super::*;

/// `join`'s keyword arguments (Python's `join(..., *, generation, session, prefix, forced,
/// request_id)`).
pub struct JoinOpts<'a> {
    pub generation: bool,
    pub session: Option<&'a str>,
    pub prefix: &'a str,
    pub forced: bool,
    pub request_id: Option<&'a str>,
}

impl<'a> Default for JoinOpts<'a> {
    fn default() -> Self {
        Self {
            generation: false,
            session: None,
            prefix: "",
            forced: false,
            request_id: None,
        }
    }
}

/// `metrics`' keyword arguments (Python's `metrics(self, svc, include_slots=False, *,
/// model_queue=False, combined=False)`).
pub struct MetricsOpts {
    /// Include the slot rows (the console, and `/metrics` with slots).
    pub include_slots: bool,
    /// Sum the engine-scoped figures for this model's queue only (its Prometheus series).
    pub model_queue: bool,
    /// The console's `/metrics` without a model: every loaded model's rate is one figure, and
    /// each loaded model's own run and recent requests ride along.
    pub combined: bool,
}

impl Default for MetricsOpts {
    fn default() -> Self {
        Self {
            include_slots: false,
            model_queue: false,
            combined: false,
        }
    }
}

pub(super) fn fail_turn(turn: &Arc<Turn>, error: ServerFailure) {
    let mut live = turn.live.lock().unwrap();
    live.state = TurnState::Failed;
    live.error = Some(error);
}

/// Python's `time.time()`.
pub(super) fn wall_clock() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs_f64())
        .unwrap_or(0.0)
}

/// `Router::remove_queued` for a borrow of the state's queue from outside the state (the
/// `check_timeout`/`leave` paths lock the turn's own state first).
pub(super) fn remove_queued_from(queue: &mut VecDeque<Arc<Turn>>, turn: &Arc<Turn>) {
    RouterState::remove_queued(queue, turn);
}

/// Python's `%g` format (`f"{value:g}"`): the shorter of the fixed and exponent forms, six
/// significant digits, trailing zeros stripped. The queue-timeout figures this router prints
/// (fractions of a second up to minutes) agree with plain `Display`; the exponent switch keeps
/// the extremes identical too.
pub(super) fn py_g(value: f64) -> String {
    if value == 0.0 {
        return "0".to_string();
    }
    let exponent_form = format!("{:e}", value);
    let (mantissa, exponent) = exponent_form.split_once('e').expect("an exponent form");
    let exponent: i32 = exponent.parse().expect("an exponent");
    if exponent < -4 || exponent >= 6 {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{mantissa}e{sign}{:02}", exponent.abs())
    } else {
        // The fixed form carries `5 - exponent` decimals, then the trailing zeros go.
        let decimals = (5 - exponent).max(0) as usize;
        let fixed = format!("{:.*}", decimals, value);
        fixed
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string()
    }
}

/// The worker thread's body (Python's `Router._run`): claim swaps in turn, run each with no lock
/// held, then record its result under the lock. Ends with `stopping`. `this` is the owned `Arc`
/// the thread holds for the router's lifetime (Python's daemon thread holds the router itself).
pub(super) fn run_worker(this: &Arc<Router>) {
    loop {
        // Claim a swap under the lock (Python's `_run` waits on the condition variable).
        let (head, victims, waiting) = {
            let mut state = this.state.lock().unwrap();
            loop {
                if state.stopping {
                    return;
                }
                let step = state.next_swap();
                // `next_swap` promotes the queued turns of already-loaded models through
                // `grant_batch`, which sits on `RouterState` and cannot reach the condvar;
                // Python's `_grant_batch` notifies inside itself (router.py:820). Wake those
                // waiters here, where the condvar is, so a promoted turn is noticed at once
                // instead of at the next poll beat (`TURN_POLL_S`).
                this.notify();
                if let Some((head, victims)) = step {
                    let from = if victims.is_empty() {
                        None
                    } else {
                        Some(
                            victims
                                .iter()
                                .map(|v| v.model())
                                .collect::<Vec<String>>()
                                .join(", "),
                        )
                    };
                    let waiting = state.queue.len();
                    state.swap = Some(SwapUnderWay {
                        svc: head.clone(),
                        from,
                        victims: victims.clone(),
                        phase: if victims.is_empty() {
                            "loading"
                        } else {
                            "unloading"
                        }
                        .to_string(),
                        since: wall_clock(),
                    });
                    break (head, victims, waiting);
                }
                state = this.cv.wait(state).unwrap();
            }
        };
        // Run the swap with no lock held (Python's `_swap` runs outside the condition).
        let failure = this.swap(&victims, &head, waiting);
        // Record the result under the lock (Python's `_run` after `_swap`).
        let mut state = this.state.lock().unwrap();
        match failure {
            None => {
                if !state.active.iter().any(|s| unit_eq(s, &head)) {
                    state.active.push(head.clone());
                }
                state.swaps += 1;
                state.errors.remove(&unit_key(&head));
                state.grant_batch(&head);
            }
            Some(error) => {
                state.errors.insert(unit_key(&head), error.message().to_string());
                state.fail_batch(&head, &load_failure(&head.model(), &error));
            }
        }
        state.swap = None;
        this.notify();
    }
}

/// A router unit as the pool-load admission sees it (Python reads `model`, `model_path`,
/// `before_load` and the engine's `model_path` off the Service by attribute). The view carries
/// the facts for the admission decision; the load itself stays the router's, so a failure keeps
/// its [`ServerFailure`] kind for the API's status mapping.
pub(super) struct PoolUnitView {
    pub(super) model: String,
    pub(super) model_path: Option<String>,
    pub(super) engine_model_path: Option<String>,
    pub(super) before_load: bool,
}

impl PoolReplica for PoolUnitView {
    fn model(&self) -> &str {
        &self.model
    }
    fn model_path(&self) -> Option<&str> {
        self.model_path.as_deref()
    }
    fn before_load(&self) -> bool {
        self.before_load
    }
    fn engine_model_path(&self) -> Option<&str> {
        self.engine_model_path.as_deref()
    }
}

pub(super) fn view_of(unit: &Arc<dyn RouterUnit>) -> PoolUnitView {
    PoolUnitView {
        model: unit.model(),
        model_path: unit.model_path(),
        engine_model_path: unit.engine_model_path(),
        before_load: unit.before_load(),
    }
}

/// Start every replica at once, registering each in `loaded` for the router's usual rollback: a
/// replica that entered stays in `loaded` even when another fails, so the caller can `swap_out`
/// all of them (Python registers every replica before it loads). The threads join before the
/// first failure is returned (Python's executor joining before `future.result()` re-raises). The
/// failure keeps its [`ServerFailure`] kind, which `load_replicas_parallel` over string errors
/// would not. Python's `load_replicas_parallel`.
pub(super) fn load_units_parallel(
    replicas: &[Arc<dyn RouterUnit>],
) -> (Vec<Arc<dyn RouterUnit>>, Option<ServerFailure>) {
    let loaded = replicas.to_vec();
    let first_err = Mutex::new(None::<ServerFailure>);
    std::thread::scope(|scope| {
        let handles: Vec<_> = replicas
            .iter()
            .map(|replica| {
                let replica = replica.clone();
                let first_err = &first_err;
                scope.spawn(move || {
                    if let Err(error) = replica.load() {
                        let mut slot = first_err.lock().unwrap();
                        if slot.is_none() {
                            *slot = Some(error);
                        }
                    }
                })
            })
            .collect();
        for handle in handles {
            let _ = handle.join();
        }
    });
    let first_err = first_err.into_inner().unwrap();
    (loaded, first_err)
}
