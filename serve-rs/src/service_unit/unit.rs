#[allow(unused_imports)]
use super::*;

pub(super) struct CoreHost<T: CoreTokenizer + ControlSource + DetokSource> {
    core: Arc<Mutex<ServiceCore<T>>>,
    model: String,
}

impl<T: CoreTokenizer + ControlSource + DetokSource> MonitorHost for CoreHost<T> {
    fn model(&self) -> String {
        self.model.clone()
    }

    fn live_reqs(&self) -> usize {
        self.core.lock().unwrap().live_reqs.len()
    }

    fn last_timings(&self) -> Option<Value> {
        let core = self.core.lock().unwrap();
        let owned;
        let pair = match &core.pool_accounting {
            Some(shared) => {
                owned = shared.lock().unwrap_or_else(|e| e.into_inner()).last_timings.clone();
                owned.as_ref()
            }
            None => core.last_timings.as_ref(),
        };
        let (timings, at) = pair?;
        let mut value = crate::service_run::timings_value(timings);
        if let Some(object) = value.as_object_mut() {
            object.insert("at".to_string(), serde_json::json!(at));
        }
        Some(value)
    }
}

/// A model the Router drives: a [`ServiceCore`] behind the lock the `&self` seam needs, plus the
/// facts the Router reads that the core does not carry. Mirrors Python's `Service` as a
/// [`RouterUnit`].
pub struct ServiceUnit<T: CoreTokenizer + ControlSource + DetokSource> {
    /// The service's state and lifecycle, behind the lock the `&self` seam needs. The
    /// `Arc` is the handle the VRAM resize worker spawns into (Python's `_vram_worker` thread
    /// runs against the service itself); the lock is the one every seam takes.
    pub(super) core: Arc<Mutex<ServiceCore<T>>>,
    /// Immutable model name cached off `ServiceCore` so `/health` and `service_for` never block on `core.lock()`.
    pub(super) model: String,
    /// Immutable primary GPU index cached off `ServiceCore`.
    pub(super) gpu_index: i64,
    /// Immutable `--more-samplers` flag cached off `ServiceCore`.
    pub(super) more_samplers: bool,
    /// The request monitor the console reads and clears (Python's `svc.monitor`, built by
    /// `Service.__init__`): it reads the model, the live requests and the last timings through
    /// the same core.
    pub(super) monitor: Arc<Monitor>,
    /// The numbered vision sidecar's card (Python's `vision_card`); None when it has none. The
    /// service does not carry it yet — it lands with the vision sidecar config.
    pub(super) vision_card: Option<i64>,
    /// The router's hardware sampler, mirrored on by [`RouterUnit::set_telemetry`] — Python's
    /// `svc.telemetry = sampler` (`serve/router.py:688`). None until the router starts one, so
    /// the reports read the machine block off their own fallback, exactly as Python's
    /// `getattr(self, "telemetry", None)` does for a service never mirrored onto.
    pub(super) telemetry: Mutex<Option<Arc<Telemetry>>>,
    /// The engine the core runs against, held as its own handle (Python's `svc.engine`). The
    /// prompt-read figures [`RouterUnit::prompt_progress`] reports read it directly: the core's
    /// mutex is held across a running chat turn (see [`RouterUnit::run`]), so a read that went
    /// back through the core would deadlock on itself, while the engine keeps its read state
    /// behind a lock of its own.
    pub(super) engine: Arc<dyn EngineFacts>,
    /// Lock-free mirror of `(core.loading, core.load_kind)` so status/health readers never block on `core.lock()`.
    pub(super) load_state: Arc<(AtomicBool, AtomicU8)>,
}

impl<T: CoreTokenizer + ControlSource + DetokSource + 'static> ServiceUnit<T> {
    /// Wrap a constructed service as the unit the Router drives.
    #[allow(dead_code)] // convenience wrapper used in unit tests; boot_start calls new_with_monitor.
    pub fn new(core: ServiceCore<T>, vision_card: Option<i64>) -> Self {
        Self::new_with_monitor(core, vision_card, None)
    }

    pub fn new_with_monitor(
        core: ServiceCore<T>,
        vision_card: Option<i64>,
        shared_monitor: Option<Arc<Monitor>>,
    ) -> Self {
        // The engine handle and immutable identity fields are taken before the core moves behind
        // its mutex so `/health`, `served_names()`, and `prompt_progress` never block on `core.lock()`.
        let engine = Arc::clone(&core.engine);
        let load_state = Arc::clone(&core.load_state);
        let model = core.model.clone();
        let gpu_index = core.gpu_index;
        let more_samplers = core.more_samplers;
        let core = Arc::new(Mutex::new(core));
        // Python's `Service.__init__`: `self.monitor = Monitor(self)` (shared across pool replicas).
        let monitor = shared_monitor.unwrap_or_else(|| {
            Arc::new(Monitor::new(Arc::new(CoreHost {
                core: Arc::clone(&core),
                model: model.clone(),
            })))
        });
        Self {
            core,
            model,
            gpu_index,
            more_samplers,
            monitor,
            vision_card,
            telemetry: Mutex::new(None),
            engine,
            load_state,
        }
    }

    pub fn monitor_arc(&self) -> Arc<Monitor> {
        Arc::clone(&self.monitor)
    }

    /// Python's `Service.start_idle_sleep` (`service_load.py:547-562`), called per replica at
    /// server.py:799: run the plan, and when it says the model does sleep, start the `loop()`
    /// thread against a second handle on the same core.
    ///
    /// `announce` is Python's argument of the same name and carries the shared-sleep decision —
    /// server.py:799 passes `not shared_sleep`, because a sleep several models share is announced
    /// once on the engine's own line rather than per model. `name` names the model in that line.
    /// Python's `Service.start_idle_unload` (`service_load.py:598-614`), called per replica at
    /// server.py:798. Holds `Weak` handles so the idle loop never prevents shutdown cleanup.
    pub fn start_idle_unload(self: &Arc<Self>, router: &Arc<crate::router::Router>)
    where
        T: PromptTokenizer,
    {
        let (idle, stopping, stop_cv) = {
            let core = self.core.lock().unwrap();
            match core.idle_unload_plan() {
                Some(idle) => (idle, Arc::clone(&core.stopping), Arc::clone(&core.stop_cv)),
                None => return,
            }
        };
        let weak_router = Arc::downgrade(router);
        let weak_unit: std::sync::Weak<dyn RouterUnit> =
            Arc::downgrade(&(Arc::clone(self) as Arc<dyn RouterUnit>));
        let _ = crate::service_load::spawn_idle_unload_thread(
            stopping,
            stop_cv,
            idle,
            Box::new(move |idle_for| {
                let (Some(r), Some(u)) = (weak_router.upgrade(), weak_unit.upgrade()) else {
                    return Ok(crate::service_core::Outcome::new("not loaded", None, serde_json::Map::new()));
                };
                r.unload(&u, idle_for)
            }),
        );
    }

    pub fn start_idle_sleep(&self, announce: bool, name: Option<&str>) {
        // The plan reads the service's own state; the thread then needs the core for itself, so
        // the lock is taken, read and released before the thread is spawned rather than held.
        let idle = match self.core.lock().unwrap().idle_sleep_plan(announce, name) {
            Some(idle) => idle,
            None => return,
        };
        crate::service_load::spawn_idle_sleep_thread(Arc::clone(&self.core), idle);
    }
}
