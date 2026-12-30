#[allow(unused_imports)]
use super::*;

/// A unit's identity: Python compares Services with `is` and keys `id()`-based dicts, so the
/// pointer stands in for the object. An address can be reused once a unit is dropped; the Python
/// `id()` has the same hazard, and the router keeps its units alive while they are registered.
pub(super) fn unit_key(unit: &Arc<dyn RouterUnit>) -> usize {
    Arc::as_ptr(unit) as *const u8 as usize
}

pub(super) fn unit_eq(a: &Arc<dyn RouterUnit>, b: &Arc<dyn RouterUnit>) -> bool {
    Arc::ptr_eq(a, b)
}

/// The registry's narrow `Served` snapshot of a unit: the names and the model name it carries, so
/// the slot reports the registered model. Python keeps the Service itself in the slot; the
/// reporting seam reads the router's own services, which are the same objects, so a snapshot
/// carries the same facts.
pub(super) struct RegisteredUnit {
    pub(super) names: Vec<String>,
    pub(super) model: String,
}

impl Served for RegisteredUnit {
    fn served_names(&self) -> Vec<String> {
        self.names.clone()
    }
    fn model(&self) -> &str {
        &self.model
    }
}

/// A request's place: waiting in the queue, then granted until it leaves. A preload holds nothing
/// once granted. Mirrors `Turn`.
pub struct Turn {
    /// The model the request names.
    pub svc: Arc<dyn RouterUnit>,
    /// Whether the request holds a place while it runs (Python's `holds`; a preload holds none).
    pub holds: bool,
    /// When the request arrived (Python's `at`; the clock the router was built with).
    pub at: f64,
    /// Whether the request generates (Python's `generation`).
    pub generation: bool,
    /// Whether it is a forced call (Python's `forced`).
    pub forced: bool,
    /// The hashed session (Python's `session`; the key `join` computed).
    pub session: Option<Vec<u8>>,
    /// The prompt head, kept to `POOL_PREFIX_CHARS` (Python's `prefix`).
    pub prefix: String,
    /// The request's id, for the live-request registry.
    pub request_id: Option<String>,
    /// The state the router's lock guards. Python mutates these under its condition; the inner
    /// mutex keeps the same discipline in Rust (always locked under the router's lock).
    pub(super) live: Mutex<TurnLive>,
}

pub(super) struct TurnLive {
    pub(super) state: TurnState,
    pub(super) error: Option<ServerFailure>,
    /// The replica the turn was granted to (Python's `replica`; the service itself until a pool
    /// selection replaces it).
    pub(super) replica: Arc<dyn RouterUnit>,
}

impl Turn {
    pub(super) fn new(
        svc: Arc<dyn RouterUnit>,
        holds: bool,
        generation: bool,
        session: Option<Vec<u8>>,
        prefix: &str,
        forced: bool,
        at: Option<f64>,
    ) -> Arc<Self> {
        let replica = svc.clone();
        Arc::new(Self {
            svc,
            holds,
            at: at.unwrap_or_else(wall_clock),
            generation,
            forced,
            session,
            // Python slices by code point.
            prefix: prefix.chars().take(POOL_PREFIX_CHARS).collect(),
            request_id: None,
            live: Mutex::new(TurnLive {
                state: TurnState::Waiting,
                error: None,
                replica,
            }),
        })
    }

    /// The replica the turn was granted to (Python's `self.turn.replica`, which `_take_turn`
    /// adopts as `self.svc`): the service itself until a pool selection replaces it.
    pub fn replica(&self) -> Arc<dyn RouterUnit> {
        self.live.lock().unwrap().replica.clone()
    }
}

/// The error a waiting request gets for a failed load: the kind the API maps to its status,
/// naming the model. Mirrors `load_failure`: an `EngineStartError` keeps its engine log (the
/// fresh copy is not yet `shown`), `GpuBusy` and `EngineStuck` keep their kind, and anything
/// else becomes an `EngineDied`.
pub fn load_failure(name: &str, failure: &ServerFailure) -> ServerFailure {
    let text = format!("{name} did not load: {}", failure.message());
    match failure {
        ServerFailure::EngineStartError { log, .. } => ServerFailure::EngineStartError {
            message: text,
            log: log.clone(),
            shown: false,
        },
        ServerFailure::GpuBusy(_) => ServerFailure::GpuBusy(text),
        ServerFailure::EngineStuck(_) => ServerFailure::EngineStuck(text),
        _ => ServerFailure::EngineDied(text),
    }
}

/// The swap under way (Python's `self.swap` dict).
pub(super) struct SwapUnderWay {
    pub(super) svc: Arc<dyn RouterUnit>,
    /// The models being ended, worded for the status routes; none for a first load.
    pub(super) from: Option<String>,
    pub(super) victims: Vec<Arc<dyn RouterUnit>>,
    /// `"unloading"` or `"loading"`.
    pub(super) phase: String,
    pub(super) since: f64,
}

/// The requests the queue limits answered, since start (Python's `self.refused`).
#[derive(Default)]
pub(super) struct Refused {
    pub(super) full: usize,
    pub(super) timeout: usize,
}

/// A pool's session book: which replica each session ran on, least recently used first
/// (Python's `defaultdict(OrderedDict)` of the session key to the replica).
#[derive(Default)]
pub(super) struct SessionBook {
    pub(super) entries: Vec<(Vec<u8>, Arc<dyn RouterUnit>)>,
}

impl SessionBook {
    pub(super) fn contains(&self, session: &[u8]) -> bool {
        self.entries.iter().any(|(known, _)| known == session)
    }

    pub(super) fn get(&self, session: &[u8]) -> Option<&Arc<dyn RouterUnit>> {
        self.entries
            .iter()
            .find(|(known, _)| known == session)
            .map(|(_, replica)| replica)
    }

    /// Python's `sessions[key] = replica` plus `move_to_end` plus the limit's eviction: the entry
    /// goes to the back (most recent) and the book keeps at most `POOL_SESSION_LIMIT`.
    pub(super) fn put(&mut self, session: Vec<u8>, replica: Arc<dyn RouterUnit>) {
        self.entries.retain(|(known, _)| *known != session);
        self.entries.push((session, replica));
        while self.entries.len() > POOL_SESSION_LIMIT {
            self.entries.remove(0);
        }
    }
}

/// The least-loaded ordering of the grant (Python's `min` key tuple
/// `(in_flight >= slots, reading > 0, in_flight / slots, -slots)`): full first, then reading,
/// then how full the card is, then fewer slots losing the tie.
#[derive(PartialEq, PartialOrd)]
pub(super) struct LoadRank {
    pub(super) full: bool,
    pub(super) reading: bool,
    pub(super) load: f64,
    pub(super) slots: i64,
}

/// How the router was configured (Python's `Router.__init__` keyword arguments; `shared`,
/// `registry` and the worker land with their own batches).
pub struct RouterConfig {
    /// The model cache's budget in MiB; 0 is off (Python's `cache_mib`).
    pub cache_mib: i64,
    /// The available RAM under which the least recently used parked model is ended
    /// (Python's `ram_floor_mib`).
    pub ram_floor_mib: i64,
    /// Each pooled model's replicas (Python's `pools`).
    pub pools: Vec<(Arc<dyn RouterUnit>, Vec<Arc<dyn RouterUnit>>)>,
    /// The most models loaded at once (Python's `max_loaded`, 1 by default).
    pub max_loaded: usize,
    /// The most requests waiting, 0 for no limit (Python's `max_queue`).
    pub max_queue: usize,
    /// The longest one waits in seconds, 0 for no limit (Python's `queue_timeout`).
    pub queue_timeout: f64,
    /// Balance prefix matches across replicas instead of keeping them together
    /// (Python's `pool_spread`).
    pub pool_spread: bool,
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self {
            cache_mib: 0,
            ram_floor_mib: 0,
            pools: Vec::new(),
            max_loaded: 1, // Python's default.
            max_queue: 0,
            queue_timeout: 0.0,
            pool_spread: false,
        }
    }
}

/// Python's `park_lock` and the model cache: the cache's own guard. The Python lock is reentrant
/// and guards the engines it ends too; nothing reenters it in this batch, so a plain mutex stands
/// in until the park/evict flow lands.
pub(super) struct Park {
    pub(super) cache: Option<ModelCache>,
}

/// The router's state, guarded by one lock (Python's condition variable). The methods documented
/// "caller holds the lock" in Python are private methods here.
pub(super) struct RouterState {
    pub(super) max_loaded: usize,
    pub(super) max_queue: usize,
    pub(super) queue_timeout: f64,
    pub(super) refused: Refused,
    /// The loaded models, least recently used first (Python's `active` OrderedDict).
    pub(super) active: Vec<Arc<dyn RouterUnit>>,
    /// Each model's granted requests that have not left (Python's `busy` Counter).
    pub(super) busy: HashMap<usize, i64>,
    /// The models externally parked; no automatic turns until wake (Python's `slept`).
    pub(super) slept: Vec<Arc<dyn RouterUnit>>,
    pub(super) services: Vec<Arc<dyn RouterUnit>>,
    /// Each pooled model's replicas, by the model's identity (Python's `pools`).
    pub(super) pools: HashMap<usize, Vec<Arc<dyn RouterUnit>>>,
    pub(super) pool_spread: bool,
    /// Every replica of every service (Python's `engines`).
    pub(super) engines: Vec<Arc<dyn RouterUnit>>,
    /// Each replica's primary model (Python's `primary`).
    pub(super) primary: HashMap<usize, Arc<dyn RouterUnit>>,
    /// The requests in flight per replica (Python's `in_flight` Counter).
    pub(super) in_flight: HashMap<usize, i64>,
    /// The forced calls in flight per model (Python's `forced_in_flight` Counter).
    pub(super) forced_in_flight: HashMap<usize, i64>,
    /// Each pool's session book (Python's `pool_sessions`).
    pub(super) pool_sessions: HashMap<usize, SessionBook>,
    /// The rotation cursor per pool (Python's `pool_session_cursors`).
    pub(super) pool_session_cursors: HashMap<usize, usize>,
    /// The prompt heads per replica, oldest first (Python's `pool_prefixes`).
    pub(super) pool_prefixes: HashMap<usize, VecDeque<String>>,
    /// The available RAM under which the least recently used parked model is ended.
    pub(super) ram_floor_mib: i64,
    /// The model shown while none is loaded; stands in for the first model (Python's `_front`).
    pub(super) front: Option<Arc<dyn RouterUnit>>,
    /// When the router was created (Python's `created`).
    pub(super) created: f64,
    /// The waiting requests, in arrival order (Python's `queue`).
    pub(super) queue: VecDeque<Arc<Turn>>,
    /// Granted requests that have not left (Python's `running`).
    pub(super) running: i64,
    /// The swap under way (Python's `swap`).
    pub(super) swap: Option<SwapUnderWay>,
    /// The active service being unloaded; holds its new turns and swaps (Python's `_unloading`).
    pub(super) unloading: Option<Arc<dyn RouterUnit>>,
    /// Reject arrivals during an external ownership transition (Python's `_sleep_control`).
    pub(super) sleep_control: bool,
    /// POST /pause: new requests are refused until POST /wake (Python's `paused`).
    pub(super) paused: bool,
    pub(super) pause_generation: usize,
    /// Swaps done since start (Python's `swaps`).
    pub(super) swaps: usize,
    /// A model's last load's failure, until one succeeds, by the model's identity
    /// (Python's `errors`).
    pub(super) errors: HashMap<usize, String>,
    pub(super) stopping: bool,
    /// The running requests, for answer now (Python's `live`).
    pub(super) live: LiveRequests,
    /// Each model's high-water marks since start, for /metrics (Python's `peaks`).
    pub(super) peaks: Peaks,
}
