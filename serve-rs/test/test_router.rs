use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The chat `run` seam's default: a unit that carries no service refuses a chat request the
/// way the Service's own refusals are worded — a client error, not a crash.
#[test]
fn the_chat_run_seam_default_refuses() {
    let unit = fake("no-service");
    let args = ChatRunArgs {
        prompt: crate::service_run::ChatPrompt::Ids(Vec::new()),
        thinking: false,
        tools: None,
        max_new: 100,
        sampling: None,
        cancel: Arc::new(crate::engine_control::WakeEvent::new()),
        force: None,
        session: None,
        live: None,
        stream_tools: false,
        pin_session: false,
        embeddings: None,
    };
    let result = unit.run(args, &mut |_| ServiceFlow::Continue);
    match result {
        Err(SoloFailure::Request(RequestError::Client(message))) => {
            assert_eq!(message, "this model cannot run a chat request");
        }
        Ok(()) => panic!("the default refuses the chat request"),
        Err(other) => panic!("the default refuses with a client error, got {other:?}"),
    }
}

// -- the fakes ---------------------------------------------------------

#[derive(Default)]
struct Knobs {
    reading: usize,
    expected_slots: Option<usize>,
    batch: usize,
}

/// The scripted control-command answers and the counters that record the fan-out (the Python
/// tests script `engine.vram`/`trim`/`trace`/`clear_cache` and count the calls). The
/// ownership commands (`wake`/`sleep`/`unload`) carry their scripted answers, the external
/// hold and the idle book here too.
#[derive(Default)]
struct Controls {
    vram: Option<Result<Value, ControlFailure>>,
    trim: Option<Result<Value, ControlFailure>>,
    trace: Option<Result<Value, ControlFailure>>,
    clear: Option<Result<Value, ControlFailure>>,
    reserve: Vec<Option<i64>>,
    vram_count: usize,
    trim_count: usize,
    trace_count: usize,
    clear_count: usize,
    wake: Option<Result<Outcome, ControlFailure>>,
    sleep: Option<Result<Outcome, ControlFailure>>,
    unload: Option<Result<Outcome, ControlFailure>>,
    wake_count: usize,
    sleep_count: usize,
    /// The `external` flag of each `sleep` call, in order.
    sleep_external: Vec<bool>,
    unload_count: usize,
    /// The `idle_for` of each `unload` call, in order.
    unload_idle: Vec<Option<f64>>,
    /// The external hold (Python's `svc.external_sleep`).
    external_sleep: bool,
    /// The engine cannot be unloaded (Python's `hasattr(engine, "unload")` failing).
    no_unload: bool,
    last_request_at: Option<f64>,
    started_at: f64,
    /// The scripted outcome of the next `load` calls; None loads successfully (Python's
    /// `replica.load()` raising is the worker's failure path).
    load_result: Option<Result<(), ServerFailure>>,
    /// The load outcome of the first `load` call, for the worker's failure tests.
    first_load_result: Option<Result<(), ServerFailure>>,
    // -- the swap worker's seams ----------------------------------------
    /// The scripted answer of `park`; None answers "unsupported" (Python's engine without
    /// the sleep command).
    park_answer: Option<String>,
    /// The scripted `park_need_mib`; None reads unreadable.
    park_need: Option<i64>,
    /// The scripted `held_mib`; None reads unreadable.
    park_held: Option<i64>,
    /// The scripted `park` failure (Python's `svc.park` raising fails the swap).
    park_err: Option<ServerFailure>,
    park_count: usize,
    /// The scripted `swap_out` outcome; None ends the engine (Python's `svc.swap_out()`).
    swap_out_result: Option<Result<(), ServerFailure>>,
    swap_out_count: usize,
    /// The engine is suspended (Python's `engine.asleep`).
    asleep: bool,
    // -- the peak sampler's seams ----------------------------------------
    /// The scripted `slot_stats`; None states an idle engine (Python's `Service.slot_stats()`).
    slot_stats: Option<SlotStats>,
    /// The scripted `kv_cells`; None states no tokens in use (Python's `Service.kv_cells()`).
    kv_cells: Option<KvCell>,
    /// The scripted `metrics` report; None reports nothing.
    metrics_report: Option<Value>,
}

struct FakeUnit {
    name: String,
    gpu_index: Option<i64>,
    gpu_indices: Option<Vec<i64>>,
    vision_card: Option<i64>,
    knobs: Mutex<Knobs>,
    controls: Mutex<Controls>,
    loaded: std::sync::atomic::AtomicBool,
    stopped: std::sync::atomic::AtomicBool,
    alive: std::sync::atomic::AtomicBool,
    load_count: AtomicUsize,
    stop_count: AtomicUsize,
    evict_count: AtomicUsize,
    /// The worker's tests share one event log to assert the ordering of the swap's commands
    /// (Python's `self.events` of `("start", model)` / `("end", model)` pairs).
    events: Option<Arc<Mutex<Vec<String>>>>,
}

fn fake(name: &str) -> Arc<FakeUnit> {
    Arc::new(FakeUnit {
        name: name.to_string(),
        gpu_index: None,
        gpu_indices: None,
        vision_card: None,
        knobs: Mutex::new(Knobs::default()),
        controls: Mutex::new(Controls::default()),
        loaded: std::sync::atomic::AtomicBool::new(false),
        stopped: std::sync::atomic::AtomicBool::new(false),
        alive: std::sync::atomic::AtomicBool::new(true),
        load_count: AtomicUsize::new(0),
        stop_count: AtomicUsize::new(0),
        evict_count: AtomicUsize::new(0),
        events: None,
    })
}

/// A fake that records its engine commands in `log` (the worker's ordering assertions).
fn fake_logged(name: &str, log: Arc<Mutex<Vec<String>>>) -> Arc<FakeUnit> {
    let mut unit = fake(name);
    let inner = Arc::get_mut(&mut unit).expect("the fake is not shared yet");
    inner.events = Some(log);
    unit
}

fn fake_on(name: &str, card: i64) -> Arc<FakeUnit> {
    let mut unit = fake(name);
    // `Arc` has no `DerefMut` in this toolchain; the unique borrow precedes sharing.
    let inner = Arc::get_mut(&mut unit).expect("the fake is not shared yet");
    inner.gpu_index = Some(card);
    inner.gpu_indices = Some(vec![card]);
    unit
}

impl FakeUnit {
    fn set_slots(&self, expected_slots: Option<usize>, batch: usize) {
        let mut knobs = self.knobs.lock().unwrap();
        knobs.expected_slots = expected_slots;
        knobs.batch = batch;
    }

    fn set_reading(&self, reading: usize) {
        self.knobs.lock().unwrap().reading = reading;
    }

    fn set_vram(&self, result: Result<Value, ControlFailure>) {
        self.controls.lock().unwrap().vram = Some(result);
    }

    fn set_trim(&self, result: Result<Value, ControlFailure>) {
        self.controls.lock().unwrap().trim = Some(result);
    }

    fn set_trace(&self, result: Result<Value, ControlFailure>) {
        self.controls.lock().unwrap().trace = Some(result);
    }

    fn set_clear(&self, result: Result<Value, ControlFailure>) {
        self.controls.lock().unwrap().clear = Some(result);
    }

    fn set_wake(&self, result: Result<Outcome, ControlFailure>) {
        self.controls.lock().unwrap().wake = Some(result);
    }

    fn set_sleep(&self, result: Result<Outcome, ControlFailure>) {
        self.controls.lock().unwrap().sleep = Some(result);
    }

    fn set_unload(&self, result: Result<Outcome, ControlFailure>) {
        self.controls.lock().unwrap().unload = Some(result);
    }

    /// The engine cannot be unloaded (Python's `hasattr(engine, "unload")` failing).
    fn set_no_unload(&self) {
        self.controls.lock().unwrap().no_unload = true;
    }

    fn set_last_request_at(&self, at: f64) {
        self.controls.lock().unwrap().last_request_at = Some(at);
    }

    fn set_started_at(&self, at: f64) {
        self.controls.lock().unwrap().started_at = at;
    }

    /// The scripted outcome of the `load` calls after the first (Python's `replica.load()`
    /// raising is the worker's failure path).
    fn set_load_result(&self, result: Result<(), ServerFailure>) {
        self.controls.lock().unwrap().load_result = Some(result);
    }

    /// The scripted outcome of the first `load` call only; later loads follow `set_load_result`.
    fn set_first_load_result(&self, result: Result<(), ServerFailure>) {
        self.controls.lock().unwrap().first_load_result = Some(result);
    }

    /// The scripted answer of `park` (Python's `svc.park`: "asleep", "not loaded", "busy",
    /// "no ram" or "unsupported").
    fn set_park(&self, answer: &str) {
        self.controls.lock().unwrap().park_answer = Some(answer.to_string());
    }

    fn set_park_need(&self, mib: i64) {
        self.controls.lock().unwrap().park_need = Some(mib);
    }

    fn set_park_held(&self, mib: i64) {
        self.controls.lock().unwrap().park_held = Some(mib);
    }

    fn set_park_err(&self, error: ServerFailure) {
        self.controls.lock().unwrap().park_err = Some(error);
    }

    /// The scripted `swap_out` outcome (Python's `svc.swap_out()` raising).
    fn set_swap_out_result(&self, result: Result<(), ServerFailure>) {
        self.controls.lock().unwrap().swap_out_result = Some(result);
    }
    fn set_slot_stats(&self, stats: SlotStats) {
        self.controls.lock().unwrap().slot_stats = Some(stats);
    }
    fn set_kv_cells(&self, cells: KvCell) {
        self.controls.lock().unwrap().kv_cells = Some(cells);
    }
    fn set_metrics_report(&self, report: Value) {
        self.controls.lock().unwrap().metrics_report = Some(report);
    }

    /// Record an engine command in the shared log, when the test gave one.
    fn record(&self, event: &str) {
        if let Some(log) = &self.events {
            log.lock().unwrap().push(event.to_string());
        }
    }
}

impl RouterUnit for FakeUnit {
    fn model(&self) -> String {
        self.name.clone()
    }
    fn gpu_indices(&self) -> Option<Vec<i64>> {
        self.gpu_indices.clone()
    }
    fn gpu_index(&self) -> Option<i64> {
        self.gpu_index
    }
    fn vision_card(&self) -> Option<i64> {
        self.vision_card
    }
    fn reading(&self) -> usize {
        self.knobs.lock().unwrap().reading
    }
    fn expected_slots(&self) -> Option<usize> {
        self.knobs.lock().unwrap().expected_slots
    }
    fn batch(&self) -> usize {
        self.knobs.lock().unwrap().batch
    }
    fn load(&self) -> Result<(), ServerFailure> {
        let count = self.load_count.fetch_add(1, Ordering::Relaxed);
        self.record(&format!("start:{}", self.name));
        let scripted = {
            let mut controls = self.controls.lock().unwrap();
            if count == 0 {
                controls.first_load_result.take()
            } else {
                controls.load_result.clone()
            }
        };
        if let Some(Err(error)) = scripted {
            // Python's `replica.load()` raises: the model stays unloaded.
            return Err(error);
        }
        self.loaded.store(true, Ordering::Relaxed);
        Ok(())
    }
    fn swap_out(&self) -> Result<(), ServerFailure> {
        let scripted = self.controls.lock().unwrap().swap_out_result.clone();
        if let Some(Err(error)) = scripted {
            // Python's `svc.swap_out()` raising: the engine stays up.
            return Err(error);
        }
        self.controls.lock().unwrap().swap_out_count += 1;
        self.loaded.store(false, Ordering::Relaxed);
        self.record(&format!("end:{}", self.name));
        Ok(())
    }
    fn park(&self, fits: &mut dyn FnMut() -> Option<String>) -> Result<String, ServerFailure> {
        // Python's `Service.sleep` consults the RAM check through `fits` before it sleeps.
        let _ = fits();
        let mut controls = self.controls.lock().unwrap();
        controls.park_count += 1;
        if let Some(error) = controls.park_err.clone() {
            return Err(error);
        }
        let answer = controls
            .park_answer
            .clone()
            .unwrap_or_else(|| "unsupported".to_string());
        if answer == "asleep" {
            controls.asleep = true;
        }
        drop(controls);
        if answer == "asleep" {
            self.loaded.store(false, Ordering::Relaxed);
        }
        self.record(&format!("park:{}", self.name));
        Ok(answer)
    }
    fn park_need_mib(&self) -> Option<i64> {
        self.controls.lock().unwrap().park_need
    }
    fn held_mib(&self) -> Option<i64> {
        self.controls.lock().unwrap().park_held
    }
    fn asleep(&self) -> bool {
        self.controls.lock().unwrap().asleep
    }
    fn set_load_kind(&self, kind: &str) {
        self.record(&format!("kind:{}:{}", self.name, kind));
    }
    fn stop(&self) {
        self.stopped.store(true, Ordering::Relaxed);
        self.stop_count.fetch_add(1, Ordering::Relaxed);
    }
    fn alive(&self) -> bool {
        self.alive.load(Ordering::Relaxed)
    }
    fn evict(&self) -> Result<(), String> {
        self.evict_count.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
    fn loaded(&self) -> bool {
        self.loaded.load(Ordering::Relaxed)
    }
    fn slot_stats(&self) -> SlotStats {
        self.controls
            .lock()
            .unwrap()
            .slot_stats
            .unwrap_or(SlotStats { total: 1, active: 0, queue_depth: 0 })
    }
    fn kv_cells(&self) -> KvCell {
        self.controls
            .lock()
            .unwrap()
            .kv_cells
            .unwrap_or(KvCell { used_tokens: 0, capacity_tokens: None })
    }
    fn metrics_report(&self, _include_slots: bool) -> Value {
        self.controls
            .lock()
            .unwrap()
            .metrics_report
            .clone()
            .unwrap_or_else(|| Value::Object(Map::new()))
    }
    fn vram(&self, _reserve_mib: Option<i64>) -> Result<Value, ControlFailure> {
        let mut controls = self.controls.lock().unwrap();
        controls.vram_count += 1;
        controls
            .vram
            .clone()
            .unwrap_or_else(|| Err(ControlFailure::Refused("this engine cannot resize its VRAM use".into())))
    }
    fn set_vram_reserve(&self, reserve_mib: Option<i64>) {
        self.controls.lock().unwrap().reserve.push(reserve_mib);
    }
    fn trim(&self) -> Result<Value, ControlFailure> {
        let mut controls = self.controls.lock().unwrap();
        controls.trim_count += 1;
        controls
            .trim
            .clone()
            .unwrap_or_else(|| Err(ControlFailure::Refused("this engine cannot trim its memory".into())))
    }
    fn trace(&self) -> Result<Value, ControlFailure> {
        let mut controls = self.controls.lock().unwrap();
        controls.trace_count += 1;
        controls
            .trace
            .clone()
            .unwrap_or_else(|| Err(ControlFailure::Refused("this engine cannot dump a trace".into())))
    }
    fn clear_cache(&self) -> Result<Value, ControlFailure> {
        let mut controls = self.controls.lock().unwrap();
        controls.clear_count += 1;
        controls
            .clear
            .clone()
            .unwrap_or_else(|| Err(ControlFailure::Refused("this engine has no conversation cache".into())))
    }
    fn wake(&self) -> Result<Outcome, ControlFailure> {
        let mut controls = self.controls.lock().unwrap();
        controls.wake_count += 1;
        let answer = controls.wake.clone().unwrap_or_else(|| Ok(plain("awake")));
        // Python's Service.wake releases the external hold and loads the model on success.
        if let Ok(outcome) = &answer {
            if outcome.status == "awake" {
                controls.external_sleep = false;
                self.loaded.store(true, Ordering::Relaxed);
            }
        }
        answer
    }
    fn sleep(&self, external: bool) -> Result<Outcome, ControlFailure> {
        let mut controls = self.controls.lock().unwrap();
        controls.sleep_count += 1;
        controls.sleep_external.push(external);
        let answer = controls.sleep.clone().unwrap_or_else(|| Ok(plain("asleep")));
        // Python's Service.sleep sets the external hold when it succeeds and `external` holds.
        if external {
            if let Ok(outcome) = &answer {
                if outcome.status == "asleep" {
                    controls.external_sleep = true;
                }
            }
        }
        answer
    }
    fn unload(&self, idle_for: Option<f64>) -> Result<Outcome, ControlFailure> {
        let mut controls = self.controls.lock().unwrap();
        controls.unload_count += 1;
        controls.unload_idle.push(idle_for);
        let answer = controls.unload.clone().unwrap_or_else(|| Ok(plain("unloaded")));
        // Python's Service.unload stops the engine: the model is no longer loaded.
        if let Ok(outcome) = &answer {
            if outcome.status == "unloaded" || outcome.status == "not loaded" {
                self.loaded.store(false, Ordering::Relaxed);
            }
        }
        answer
    }
    fn supports_unload(&self) -> bool {
        !self.controls.lock().unwrap().no_unload
    }
    fn external_sleep(&self) -> bool {
        self.controls.lock().unwrap().external_sleep
    }
    fn set_external_sleep(&self, held: bool) {
        self.controls.lock().unwrap().external_sleep = held;
    }
    fn last_request_at(&self) -> Option<f64> {
        self.controls.lock().unwrap().last_request_at
    }
    fn started_at(&self) -> f64 {
        self.controls.lock().unwrap().started_at
    }
}

fn as_unit(unit: &Arc<FakeUnit>) -> Arc<dyn RouterUnit> {
    unit.clone()
}

/// The harness clock: Python's `Router.clock`, which the tests set.
struct Clock(Arc<Mutex<f64>>);

impl Clock {
    fn new(start: f64) -> Arc<Self> {
        Arc::new(Self(Arc::new(Mutex::new(start))))
    }
    fn set(&self, value: f64) {
        *self.0.lock().unwrap() = value;
    }
}

fn clock_of(clock: &Clock) -> Arc<dyn Fn() -> f64 + Send + Sync> {
    let inner = clock.0.clone();
    Arc::new(move || *inner.lock().unwrap())
}

struct Harness {
    router: Arc<Router>,
    clock: Arc<Clock>,
}

fn harness(units: &[Arc<FakeUnit>], config: RouterConfig) -> Harness {
    let clock = Clock::new(1000.0);
    let services: Vec<Arc<dyn RouterUnit>> = units.iter().map(|u| as_unit(u)).collect();
    let router = Router::with_clock(services, config, Some(clock_of(&clock))).unwrap();
    // The tests drive `next_swap`/`grant_batch` by hand (the `complete_load` helper), so the
    // worker thread stays parked until a worker's own test switches it on.
    router.set_worker_enabled(false);
    Harness { router, clock }
}

impl Harness {
    /// Mimic the worker's success half (Python's `Router._run`): the model joins the loaded
    /// set and its queued turns are granted.
    fn complete_load(&self, svc: &Arc<FakeUnit>) {
        let mut state = self.router.state.lock().unwrap();
        let unit = as_unit(svc);
        if !state.active.iter().any(|s| unit_eq(s, &unit)) {
            state.active.push(unit.clone());
        }
        state.grant_batch(&unit);
        self.router.notify();
    }
}

fn in_flight(h: &Harness, unit: &Arc<FakeUnit>) -> i64 {
    let state = h.router.state.lock().unwrap();
    state.in_flight.get(&unit_key(&as_unit(unit))).copied().unwrap_or(0)
}

fn queued_count(h: &Harness) -> usize {
    h.router.state.lock().unwrap().queue.len()
}

fn replica_of(turn: &Arc<Turn>) -> String {
    turn.live.lock().unwrap().replica.model()
}

fn generation_opts<'a>(session: Option<&'a str>, prefix: &'a str) -> JoinOpts<'a> {
    JoinOpts {
        generation: true,
        session,
        prefix,
        ..JoinOpts::default()
    }
}

// -- the existing head's tests (kept verbatim) -------------------------

#[test]
fn the_shared_prefix_is_found_past_the_incidental_floor() {
    // An exact match is the whole length.
    assert_eq!(prefix_length("hello", "hello"), 5);
    // Both shorter than the 32-char floor and unequal: no hint.
    assert_eq!(prefix_length("ab", "ac"), 0);
    assert_eq!(prefix_length("ab", "ab"), 2); // exact, under the floor
                                             // A long shared prefix, diverging at the end.
    let shared = "a".repeat(50);
    assert_eq!(prefix_length(&format!("{shared}X"), &format!("{shared}Y")), 50);
    // A prompt that is a strict prefix of the previous one.
    assert_eq!(prefix_length(&shared, &format!("{shared}extra")), 50);
    // Diverging before the floor: no hint.
    assert_eq!(prefix_length(&format!("a{shared}"), &format!("b{shared}")), 0);
    // The floor itself: exactly 32 shared chars is a hint.
    let thirty_two = "z".repeat(32);
    assert_eq!(prefix_length(&format!("{thirty_two}X"), &format!("{thirty_two}Y")), 32);
}

#[test]
fn prefix_length_counts_code_points_not_bytes() {
    // Python indexes by code point: a multi-byte character shares a code-point prefix whose
    // byte length would differ. 40 code points of `é` (80 bytes) share 40, not 80.
    let a = "é".repeat(40);
    let b = format!("{a}x");
    assert_eq!(prefix_length(&a, &b), 40);
}

#[test]
fn gib_words_a_mib_figure_as_gibi() {
    assert_eq!(gib(1024), "1.0 GiB");
    assert_eq!(gib(1536), "1.5 GiB");
    assert_eq!(gib(0), "0.0 GiB");
    assert_eq!(gib(76800), "75.0 GiB");
    // A half lands on the even digit, as Python's banker's rounding does (0.25 -> 0.2).
    assert_eq!(gib(256), "0.2 GiB");
    assert_eq!(gib(768), "0.8 GiB");
}

#[test]
fn a_failed_load_names_the_model_and_keeps_the_error_kind() {
    // An EngineStartError keeps its log; the fresh copy is not yet shown.
    let start = ServerFailure::EngineStartError {
        message: "kv-pool full".into(),
        log: Some("/x/engine.log".into()),
        shown: true,
    };
    let failed = load_failure("B", &start);
    assert_eq!(failed.message(), "B did not load: kv-pool full");
    assert_eq!(failed.log(), Some("/x/engine.log"));
    assert!(!failed.shown());

    // GpuBusy and EngineStuck keep their kind.
    let busy = load_failure("B", &ServerFailure::GpuBusy("no vram".into()));
    assert!(matches!(busy, ServerFailure::GpuBusy(_)));
    assert_eq!(busy.message(), "B did not load: no vram");
    let stuck = load_failure("B", &ServerFailure::EngineStuck("still releasing".into()));
    assert!(matches!(stuck, ServerFailure::EngineStuck(_)));
    assert_eq!(stuck.message(), "B did not load: still releasing");

    // Anything else becomes an EngineDied.
    let died = load_failure("B", &ServerFailure::EngineDied("boom".into()));
    assert!(matches!(died, ServerFailure::EngineDied(_)));
    assert_eq!(died.message(), "B did not load: boom");
    let paused = load_failure("B", &ServerFailure::ServerPaused("paused".into()));
    assert!(matches!(paused, ServerFailure::EngineDied(_)));
    assert_eq!(paused.message(), "B did not load: paused");
}

// -- the turn rules ----------------------------------------------------

#[test]
fn the_session_key_is_python_blake2b_at_sixteen_bytes() {
    // hashlib.blake2b(b"sess-1", digest_size=16).hexdigest()
    let key = session_key("sess-1");
    assert_eq!(key.len(), SESSION_KEY_BYTES);
    let hex: String = key.iter().map(|byte| format!("{byte:02x}")).collect();
    assert_eq!(hex, "d7cbc36ebc58669e756dd3df2afa9cc4");
    let empty: String = session_key("")
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    assert_eq!(empty, "cae66941d9efbd404e4d88758ea67670");
}

#[test]
fn a_lone_service_is_granted_at_once() {
    // test_a_lone_service_never_queues: the only model is loaded from the start.
    let a = fake("A");
    let h = harness(&[a.clone()], RouterConfig::default());
    assert_eq!(h.router.loaded_models().len(), 1);
    let turn = h.router.join(&as_unit(&a), &generation_opts(None, ""));
    assert_eq!(turn.live.lock().unwrap().state, TurnState::Granted);
    assert_eq!(queued_count(&h), 0);
    assert_eq!(in_flight(&h, &a), 1);
    assert!(h.router.wait(&turn, Some(0.0)).unwrap());
    h.router.leave(&turn);
    assert_eq!(in_flight(&h, &a), 0);
}

#[test]
fn a_full_queue_refuses_and_counts_the_refusal() {
    let a = fake("A");
    let b = fake("B");
    let config = RouterConfig {
        max_queue: 1,
        ..RouterConfig::default()
    };
    let h = harness(&[a.clone(), b.clone()], config);
    let first = h.router.join(&as_unit(&a), &generation_opts(None, ""));
    // No model is loaded: the request queues behind the swap it would start.
    assert_eq!(first.live.lock().unwrap().state, TurnState::Waiting);
    let second = h.router.join(&as_unit(&b), &generation_opts(None, ""));
    let live = second.live.lock().unwrap();
    assert_eq!(live.state, TurnState::Failed);
    assert!(matches!(live.error, Some(ServerFailure::QueueFull(_))));
    assert_eq!(
        live.error.as_ref().unwrap().message(),
        "1 requests are waiting already (max-queue); try again shortly"
    );
    assert_eq!(h.router.state.lock().unwrap().refused.full, 1);
}

#[test]
fn stopping_paused_and_gpu_held_refuse_new_turns() {
    let a = fake("A");
    let h = harness(&[a.clone()], RouterConfig::default());
    {
        let mut state = h.router.state.lock().unwrap();
        state.paused = true;
    }
    let turn = h.router.join(&as_unit(&a), &generation_opts(None, ""));
    assert!(matches!(
        turn.live.lock().unwrap().error,
        Some(ServerFailure::ServerPaused(_))
    ));
    {
        let mut state = h.router.state.lock().unwrap();
        state.paused = false;
        state.slept.push(as_unit(&a));
    }
    let turn = h.router.join(&as_unit(&a), &generation_opts(None, ""));
    assert!(matches!(
        turn.live.lock().unwrap().error,
        Some(ServerFailure::GpuBusy(_))
    ));
    {
        let mut state = h.router.state.lock().unwrap();
        state.slept.clear();
        state.stopping = true;
    }
    let turn = h.router.join(&as_unit(&a), &generation_opts(None, ""));
    let live = turn.live.lock().unwrap();
    assert!(matches!(live.error, Some(ServerFailure::EngineDied(_))));
    assert_eq!(live.error.as_ref().unwrap().message(), "the server is stopping");
}

#[test]
fn poll_s_caps_at_the_remaining_queue_time() {
    let a = fake("A");
    let config = RouterConfig {
        queue_timeout: 5.0,
        ..RouterConfig::default()
    };
    let h = harness(&[a.clone()], config);
    let turn = h.router.join(&as_unit(&a), &generation_opts(None, ""));
    // The turn arrived at 1000; its queue time ends at 1005.
    assert_eq!(h.router.poll_s(&turn, 10.0), 5.0);
    h.clock.set(1003.0);
    assert_eq!(h.router.poll_s(&turn, 10.0), 2.0);
    h.clock.set(1006.0);
    assert_eq!(h.router.poll_s(&turn, 10.0), 0.0);
    // Without a queue timeout the poll interval is the caller's.
    let plain = harness(&[a.clone()], RouterConfig::default());
    let other = plain.router.join(&as_unit(&a), &generation_opts(None, ""));
    assert_eq!(plain.router.poll_s(&other, 7.5), 7.5);
}

#[test]
fn check_timeout_leaves_the_queue_once_and_raises() {
    let a = fake("A");
    let b = fake("B");
    let config = RouterConfig {
        queue_timeout: 5.0,
        ..RouterConfig::default()
    };
    let h = harness(&[a.clone(), b.clone()], config);
    let turn = h.router.join(&as_unit(&a), &generation_opts(None, ""));
    assert_eq!(turn.live.lock().unwrap().state, TurnState::Waiting);
    h.clock.set(1004.0);
    assert!(h.router.check_timeout(&turn).is_ok()); // not yet: 4 s < 5 s
    h.clock.set(1005.0);
    let error = h.router.check_timeout(&turn).unwrap_err();
    assert!(matches!(error, ServerFailure::QueueTimeout(_)));
    assert_eq!(
        error.message(),
        "the request waited 5 s for A (queue-timeout); try again shortly"
    );
    assert_eq!(turn.live.lock().unwrap().state, TurnState::Left);
    assert_eq!(queued_count(&h), 0);
    assert_eq!(h.router.state.lock().unwrap().refused.timeout, 1);
    // Once left, a second check does not raise again.
    assert!(h.router.check_timeout(&turn).is_ok());
    // A turn granted meanwhile goes on: its time is not answered.
    let queued = h.router.join(&as_unit(&b), &generation_opts(None, ""));
    h.clock.set(1010.0);
    h.complete_load(&b);
    assert_eq!(queued.live.lock().unwrap().state, TurnState::Granted);
    assert!(h.router.check_timeout(&queued).is_ok());
    assert_eq!(queued.live.lock().unwrap().state, TurnState::Granted);
}

#[test]
fn victims_are_the_card_conflicts_then_the_least_recently_used_idle() {
    let a = fake_on("A", 0);
    let b = fake_on("B", 1);
    let c = fake_on("C", 0); // needs A's card
    let d = fake_on("D", 5); // needs no card of the loaded ones
    let config = RouterConfig {
        max_loaded: 2,
        ..RouterConfig::default()
    };
    let h = harness(&[a.clone(), b.clone(), c.clone(), d.clone()], config);
    {
        let mut state = h.router.state.lock().unwrap();
        state.active.push(as_unit(&a));
        state.active.push(as_unit(&b));
    }
    // A card conflict ends the model on the card, whatever the recency.
    let victims = h.router.state.lock().unwrap().victims_of(&as_unit(&c));
    assert_eq!(victims.len(), 1);
    assert_eq!(victims[0].model(), "A");
    // The count is full: the least recently used idle one goes (A is first = LRU).
    let victims = h.router.state.lock().unwrap().victims_of(&as_unit(&d));
    assert_eq!(victims.len(), 1);
    assert_eq!(victims[0].model(), "A");
    // A busy LRU one stays: the idle one after it goes.
    h.router
        .state
        .lock()
        .unwrap()
        .busy
        .insert(unit_key(&as_unit(&a)), 1);
    let victims = h.router.state.lock().unwrap().victims_of(&as_unit(&d));
    assert_eq!(victims.len(), 1);
    assert_eq!(victims[0].model(), "B");
    // With none idle, the busy one goes and drains.
    h.router
        .state
        .lock()
        .unwrap()
        .busy
        .insert(unit_key(&as_unit(&b)), 1);
    let victims = h.router.state.lock().unwrap().victims_of(&as_unit(&d));
    assert_eq!(victims.len(), 1);
    assert_eq!(victims[0].model(), "A");
}

#[test]
fn held_back_answers_the_turn_rule() {
    let a = fake_on("A", 0);
    let b = fake_on("B", 0); // shares A's card
    let config = RouterConfig::default(); // max_loaded 1
    let h = harness(&[a.clone(), b.clone()], config);
    {
        let mut state = h.router.state.lock().unwrap();
        state.active.push(as_unit(&a));
    }
    // Not loaded: held back.
    assert!(h.router.state.lock().unwrap().held_back(&as_unit(&b)));
    // Being unloaded: held back.
    {
        let mut state = h.router.state.lock().unwrap();
        state.unloading = Some(as_unit(&a));
    }
    assert!(h.router.state.lock().unwrap().held_back(&as_unit(&a)));
    {
        let mut state = h.router.state.lock().unwrap();
        state.unloading = None;
        state.swap = Some(SwapUnderWay {
            svc: as_unit(&b),
            from: None,
            victims: vec![as_unit(&a)],
            phase: "unloading".to_string(),
            since: 1000.0,
        });
    }
    // A swap's victim: held back.
    assert!(h.router.state.lock().unwrap().held_back(&as_unit(&a)));
    {
        let mut state = h.router.state.lock().unwrap();
        state.swap = None;
    }
    // With one model loaded at a time, a queued request for B (sharing A's card) needs A
    // gone, so A waits behind it.
    let _queued_b = h.router.join(&as_unit(&b), &generation_opts(None, ""));
    assert!(h.router.state.lock().unwrap().held_back(&as_unit(&a)));
    // A model that is not loaded is held back whatever its queue.
    assert!(h.router.state.lock().unwrap().held_back(&as_unit(&b)));

    // A loaded model with its own waiting request goes ahead of any swap. With a queue limit
    // a second generation for the loaded model waits for a slot instead of going at once.
    let a2 = fake_on("A2", 3);
    let config = RouterConfig {
        max_loaded: 3,
        max_queue: 2,
        ..RouterConfig::default()
    };
    let h = harness(&[a2.clone()], config);
    let first = h.router.join(&as_unit(&a2), &generation_opts(None, ""));
    assert!(h.router.wait(&first, Some(0.0)).unwrap());
    let second = h.router.join(&as_unit(&a2), &generation_opts(None, ""));
    assert_eq!(second.live.lock().unwrap().state, TurnState::Waiting);
    assert!(!h.router.state.lock().unwrap().held_back(&as_unit(&a2)));
    h.router.leave(&second);
}

#[test]
fn a_pool_rotates_new_sessions_and_keeps_followups_sticky() {
    // test_serial_new_sessions_alternate_idle_replicas.
    let p = fake_on("P", 0);
    let r = fake_on("R", 1);
    let config = RouterConfig {
        pools: vec![(as_unit(&p), vec![as_unit(&p), as_unit(&r)])],
        ..RouterConfig::default()
    };
    let h = harness(&[p.clone()], config);
    h.complete_load(&p);
    let visit = |session: &str| -> Arc<Turn> {
        let turn = h.router.join(&as_unit(&p), &generation_opts(Some(session), ""));
        assert!(h.router.wait(&turn, Some(0.0)).unwrap());
        turn
    };
    let s1 = visit("s1");
    assert_eq!(replica_of(&s1), "P");
    h.router.leave(&s1);
    let s2 = visit("s2");
    assert_eq!(replica_of(&s2), "R");
    h.router.leave(&s2);
    // A sticky follow-up must not advance the cursor.
    let again = visit("s1");
    assert_eq!(replica_of(&again), "P");
    h.router.leave(&again);
    let s3 = visit("s3");
    assert_eq!(replica_of(&s3), "P");
    h.router.leave(&s3);
    let again2 = visit("s2");
    assert_eq!(replica_of(&again2), "R");
    h.router.leave(&again2);
    let s4 = visit("s4");
    assert_eq!(replica_of(&s4), "R");
    h.router.leave(&s4);
}

#[test]
fn a_session_keeps_its_replica_and_spreads_when_full() {
    // test_session_follows_its_replica_and_spreads_when_full.
    let p = fake_on("P", 0);
    let r = fake_on("R", 1);
    let config = RouterConfig {
        pools: vec![(as_unit(&p), vec![as_unit(&p), as_unit(&r)])],
        ..RouterConfig::default()
    };
    let h = harness(&[p.clone()], config);
    h.complete_load(&p);
    let join_session = |session: Option<&str>| {
        h.router
            .join(&as_unit(&p), &generation_opts(session, ""))
    };
    let busy = join_session(None);
    assert!(h.router.wait(&busy, Some(0.0)).unwrap());
    assert_eq!(replica_of(&busy), "P"); // both idle: the tie goes to the first
    let first = join_session(Some("conversation"));
    assert!(h.router.wait(&first, Some(0.0)).unwrap());
    assert_eq!(replica_of(&first), "R"); // P busy, R idle: the session starts there
    h.router.leave(&busy);
    let spread = join_session(Some("conversation"));
    assert!(h.router.wait(&spread, Some(0.0)).unwrap());
    assert_eq!(replica_of(&spread), "P"); // R full, P idle: the turn spreads
    let queued = join_session(Some("conversation"));
    assert!(!h.router.wait(&queued, Some(0.2)).unwrap()); // both full: it waits on neither
    h.router.leave(&spread);
    h.complete_load(&p); // the worker grants the queued turn once P frees
    assert!(h.router.wait(&queued, Some(0.0)).unwrap());
    assert_eq!(replica_of(&queued), "P"); // the warm card frees: the session goes back
    let later = join_session(Some("conversation"));
    assert!(!h.router.wait(&later, Some(0.2)).unwrap()); // both full again
    h.router.leave(&first);
    h.complete_load(&p);
    assert!(h.router.wait(&later, Some(0.0)).unwrap());
    assert_eq!(replica_of(&later), "R"); // the other card frees: the turn takes it
    h.router.leave(&queued);
    h.router.leave(&later);
    let followup = join_session(Some("conversation"));
    assert!(h.router.wait(&followup, Some(0.0)).unwrap());
    assert_eq!(replica_of(&followup), "R"); // idle again: the session stays where it ran
    h.router.leave(&followup);
}

#[test]
fn a_prompt_head_follows_its_replica_when_it_has_room() {
    // test_anonymous_followup_uses_longest_prompt_prefix (the first half).
    let p = fake_on("P", 0);
    let r = fake_on("R", 1);
    p.set_slots(None, 3);
    r.set_slots(None, 3);
    let config = RouterConfig {
        pools: vec![(as_unit(&p), vec![as_unit(&p), as_unit(&r)])],
        ..RouterConfig::default()
    };
    let h = harness(&[p.clone()], config);
    h.complete_load(&p);
    let shared = "System prompt shared by multiple conversations. ";
    let join_prefix = |prefix: &str| {
        let turn = h.router.join(&as_unit(&p), &generation_opts(None, prefix));
        assert!(h.router.wait(&turn, Some(0.0)).unwrap());
        turn
    };
    let other = join_prefix(&format!("{shared}Explain the surface of Venus."));
    assert_eq!(replica_of(&other), "P");
    let busy = join_prefix("Unrelated question about an operating system.");
    assert_eq!(replica_of(&busy), "R");
    let more = join_prefix("What is the average depth of the Pacific?");
    assert_eq!(replica_of(&more), "P");
    let first = join_prefix(&format!("{shared}Explain the rings of Saturn."));
    // A replica with room keeps the shared prefix's turn though its sibling is less busy.
    assert_eq!(replica_of(&first), "P");
    for turn in [&other, &busy, &more, &first] {
        h.router.leave(turn);
    }
}

#[test]
fn a_turn_avoids_a_replica_reading_a_prompt() {
    // test_turn_avoids_a_replica_reading_a_prompt.
    let p = fake_on("P", 0);
    let r = fake_on("R", 1);
    p.set_slots(None, 2);
    r.set_slots(None, 2);
    let config = RouterConfig {
        pools: vec![(as_unit(&p), vec![as_unit(&p), as_unit(&r)])],
        ..RouterConfig::default()
    };
    let h = harness(&[p.clone()], config);
    h.complete_load(&p);
    let named = h.router.join(&as_unit(&p), &generation_opts(Some("conversation"), ""));
    assert!(h.router.wait(&named, Some(0.0)).unwrap());
    assert_eq!(replica_of(&named), "P");
    let seed = h.router.join(
        &as_unit(&p),
        &generation_opts(None, "A long system prompt. First question."),
    );
    assert!(h.router.wait(&seed, Some(0.0)).unwrap());
    assert_eq!(replica_of(&seed), "R");
    p.set_reading(1);
    let fresh = h.router.join(&as_unit(&p), &generation_opts(None, ""));
    assert!(h.router.wait(&fresh, Some(0.0)).unwrap());
    // Equal load, the primary reads a prompt: the other card takes it.
    assert_eq!(replica_of(&fresh), "R");
    h.router.leave(&fresh);
    let followup = h.router.join(&as_unit(&p), &generation_opts(Some("conversation"), ""));
    assert!(h.router.wait(&followup, Some(0.0)).unwrap());
    // A session keeps its card while that card reads.
    assert_eq!(replica_of(&followup), "P");
    h.router.leave(&followup);
    p.set_reading(0);
    r.set_reading(1);
    let hinted = h.router.join(
        &as_unit(&p),
        &generation_opts(None, "A long system prompt. First question. Second question."),
    );
    assert!(h.router.wait(&hinted, Some(0.0)).unwrap());
    // A prompt head does not hold a turn behind a read.
    assert_eq!(replica_of(&hinted), "P");
    for turn in [&named, &seed, &hinted] {
        h.router.leave(turn);
    }
}

#[test]
fn a_replica_with_room_keeps_its_session() {
    // test_replica_with_room_keeps_its_requests.
    let p = fake_on("P", 0);
    let r = fake_on("R", 1);
    p.set_slots(None, 3);
    r.set_slots(None, 3);
    let config = RouterConfig {
        pools: vec![(as_unit(&p), vec![as_unit(&p), as_unit(&r)])],
        ..RouterConfig::default()
    };
    let h = harness(&[p.clone()], config);
    h.complete_load(&p);
    let mut turns = Vec::new();
    for _ in 0..4 {
        let turn = h.router.join(&as_unit(&p), &generation_opts(Some("conversation"), ""));
        assert!(h.router.wait(&turn, Some(0.0)).unwrap());
        turns.push(turn);
    }
    let landed: Vec<String> = turns
        .iter()
        .map(|turn| {
            let live = turn.live.lock().unwrap();
            live.replica.model()
        })
        .collect();
    assert_eq!(landed, vec!["P", "P", "P", "R"]); // full now, the sibling idle: it spreads
    for turn in &turns {
        h.router.leave(turn);
    }
}

#[test]
fn uneven_replicas_fill_by_share() {
    // test_uneven_replicas_fill_by_share: "max-running": "4,2" — the smaller replica takes
    // a third of the work and not half.
    let p = fake_on("P", 0);
    let r = fake_on("R", 1);
    p.set_slots(None, 4);
    r.set_slots(None, 2);
    let config = RouterConfig {
        pools: vec![(as_unit(&p), vec![as_unit(&p), as_unit(&r)])],
        ..RouterConfig::default()
    };
    let h = harness(&[p.clone()], config);
    h.complete_load(&p);
    let mut turns = Vec::new();
    for _ in 0..6 {
        let turn = h.router.join(&as_unit(&p), &generation_opts(None, ""));
        assert!(h.router.wait(&turn, Some(0.0)).unwrap());
        turns.push(turn);
    }
    let landed: Vec<String> = turns
        .iter()
        .map(|turn| {
            let live = turn.live.lock().unwrap();
            live.replica.model()
        })
        .collect();
    assert_eq!(landed.iter().filter(|model| *model == "P").count(), 4);
    assert_eq!(landed.iter().filter(|model| *model == "R").count(), 2);
    assert_eq!(landed[0], "P"); // both idle: the tie goes to the one with more slots
    for turn in &turns {
        h.router.leave(turn);
    }
}

#[test]
fn a_full_pool_still_takes_non_generations_and_grants_in_order() {
    // test_full_pool_allows_non_generation_while_generations_wait_in_order.
    let p = fake_on("P", 0);
    let r = fake_on("R", 1);
    let config = RouterConfig {
        pools: vec![(as_unit(&p), vec![as_unit(&p), as_unit(&r)])],
        max_queue: 2,
        ..RouterConfig::default()
    };
    let h = harness(&[p.clone()], config);
    h.complete_load(&p);
    let first = h.router.join(&as_unit(&p), &generation_opts(None, ""));
    assert!(h.router.wait(&first, Some(0.0)).unwrap());
    let second = h.router.join(&as_unit(&p), &generation_opts(None, ""));
    assert!(h.router.wait(&second, Some(0.0)).unwrap());
    let queued = h.router.join(&as_unit(&p), &generation_opts(None, ""));
    assert!(!h.router.wait(&queued, Some(0.1)).unwrap()); // both full
    let other = h.router.join(&as_unit(&p), &JoinOpts::default());
    // The worker's batch grants the non-generation past the full generations.
    h.complete_load(&p);
    assert!(h.router.wait(&other, Some(0.0)).unwrap());
    h.router.leave(&other);
    let later = h.router.join(&as_unit(&p), &generation_opts(None, ""));
    assert_eq!(queued_count(&h), 2); // queued + later wait
    h.router.leave(&second);
    h.complete_load(&p);
    assert!(h.router.wait(&queued, Some(0.0)).unwrap());
    assert_eq!(
        replica_of(&queued),
        replica_of(&second) // the freed slot's replica takes the queued turn
    );
    assert_eq!(queued_count(&h), 1); // later still waits
    h.router.leave(&first);
    h.complete_load(&p);
    assert!(h.router.wait(&later, Some(0.0)).unwrap());
    for turn in [&queued, &later] {
        h.router.leave(turn);
    }
}

#[test]
fn fail_batch_fails_its_turns_and_leaves_the_others() {
    let a = fake("A");
    let b = fake("B");
    let h = harness(&[a.clone(), b.clone()], RouterConfig::default());
    let ta = h.router.join(&as_unit(&a), &generation_opts(None, ""));
    let tb = h.router.join(&as_unit(&b), &generation_opts(None, ""));
    let failure = load_failure("A", &ServerFailure::EngineDied("kv-pool full".into()));
    {
        let mut state = h.router.state.lock().unwrap();
        state.fail_batch(&as_unit(&a), &failure);
    }
    assert_eq!(ta.live.lock().unwrap().state, TurnState::Failed);
    assert_eq!(
        ta.live.lock().unwrap().error.as_ref().unwrap().message(),
        "A did not load: kv-pool full"
    );
    assert_eq!(tb.live.lock().unwrap().state, TurnState::Waiting);
    assert_eq!(queued_count(&h), 1);
    // The failed turn is out of the queue; the model's next request tries again.
    let again = h.router.join(&as_unit(&a), &generation_opts(None, ""));
    assert_eq!(again.live.lock().unwrap().state, TurnState::Waiting); // A still not loaded
    h.router.leave(&tb);
}

#[test]
fn next_swap_returns_the_head_and_its_idle_victims() {
    let a = fake_on("A", 0);
    let b = fake_on("B", 0);
    let h = harness(&[a.clone(), b.clone()], RouterConfig::default());
    {
        let mut state = h.router.state.lock().unwrap();
        state.active.push(as_unit(&a));
    }
    let queued = h.router.join(&as_unit(&b), &generation_opts(None, ""));
    // A's turn is idle: the swap may start and ends A.
    let (head, victims) = h.router.state.lock().unwrap().next_swap().expect("a swap");
    assert_eq!(head.model(), "B");
    assert_eq!(victims.len(), 1);
    assert_eq!(victims[0].model(), "A");
    // A busy victim holds the swap.
    h.router
        .state
        .lock()
        .unwrap()
        .busy
        .insert(unit_key(&as_unit(&a)), 1);
    assert!(h.router.state.lock().unwrap().next_swap().is_none());
    // An unloading model holds it too.
    h.router.state.lock().unwrap().busy.insert(unit_key(&as_unit(&a)), 0);
    h.router.state.lock().unwrap().unloading = Some(as_unit(&a));
    assert!(h.router.state.lock().unwrap().next_swap().is_none());
    h.router.state.lock().unwrap().unloading = None;
    assert!(h.router.state.lock().unwrap().next_swap().is_some());
    h.router.leave(&queued);
}

#[test]
fn leave_releases_the_granted_place() {
    let a = fake("A");
    let h = harness(&[a.clone()], RouterConfig::default());
    // A forced generation holds its place in flight until the whole turn ends.
    let turn = h.router.join(
        &as_unit(&a),
        &JoinOpts {
            generation: true,
            forced: true,
            ..JoinOpts::default()
        },
    );
    assert!(h.router.wait(&turn, Some(0.0)).unwrap());
    {
        let state = h.router.state.lock().unwrap();
        assert_eq!(state.running, 1);
        assert_eq!(state.busy.get(&unit_key(&as_unit(&a))).copied(), Some(1));
        assert_eq!(state.in_flight.get(&unit_key(&as_unit(&a))).copied(), Some(1));
        assert_eq!(
            state.forced_in_flight.get(&unit_key(&as_unit(&a))).copied(),
            Some(1)
        );
    }
    h.router.leave(&turn);
    {
        let state = h.router.state.lock().unwrap();
        assert_eq!(state.running, 0);
        assert_eq!(state.busy.get(&unit_key(&as_unit(&a))).copied(), Some(0));
        assert_eq!(state.in_flight.get(&unit_key(&as_unit(&a))).copied(), Some(0));
        assert_eq!(
            state.forced_in_flight.get(&unit_key(&as_unit(&a))).copied(),
            Some(0)
        );
    }
    assert_eq!(turn.live.lock().unwrap().state, TurnState::Left);
    // A waiting turn leaves the queue.
    let b = fake("B"); // not a configured service: its requests queue
    let waiting = h.router.join(&as_unit(&b), &generation_opts(None, ""));
    assert_eq!(queued_count(&h), 1);
    h.router.leave(&waiting);
    assert_eq!(queued_count(&h), 0);
    assert_eq!(waiting.live.lock().unwrap().state, TurnState::Left);
}

#[test]
fn a_promoted_waiter_is_woken_by_the_grant_itself() {
    // 5.2: when a running turn leaves, the worker promotes the queued turn through
    // `next_swap` -> `grant_batch`. Python's `_grant_batch` notifies inside itself
    // (router.py:820), so the promoted request's waiter wakes at once. Rust's
    // `grant_batch` sits on `RouterState`, which cannot reach the condvar, so its caller
    // must notify; when the worker does not, the waiter only notices at its next poll
    // beat. Whether the leaving turn's own notify happens to wake the waiter before the
    // worker grants is scheduling-dependent, so one sample proves little: run several
    // promote cycles and require every one to wake promptly.
    let samples = 7usize;
    let waiter_settle = std::time::Duration::from_millis(50);
    let main_settle = std::time::Duration::from_millis(90);
    let wait_poll = 0.6f64;
    let prompt_latency = std::time::Duration::from_millis(300);

    for cycle in 0..samples {
        let a = fake("A");
        let config = RouterConfig {
            // A generation then waits for a slot instead of always finding one, so the
            // second turn genuinely queues behind the first (Python's `max_queue`).
            max_queue: 8,
            ..RouterConfig::default()
        };
        let h = worker_harness(&[a.clone()], config);
        let unit = as_unit(&a);

        // The first generation takes the model's only slot; the second queues behind it.
        let first = h.router.join(&unit, &generation_opts(None, ""));
        assert!(
            h.router.wait(&first, Some(0.0)).unwrap(),
            "cycle {cycle}: the first turn is granted"
        );
        let second = h.router.join(&unit, &generation_opts(None, ""));
        assert!(
            !h.router.wait(&second, Some(0.0)).unwrap(),
            "cycle {cycle}: the second turn queues behind the first"
        );

        // The waiter blocks the way the handler's does, on a poll it would otherwise sit on.
        let t0 = std::time::Instant::now();
        let (tx, rx) = std::sync::mpsc::channel();
        let router = Arc::clone(&h.router);
        let turn = Arc::clone(&second);
        let waiter = std::thread::spawn(move || {
            // Settle into the wait before the slot frees, so the grant is what wakes it.
            std::thread::sleep(waiter_settle);
            let granted = router.wait(&turn, Some(wait_poll));
            tx.send((granted, t0.elapsed())).unwrap();
        });

        // The running turn ends; the worker must promote the queued turn and wake its waiter.
        std::thread::sleep(main_settle);
        let left_at = t0.elapsed();
        h.router.leave(&first);

        let (granted, returned_at) = rx.recv().expect("the waiter returns");
        waiter.join().unwrap();
        let latency = returned_at.saturating_sub(left_at);

        assert!(
            matches!(granted, Ok(true)),
            "cycle {cycle}: the queued turn is granted"
        );
        assert!(
            latency < prompt_latency,
            "cycle {cycle}: the grant woke the waiter promptly ({latency:?}), not at the next poll beat"
        );

        h.router.leave(&second);
        h.router.stop();
    }
}

#[test]
fn wait_raises_a_failed_turn_and_times_out_while_waiting() {
    let a = fake("A");
    let b = fake("B");
    let h = harness(&[a.clone(), b.clone()], RouterConfig::default());
    let waiting = h.router.join(&as_unit(&b), &generation_opts(None, ""));
    // While it waits, the wait times out as "not granted".
    assert!(!h.router.wait(&waiting, Some(0.05)).unwrap());
    // A failed turn raises the load's error.
    {
        let mut state = h.router.state.lock().unwrap();
        state.fail_batch(&as_unit(&b), &load_failure("B", &ServerFailure::EngineDied("boom".into())));
    }
    let error = h.router.wait(&waiting, Some(0.0)).unwrap_err();
    assert_eq!(error.message(), "B did not load: boom");
    // A granted turn answers true.
    let granted = h.router.join(&as_unit(&a), &generation_opts(None, ""));
    h.complete_load(&a);
    assert!(h.router.wait(&granted, Some(0.0)).unwrap());
}

#[test]
fn load_starts_every_replica_and_stop_ends_the_engines() {
    let p = fake_on("P", 0);
    let r = fake_on("R", 1);
    let config = RouterConfig {
        pools: vec![(as_unit(&p), vec![as_unit(&p), as_unit(&r)])],
        ..RouterConfig::default()
    };
    let h = harness(&[p.clone()], config);
    let unit_p = as_unit(&p);
    h.router.load(&unit_p).unwrap();
    assert_eq!(p.load_count.load(Ordering::Relaxed), 1);
    assert_eq!(r.load_count.load(Ordering::Relaxed), 1);
    // A queued request is answered with the stopping error and the engines end.
    let queued = h.router.join(&unit_p, &generation_opts(None, ""));
    assert_eq!(queued.live.lock().unwrap().state, TurnState::Waiting);
    h.router.stop();
    assert_eq!(queued.live.lock().unwrap().state, TurnState::Failed);
    assert_eq!(
        queued.live.lock().unwrap().error.as_ref().unwrap().message(),
        "the server is stopping"
    );
    assert_eq!(p.stop_count.load(Ordering::Relaxed), 1);
    assert_eq!(r.stop_count.load(Ordering::Relaxed), 1);
    // Nothing new is served after the stop.
    let after = h.router.join(&unit_p, &generation_opts(None, ""));
    assert_eq!(after.live.lock().unwrap().state, TurnState::Failed);
}

#[test]
fn cards_gather_every_replica_and_its_sidecar() {
    let p = fake_on("P", 0);
    let mut r = fake_on("R", 1);
    Arc::get_mut(&mut r)
        .expect("the fake is not shared yet")
        .vision_card = Some(2);
    let config = RouterConfig {
        pools: vec![(as_unit(&p), vec![as_unit(&p), as_unit(&r)])],
        ..RouterConfig::default()
    };
    let h = harness(&[p.clone()], config);
    let cards: Vec<i64> = h.router.cards(&as_unit(&p)).into_iter().collect();
    assert_eq!(cards, vec![0, 1, 2]);
    // A replica that says nothing reads as card 0.
    let q = fake("Q");
    let h2 = harness(&[q.clone()], RouterConfig::default());
    let cards: Vec<i64> = h2.router.cards(&as_unit(&q)).into_iter().collect();
    assert_eq!(cards, vec![0]);
}

#[test]
fn the_queue_timeout_formats_as_python_percent_g() {
    assert_eq!(py_g(5.0), "5");
    assert_eq!(py_g(0.5), "0.5");
    assert_eq!(py_g(1.25), "1.25");
    assert_eq!(py_g(1234.5), "1234.5");
    assert_eq!(py_g(1_000_000.0), "1e+06");
    assert_eq!(py_g(0.00005), "5e-05");
    assert_eq!(py_g(0.0), "0");
    assert_eq!(py_g(-2.5), "-2.5");
}

// -- the start-up registration -----------------------------------------

/// The park books of a harness router, for the park tests below.
fn parked(h: &Harness) -> Vec<String> {
    let park = h.router.park.lock().unwrap();
    match &park.cache {
        Some(cache) => cache.keys(),
        None => Vec::new(),
    }
}

fn park_entries(h: &Harness, entries: &[(&str, i64)]) {
    let mut park = h.router.park.lock().unwrap();
    let cache = park.cache.as_mut().expect("the harness config states a model cache");
    for (key, mib) in entries {
        cache.add(key, *mib);
    }
}

#[test]
fn the_startup_waits_raise_the_api_errors() {
    // test_startup.py::RegistryRules::test_router_waits_raise_the_api_errors
    let registry = Arc::new(Registry::new(vec![("A".to_string(), "a".to_string(), None)]));
    let router = Router::new(vec![], RouterConfig::default()).unwrap();
    router.attach_registry(Arc::clone(&registry));
    router.set_register_wait_s(0.05);
    // The slot is still starting: the bounded wait runs out into ServerStarting.
    let error = router.await_model("A").unwrap_err();
    assert!(matches!(error, ServerFailure::ServerStarting(_)));
    assert_eq!(
        error.message(),
        "the server is starting: 0 of 1 models checked; try again shortly"
    );
    // A slot whose checks failed: ModelUnavailable naming the model and the reason.
    registry.failed(0, "why");
    let error = router.await_model("A").unwrap_err();
    assert!(matches!(error, ServerFailure::ModelUnavailable(_)));
    assert_eq!(error.message(), "A did not start: why");
    // One slot and no services: not several.
    assert!(!router.multi());
    // No model registered: the front is still a 503. A failed slot counts as checked.
    let error = router.front().err().unwrap();
    assert!(matches!(error, ServerFailure::ServerStarting(_)));
    assert_eq!(
        error.message(),
        "the server is starting: 1 of 1 models checked; try again shortly"
    );
    // A router without a registry answers every wait at once.
    let plain = Router::new(vec![], RouterConfig::default()).unwrap();
    assert!(plain.await_model("A").is_ok());
}

#[test]
fn a_registered_model_answers_for_its_names() {
    // The registration flow of test_startup.py::Up, at the router's seam.
    let registry = Arc::new(Registry::new(vec![
        ("Alpha".to_string(), "alpha.basalt".to_string(), None),
        ("Beta".to_string(), "beta.basalt".to_string(), None),
    ]));
    let alpha = fake("Alpha");
    let router = Router::new(vec![], RouterConfig::default()).unwrap();
    router.attach_registry(Arc::clone(&registry));
    // While models are still checking, the page says so and the front is a 503.
    assert!(router.registering());
    assert_eq!(
        router.starting_text(),
        "the server is starting: 0 of 2 models checked; try again shortly"
    );
    assert!(matches!(
        router.front().err().unwrap(),
        ServerFailure::ServerStarting(_)
    ));
    // Registering the first model: its slot is ready under the model's own name, and the
    // router serves it from then on.
    router.add_service(as_unit(&alpha), 0, vec![]);
    let slots = registry.slots();
    assert_eq!(slots[0].state, READY);
    assert_eq!(slots[0].name, "Alpha");
    assert!(slots[0].answers_to("alpha.basalt"));
    assert_eq!(router.front().unwrap().model(), "Alpha");
    // One of two slots: still registering, and the count moves.
    assert!(router.registering());
    assert_eq!(
        router.starting_text(),
        "the server is starting: 1 of 2 models checked; try again shortly"
    );
    // A named request finds its service; several configured, an unnamed one finds none.
    assert_eq!(router.service_for(Some("Alpha")).unwrap().unwrap().model(), "Alpha");
    assert!(router.service_for(Some("nope")).unwrap().is_none());
    assert!(router.multi());
    assert!(router.service_for(None).unwrap().is_none());
    // Once every slot has left starting, nothing is registering any more.
    registry.finish();
    assert!(!router.registering());
    // A request for a model no slot has, once all are done, goes through.
    assert!(router.await_model("nope").is_ok());
}

#[test]
fn a_pooled_model_registers_its_replicas_and_stays_off_the_loaded_set() {
    let p = fake_on("P", 0);
    let r = fake_on("R", 1);
    let registry = Arc::new(Registry::new(vec![("P".to_string(), "p".to_string(), None)]));
    let router = Router::new(vec![], RouterConfig::default()).unwrap();
    router.attach_registry(Arc::clone(&registry));
    router.add_service(as_unit(&p), 0, vec![as_unit(&p), as_unit(&r)]);
    {
        let state = router.state.lock().unwrap();
        assert!(state.pools.contains_key(&unit_key(&as_unit(&p))));
        assert_eq!(state.engines.len(), 2);
        // Every replica's primary is the pooled model.
        let primary = state.primary.get(&unit_key(&as_unit(&r))).unwrap();
        assert!(unit_eq(primary, &as_unit(&p)));
        // A pooled model is not made the loaded one, even alone.
        assert!(state.active.is_empty());
        assert!(state.front.is_some());
    }
    assert_eq!(registry.slots()[0].state, READY);
    // One service, one slot: not several, so an unnamed request goes to the front.
    assert!(!router.multi());
    assert_eq!(router.service_for(None).unwrap().unwrap().model(), "P");
}

#[test]
fn an_unnamed_request_goes_to_the_only_configured_model() {
    let a = fake("A");
    let router = Router::new(vec![as_unit(&a)], RouterConfig::default()).unwrap();
    assert!(!router.multi());
    assert_eq!(router.service_for(None).unwrap().unwrap().model(), "A");
    // With several configured it names nothing: the caller's 404.
    let b = fake("B");
    let many = Router::new(vec![as_unit(&a), as_unit(&b)], RouterConfig::default()).unwrap();
    assert!(many.multi());
    assert!(many.service_for(None).unwrap().is_none());
}

// -- the park guard ------------------------------------------------------

#[test]
fn low_ram_ends_the_least_recently_used_parked_model() {
    // test_parking.py::Parking::test_low_ram_ends_the_least_recently_used_parked_model
    let a = fake("A");
    let b = fake("B");
    let config = RouterConfig {
        cache_mib: 10_000,
        ram_floor_mib: 3072,
        ..RouterConfig::default()
    };
    let h = harness(&[a.clone(), b.clone()], config);
    park_entries(&h, &[("A", 3000), ("B", 3000)]);
    // RAM under the floor: the least recently used parked model is ended.
    h.router.set_ram_reader(Arc::new(|| Some(1000)));
    h.router.guard_once();
    assert_eq!(parked(&h), vec!["B".to_string()]);
    assert_eq!(a.evict_count.load(Ordering::Relaxed), 1);
    assert_eq!(b.evict_count.load(Ordering::Relaxed), 0);
    // RAM above the floor: nothing more is ended.
    h.router.set_ram_reader(Arc::new(|| Some(50_000)));
    h.router.guard_once();
    assert_eq!(parked(&h), vec!["B".to_string()]);
    assert_eq!(b.evict_count.load(Ordering::Relaxed), 0);
    // RAM that cannot be read: nothing is guessed.
    h.router.set_ram_reader(Arc::new(|| None));
    h.router.guard_once();
    assert_eq!(parked(&h), vec!["B".to_string()]);
}

#[test]
fn a_parked_engine_that_ended_by_itself_leaves_the_books() {
    // test_parking.py::Parking::test_a_parked_engine_that_ended_by_itself_leaves_the_books
    // (the prune half: the swap flow that reuses the slot lands with the park flow).
    let a = fake("A");
    let b = fake("B");
    let config = RouterConfig {
        cache_mib: 10_000,
        ..RouterConfig::default()
    };
    let h = harness(&[a.clone(), b.clone()], config);
    park_entries(&h, &[("A", 3000), ("B", 3000)]);
    // An engine that ended by itself is forgotten; a live one keeps its books.
    a.alive.store(false, Ordering::Relaxed);
    h.router.prune();
    assert_eq!(parked(&h), vec!["B".to_string()]);
    h.router.prune();
    assert_eq!(parked(&h), vec!["B".to_string()]);
    // The prune only clears the books: the dead engine is not ended again.
    assert_eq!(a.evict_count.load(Ordering::Relaxed), 0);
}

#[test]
fn the_park_guard_is_started_only_when_a_model_cache_exists() {
    // server.py:817's `if router.cache is not None` gate: main() starts the park guard only for
    // a router that carries a cache. A default router (cache_mib 0) carries none, so the guard
    // stays dormant; a configured budget is what creates one.
    let plain = Router::new(vec![], RouterConfig::default()).unwrap();
    assert!(!plain.has_cache());
    let cached = Router::new(
        vec![],
        RouterConfig {
            cache_mib: 10_000,
            ..RouterConfig::default()
        },
    )
    .unwrap();
    assert!(cached.has_cache());
}

#[test]
fn the_park_guard_thread_ends_a_parked_model_under_the_floor() {
    // server.py:818 starts `start_guard`, whose detached thread runs `guard_once` every
    // GUARD_BEAT_S. Confirm the thread ends the least recently used parked model on its own,
    // with no hand call to `guard_once` — the loop item 9 wires into main().
    let a = fake("A");
    let config = RouterConfig {
        cache_mib: 10_000,
        ram_floor_mib: 3072,
        ..RouterConfig::default()
    };
    let h = harness(&[a.clone()], config);
    park_entries(&h, &[("A", 3000)]);
    h.router.set_ram_reader(Arc::new(|| Some(1000)));
    assert!(h.router.has_cache());
    h.router.start_guard();
    // The thread's first beat lands GUARD_BEAT_S (2 s) after it starts; poll for the eviction.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while a.evict_count.load(Ordering::Relaxed) == 0 && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    assert_eq!(a.evict_count.load(Ordering::Relaxed), 1);
}

#[test]
fn models_report_what_they_hold_parked() {
    // test_parking.py::Parking::test_models_report_what_they_hold_parked
    let a = fake("A");
    let b = fake("B");
    let c = fake("C");
    let config = RouterConfig {
        cache_mib: 10_000,
        ..RouterConfig::default()
    };
    let h = harness(&[a.clone(), b.clone(), c.clone()], config);
    park_entries(&h, &[("A", 3000)]);
    let held = |router: &Router, unit: &Arc<FakeUnit>| {
        router.row(&as_unit(unit))["parked_mib"].as_i64()
    };
    assert_eq!(held(&h.router, &a), Some(3000));
    assert_eq!(held(&h.router, &b), None); // Value::Null reads as no figure
    assert_eq!(held(&h.router, &c), None);
}

// -- the operational lifecycle (vram / trim / trace / clear_cache) ------

/// The engine's figures, as test_cache_clear.py's FIGURES.
fn figures() -> Value {
    json!({ "conversations": 3, "ram_mib": 120, "disk_conversations": 2, "disk_mib": 900 })
}

fn model_names(rows: &Value) -> Vec<String> {
    rows.get("models")
        .and_then(Value::as_array)
        .expect("the models rows")
        .iter()
        .map(|row| row.get("model").and_then(Value::as_str).unwrap_or_default().to_string())
        .collect()
}

#[test]
fn vram_applies_to_every_loaded_model_and_the_reserve_is_the_machines() {
    // test_co_resident.py::Control::test_vram_applies_to_every_loaded_model
    let a = fake("A");
    let b = fake("B");
    let c = fake("C");
    let config = RouterConfig { max_loaded: 2, ..RouterConfig::default() };
    let h = harness(&[a.clone(), b.clone(), c.clone()], config);
    h.complete_load(&a);
    h.complete_load(&b);
    let answer = Ok::<_, ControlFailure>(json!({ "vram_free_mib": 100, "expert_slots": 1 }));
    a.set_vram(answer.clone());
    b.set_vram(answer);
    let out = h.router.vram(Some(512)).unwrap();
    // The answer is the shown model's (the most recently used, B); `models` has each loaded
    // model's, the shown one first.
    assert_eq!(model_names(&out), vec!["B", "A"]);
    assert_eq!(out.get("vram_free_mib").and_then(Value::as_i64), Some(100));
    assert_eq!(out.get("expert_slots").and_then(Value::as_i64), Some(1));
    // Every loaded model's engine was asked, and the model that is not loaded carries the
    // reserve for its next load; the loaded ones already carry it.
    assert_eq!(a.controls.lock().unwrap().vram_count, 1);
    assert_eq!(b.controls.lock().unwrap().vram_count, 1);
    assert_eq!(c.controls.lock().unwrap().reserve, vec![Some(512)]);
    assert!(a.controls.lock().unwrap().reserve.is_empty());
    assert!(b.controls.lock().unwrap().reserve.is_empty());
}

#[test]
fn a_model_that_refuses_the_resize_says_why_beside_the_shown_models_answer() {
    let a = fake("A");
    let b = fake("B");
    let config = RouterConfig { max_loaded: 2, ..RouterConfig::default() };
    let h = harness(&[a.clone(), b.clone()], config);
    h.complete_load(&a);
    h.complete_load(&b);
    b.set_vram(Ok(json!({ "vram_free_mib": 100 })));
    a.set_vram(Err(ControlFailure::Refused("no room on the card".into())));
    let out = h.router.vram(Some(512)).unwrap();
    let rows = out.get("models").and_then(Value::as_array).expect("the models rows");
    assert_eq!(rows[0].get("model").and_then(Value::as_str), Some("B"));
    assert_eq!(rows[0].get("vram_free_mib").and_then(Value::as_i64), Some(100));
    assert_eq!(rows[1].get("model").and_then(Value::as_str), Some("A"));
    assert_eq!(rows[1].get("status").and_then(Value::as_str), Some("error"));
    assert_eq!(rows[1].get("error").and_then(Value::as_str), Some("no room on the card"));
    // The shown model's answer stands at the top level.
    assert_eq!(out.get("vram_free_mib").and_then(Value::as_i64), Some(100));
}

#[test]
fn a_timeout_from_another_model_rides_out_of_the_resize() {
    // Python catches only `(ValueError, EngineDied)` in the fan-out; a timeout is not caught.
    let a = fake("A");
    let b = fake("B");
    let config = RouterConfig { max_loaded: 2, ..RouterConfig::default() };
    let h = harness(&[a.clone(), b.clone()], config);
    h.complete_load(&a);
    h.complete_load(&b);
    b.set_vram(Ok(json!({ "vram_free_mib": 100 })));
    a.set_vram(Err(ControlFailure::Timeout("the engine did not answer".into())));
    let error = h.router.vram(Some(512)).err().expect("the timeout rides out");
    assert_eq!(error.message(), "the engine did not answer");
}

#[test]
fn a_pools_replica_rows_carry_their_cards_and_the_primary_reuses_its_answer() {
    let p = fake_on("P", 0);
    let r = fake_on("R", 1);
    let config = RouterConfig {
        pools: vec![(as_unit(&p), vec![as_unit(&p), as_unit(&r)])],
        ..RouterConfig::default()
    };
    let h = harness(&[p.clone()], config);
    p.set_vram(Ok(json!({ "vram_free_mib": 100, "expert_slots": 1 })));
    r.set_vram(Ok(json!({ "vram_free_mib": 200, "expert_slots": 2 })));
    let out = h.router.vram(Some(512)).unwrap();
    // The pool's rows: the primary's own answer under its card, the sibling's under its own.
    let replicas = out.get("replicas").and_then(Value::as_array).expect("the replica rows");
    assert_eq!(replicas.len(), 2);
    assert_eq!(replicas[0].get("gpu").and_then(Value::as_i64), Some(0));
    assert_eq!(replicas[0].get("vram_free_mib").and_then(Value::as_i64), Some(100));
    assert_eq!(replicas[1].get("gpu").and_then(Value::as_i64), Some(1));
    assert_eq!(replicas[1].get("vram_free_mib").and_then(Value::as_i64), Some(200));
    // The primary's own row reuses its answer: it is asked once, and the siblings once each.
    assert_eq!(p.controls.lock().unwrap().vram_count, 1);
    assert_eq!(r.controls.lock().unwrap().vram_count, 1);
    // The pool's figures ride the top level with the replicas' rows.
    assert_eq!(out.get("vram_free_mib").and_then(Value::as_i64), Some(100));
    assert_eq!(out.get("expert_slots").and_then(Value::as_i64), Some(1));
}

#[test]
fn trim_trims_the_shown_model_and_every_other_loaded_one() {
    // test_trim.py trims the engine; the router fans out to every loaded model and the reply
    // is the shown model's.
    let a = fake("A");
    let b = fake("B");
    let config = RouterConfig { max_loaded: 2, ..RouterConfig::default() };
    let h = harness(&[a.clone(), b.clone()], config);
    h.complete_load(&a);
    h.complete_load(&b);
    a.load().unwrap();
    b.load().unwrap();
    a.set_trim(Ok(json!({ "status": "ok", "before_mib": 1900, "after_mib": 3100 })));
    b.set_trim(Ok(json!({ "status": "ok", "before_mib": 2000, "after_mib": 3200 })));
    let out = h.router.trim().unwrap();
    // The reply is the shown model's (the most recently used, B); the other's is discarded.
    assert_eq!(out.get("status").and_then(Value::as_str), Some("ok"));
    assert_eq!(out.get("after_mib").and_then(Value::as_i64), Some(3200));
    assert_eq!(a.controls.lock().unwrap().trim_count, 1);
    assert_eq!(b.controls.lock().unwrap().trim_count, 1);
}

#[test]
fn a_model_that_will_not_trim_does_not_stop_the_shown_models_answer() {
    let a = fake("A");
    let b = fake("B");
    let config = RouterConfig { max_loaded: 2, ..RouterConfig::default() };
    let h = harness(&[a.clone(), b.clone()], config);
    h.complete_load(&a);
    h.complete_load(&b);
    a.load().unwrap();
    b.load().unwrap();
    a.set_trim(Err(ControlFailure::Refused("a trim is already running".into())));
    b.set_trim(Ok(json!({ "status": "ok", "after_mib": 3200 })));
    let out = h.router.trim().unwrap();
    assert_eq!(out.get("after_mib").and_then(Value::as_i64), Some(3200));
}

#[test]
fn an_unloaded_model_is_not_trimmed() {
    let a = fake("A");
    let b = fake("B");
    let config = RouterConfig { max_loaded: 2, ..RouterConfig::default() };
    let h = harness(&[a.clone(), b.clone()], config);
    h.complete_load(&a);
    h.complete_load(&b);
    b.load().unwrap(); // only B's engine is loaded; A's is not.
    a.set_trim(Err(ControlFailure::Timeout("the engine did not answer".into())));
    b.set_trim(Ok(json!({ "status": "ok", "after_mib": 3200 })));
    // A is not loaded, so it is not trimmed: its refusal never happens.
    let out = h.router.trim().unwrap();
    assert_eq!(out.get("after_mib").and_then(Value::as_i64), Some(3200));
    assert_eq!(a.controls.lock().unwrap().trim_count, 0);
}

#[test]
fn a_timeout_from_another_loaded_model_rides_out_of_the_trim() {
    // Python catches only `(ValueError, EngineDied)` in the fan-out; the shown model is never
    // reached once the timeout ends it.
    let a = fake("A");
    let b = fake("B");
    let config = RouterConfig { max_loaded: 2, ..RouterConfig::default() };
    let h = harness(&[a.clone(), b.clone()], config);
    h.complete_load(&a);
    h.complete_load(&b);
    a.load().unwrap();
    b.load().unwrap();
    a.set_trim(Err(ControlFailure::Timeout("the engine did not answer".into())));
    let error = h.router.trim().err().expect("the timeout rides out");
    assert_eq!(error.message(), "the engine did not answer");
    assert_eq!(b.controls.lock().unwrap().trim_count, 0);
}

#[test]
fn trace_answers_with_the_shown_models_dump() {
    // test_trace.py::TraceRoute at the router's seam.
    let a = fake("A");
    let h = harness(&[a.clone()], RouterConfig::default());
    a.set_trace(Ok(json!({ "path": "/tmp/basalt-traces/basalt-trace-1-2-3-command.json" })));
    let out = h.router.trace().unwrap();
    assert_eq!(
        out.get("path").and_then(Value::as_str),
        Some("/tmp/basalt-traces/basalt-trace-1-2-3-command.json")
    );
    assert_eq!(a.controls.lock().unwrap().trace_count, 1);
}

#[test]
fn trace_refusals_timeouts_and_deaths_ride_out_for_the_handler() {
    // The handler maps the families: 409 a refusal, 504 no answer, 503 a dead engine.
    let a = fake("A");
    let h = harness(&[a.clone()], RouterConfig::default());
    let cases = [
        (ControlFailure::Refused("a dump is being written".into()), "a dump is being written"),
        (
            ControlFailure::Timeout("the engine did not answer the TRACE command".into()),
            "the engine did not answer the TRACE command",
        ),
        (
            ControlFailure::Engine(ServerFailure::EngineDied("the engine is not running".into())),
            "the engine is not running",
        ),
    ];
    for (error, message) in cases {
        a.set_trace(Err(error));
        let raised = h.router.trace().err().expect("the failure rides out");
        assert_eq!(raised.message(), message);
    }
    // An engine without the command refuses: the seam's default reads as the refusal.
    let b = fake("B");
    let h = harness(&[b.clone()], RouterConfig::default());
    let raised = h.router.trace().err().expect("the refusal");
    assert!(raised.message().contains("cannot dump a trace"));
}

#[test]
fn clear_cache_answers_with_the_figures_and_each_models_row() {
    // test_cache_clear.py::CacheClearRoute::test_the_figures_answer_200_with_each_models_row
    let a = fake("A");
    let h = harness(&[a.clone()], RouterConfig::default());
    a.set_clear(Ok(figures()));
    let out = h.router.clear_cache().unwrap();
    assert_eq!(out.get("status").and_then(Value::as_str), Some("ok"));
    assert_eq!(out.get("conversations").and_then(Value::as_i64), Some(3));
    assert_eq!(out.get("ram_mib").and_then(Value::as_i64), Some(120));
    assert_eq!(out.get("disk_conversations").and_then(Value::as_i64), Some(2));
    assert_eq!(out.get("disk_mib").and_then(Value::as_i64), Some(900));
    let rows = out.get("models").and_then(Value::as_array).expect("the models rows");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("model").and_then(Value::as_str), Some("A"));
    assert_eq!(rows[0].get("status").and_then(Value::as_str), Some("ok"));
    assert_eq!(rows[0].get("conversations").and_then(Value::as_i64), Some(3));
    assert_eq!(rows[0].get("disk_mib").and_then(Value::as_i64), Some(900));
}

#[test]
fn an_engine_without_a_cache_refuses_and_the_refusal_is_the_answer() {
    // test_cache_clear.py::CacheClearRoute::test_an_engine_without_a_cache_refuses_409
    let a = fake("A");
    let h = harness(&[a.clone()], RouterConfig::default());
    let raised = h.router.clear_cache().err().expect("the refusal");
    assert!(raised.message().contains("no conversation cache"));
}

#[test]
fn the_shown_model_alone_failing_raises_whichever_family() {
    // The shown model alone: its failure is the answer — a refusal 409, no answer 504, a dead
    // engine 503 (test_cache_clear.py's family test at the router's seam).
    let a = fake("A");
    let h = harness(&[a.clone()], RouterConfig::default());
    let cases = [
        (ControlFailure::Refused("the engine refused".into()), "the engine refused"),
        (
            ControlFailure::Timeout("the engine did not answer the CACHE CLEAR command".into()),
            "the engine did not answer the CACHE CLEAR command",
        ),
        (
            ControlFailure::Engine(ServerFailure::EngineDied("the engine is not running".into())),
            "the engine is not running",
        ),
    ];
    for (error, message) in cases {
        a.set_clear(Err(error));
        let raised = h.router.clear_cache().err().expect("the failure is the answer");
        assert_eq!(raised.message(), message);
    }
}

#[test]
fn clear_cache_sums_across_models_and_rows_the_one_that_did_not_answer() {
    let a = fake("A");
    let b = fake("B");
    let config = RouterConfig { max_loaded: 2, ..RouterConfig::default() };
    let h = harness(&[a.clone(), b.clone()], config);
    h.complete_load(&a);
    h.complete_load(&b);
    // The shown model (B, most recently used) is asked first, then the other loaded model (A).
    b.set_clear(Ok(json!({ "conversations": 1, "ram_mib": 40, "disk_conversations": 0, "disk_mib": 0 })));
    a.set_clear(Err(ControlFailure::Refused("the cache is off".into())));
    let out = h.router.clear_cache().unwrap();
    // The totals are over the models that answered: B's figures alone.
    assert_eq!(out.get("conversations").and_then(Value::as_i64), Some(1));
    assert_eq!(out.get("ram_mib").and_then(Value::as_i64), Some(40));
    assert_eq!(out.get("disk_conversations").and_then(Value::as_i64), Some(0));
    assert_eq!(out.get("disk_mib").and_then(Value::as_i64), Some(0));
    let rows = out.get("models").and_then(Value::as_array).expect("the models rows");
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].get("model").and_then(Value::as_str), Some("B"));
    assert_eq!(rows[0].get("status").and_then(Value::as_str), Some("ok"));
    assert_eq!(rows[1].get("model").and_then(Value::as_str), Some("A"));
    assert_eq!(rows[1].get("status").and_then(Value::as_str), Some("error"));
    assert_eq!(rows[1].get("error").and_then(Value::as_str), Some("the cache is off"));
}

#[test]
fn with_others_loaded_the_shown_models_failure_is_a_row_not_the_answer() {
    // The shown model's failure raises only when it stands alone; with others loaded it rows.
    let a = fake("A");
    let b = fake("B");
    let config = RouterConfig { max_loaded: 2, ..RouterConfig::default() };
    let h = harness(&[a.clone(), b.clone()], config);
    h.complete_load(&a);
    h.complete_load(&b);
    a.set_clear(Err(ControlFailure::Engine(ServerFailure::EngineDied("the engine is not running".into()))));
    b.set_clear(Ok(figures()));
    let out = h.router.clear_cache().unwrap();
    let rows = out.get("models").and_then(Value::as_array).expect("the models rows");
    assert_eq!(rows.len(), 2);
    // The shown model (B) answers; A's death is a row.
    assert_eq!(rows[0].get("model").and_then(Value::as_str), Some("B"));
    assert_eq!(rows[0].get("status").and_then(Value::as_str), Some("ok"));
    assert_eq!(rows[1].get("model").and_then(Value::as_str), Some("A"));
    assert_eq!(rows[1].get("status").and_then(Value::as_str), Some("error"));
    assert_eq!(out.get("conversations").and_then(Value::as_i64), Some(3));
}

// -- the ownership controls (sleep_control / pause / sleep_model / unload) ----------------

#[test]
fn sleep_control_holds_every_loaded_model_and_wakes_them() {
    // test_sleep_control.py::SleepControl::test_idempotence_and_explicit_wake, at the
    // router's seam: the external hold is the router's `slept` book; the engine-level
    // idempotence is the Service's.
    let a = fake("A");
    let h = harness(&[a.clone()], RouterConfig::default());
    // A lone model is loaded from the start (Python's `__init__`).
    let held = h.router.sleep_control(false).unwrap();
    assert_eq!(held.status, "asleep");
    assert_eq!(a.controls.lock().unwrap().sleep_count, 1);
    // The hold is external: every sleep call carries it.
    assert_eq!(a.controls.lock().unwrap().sleep_external, vec![true]);
    // The router's hold book: the model is the one an external owner parked.
    assert!(h.router.external_sleep().is_some());
    {
        let state = h.router.state.lock().unwrap();
        assert!(!state.sleep_control);
        assert!(state.unloading.is_none());
    }
    // POST /wake returns the GPU.
    let awake = h.router.sleep_control(true).unwrap();
    assert_eq!(awake.status, "awake");
    assert_eq!(a.controls.lock().unwrap().wake_count, 1);
    assert!(h.router.external_sleep().is_none());
    // The model is still loaded: the wake left it in the loaded set.
    assert!(h.router.current().is_some());
}

#[test]
fn sleep_control_is_busy_while_a_request_runs() {
    // test_sleep_control.py::test_busy_does_not_sleep_or_hold_ownership
    let a = fake("A");
    let h = harness(&[a.clone()], RouterConfig::default());
    let turn = h.router.join(&as_unit(&a), &JoinOpts::default());
    let busy = h.router.sleep_control(false).unwrap();
    assert_eq!(busy.status, "busy");
    assert_eq!(
        busy.reason.as_deref(),
        Some("another model is swapping, unloading or serving a request")
    );
    assert_eq!(a.controls.lock().unwrap().sleep_count, 0);
    assert!(h.router.external_sleep().is_none());
    h.router.leave(&turn);
}

#[test]
fn the_sleep_model_busy_messages_name_what_holds_the_gpu() {
    // test_sleep_control.py's control-lock and queued checks, at the router's seam.
    let a = fake("A");
    let b = fake("B");
    let c = fake("C");
    let config = RouterConfig { max_loaded: 3, ..RouterConfig::default() };
    let h = harness(&[a.clone(), b.clone(), c.clone()], config);
    let ua = as_unit(&a);
    let ub = as_unit(&b);
    // Another model is unloading.
    h.router.state.lock().unwrap().unloading = Some(ub.clone());
    let busy = h.router.sleep_model(&ua, false).unwrap();
    assert_eq!(busy.status, "busy");
    assert_eq!(busy.reason.as_deref(), Some("another model is swapping or unloading"));
    // GPU control is held: a model sleeps externally.
    h.router.state.lock().unwrap().unloading = None;
    h.router.state.lock().unwrap().slept = vec![ua.clone()];
    let busy = h.router.sleep_model(&ub, false).unwrap();
    assert_eq!(busy.status, "busy");
    assert_eq!(busy.reason.as_deref(), Some("GPU control is held; POST /wake before using the models"));
    h.router.state.lock().unwrap().slept = Vec::new();
    // A request is queued for the model.
    let turn = h.router.join(&ua, &JoinOpts::default());
    let busy = h.router.sleep_model(&ua, false).unwrap();
    assert_eq!(busy.status, "busy");
    assert_eq!(busy.reason.as_deref(), Some("a request is running or queued"));
    h.router.leave(&turn);
    // The model is not loaded: it wakes through a load, which swaps it in.
    let uc = as_unit(&c);
    assert_eq!(h.router.sleep_model(&uc, false).unwrap().status, "not loaded");
}

#[test]
fn the_multi_model_not_loaded_path_wakes_a_pause() {
    // test_sleep_control.py's not-loaded path: with several models and nothing loaded, a
    // wake answers the pause, and a sleep finds nothing to hold.
    let a = fake("A");
    let b = fake("B");
    let config = RouterConfig { max_loaded: 2, ..RouterConfig::default() };
    let h = harness(&[a.clone(), b.clone()], config);
    let nothing = h.router.sleep_control(false).unwrap();
    assert_eq!(nothing.status, "not loaded");
    assert_eq!(h.router.pause(false).unwrap().status, "paused");
    // A pause unloaded everything; the next wake can load its model.
    let awake = h.router.sleep_control(true).unwrap();
    assert_eq!(awake.status, "awake");
    assert!(!h.router.state.lock().unwrap().paused);
    // Without the pause, the wake still finds nothing to hold.
    assert_eq!(h.router.sleep_control(true).unwrap().status, "not loaded");
    assert_eq!(a.controls.lock().unwrap().wake_count, 0);
}

#[test]
fn a_failed_wake_leaves_admission_paused() {
    // test_sleep_control.py::test_failed_wake_keeps_automatic_admission_blocked (the pause
    // half): a wake that answers "busy" leaves the server paused.
    let a = fake("A");
    let h = harness(&[a.clone()], RouterConfig::default());
    h.router.pause(false).unwrap();
    a.set_wake(Ok(plain("busy")));
    let busy = h.router.sleep_control(true).unwrap();
    assert_eq!(busy.status, "busy");
    assert!(h.router.state.lock().unwrap().paused);
    // The wake that succeeds lifts the pause.
    a.set_wake(Ok(plain("awake")));
    let awake = h.router.sleep_control(true).unwrap();
    assert_eq!(awake.status, "awake");
    assert!(!h.router.state.lock().unwrap().paused);
}

#[test]
fn a_part_held_is_no_hold() {
    // test_sleep_control.py's part-held release: when one model will not sleep, the ones
    // that did release their hold — they wake on their next request.
    let a = fake("A");
    let b = fake("B");
    let config = RouterConfig { max_loaded: 2, ..RouterConfig::default() };
    let h = harness(&[a.clone(), b.clone()], config);
    h.complete_load(&a);
    h.complete_load(&b);
    b.set_sleep(Ok(plain("busy")));
    let result = h.router.sleep_control(false).unwrap();
    assert_eq!(result.status, "busy");
    // A slept, B would not: the hold is released across the board.
    assert!(!a.controls.lock().unwrap().external_sleep);
    assert!(!b.controls.lock().unwrap().external_sleep);
    assert_eq!(b.controls.lock().unwrap().sleep_count, 1);
    assert!(h.router.external_sleep().is_none());
}

#[test]
fn pause_defers_while_a_request_runs_then_unloads() {
    // test_pause_control.py::test_unload_waits_for_admitted_work_even_before_engine_entry
    // and test_pause_with_unload_unloads_the_model.
    let a = fake("A");
    let b = fake("B");
    let config = RouterConfig { max_loaded: 2, ..RouterConfig::default() };
    let h = harness(&[a.clone(), b.clone()], config);
    h.complete_load(&a);
    h.complete_load(&b);
    let turn = h.router.join(&as_unit(&a), &JoinOpts::default());
    // The admitted request defers the unload.
    let busy = h.router.pause(true).unwrap();
    assert_eq!(busy.status, "busy");
    assert_eq!(a.controls.lock().unwrap().unload_count, 0);
    h.router.leave(&turn);
    // With the work gone, the pause unloads every loaded model.
    let unloaded = h.router.pause(true).unwrap();
    assert_eq!(unloaded.status, "unloaded");
    assert_eq!(a.controls.lock().unwrap().unload_count, 1);
    assert_eq!(a.controls.lock().unwrap().unload_idle, vec![None]);
    assert_eq!(b.controls.lock().unwrap().unload_count, 1);
    // Both left the loaded set; the pause stands.
    assert!(h.router.loaded_models().is_empty());
    assert!(h.router.state.lock().unwrap().paused);
}

#[test]
fn a_queued_turn_defers_the_unload_but_not_the_pause() {
    // test_pause_control.py::test_a_turn_queued_before_the_pause_is_not_refused (the unload
    // half): a turn waiting behind a held model defers the unload, never the pause itself.
    let a = fake("A");
    let b = fake("B");
    let config = RouterConfig { max_loaded: 2, ..RouterConfig::default() };
    let h = harness(&[a.clone(), b.clone()], config);
    h.router.state.lock().unwrap().unloading = Some(as_unit(&a));
    let turn = h.router.join(&as_unit(&a), &JoinOpts::default());
    assert_eq!(queued_count(&h), 1);
    assert_eq!(h.router.pause(true).unwrap().status, "busy");
    assert_eq!(h.router.pause(false).unwrap().status, "paused");
    h.router.state.lock().unwrap().unloading = None;
    h.router.notify();
    h.router.leave(&turn);
}

#[test]
fn pause_catches_the_engine_death_and_rides_out_a_refusal() {
    // test_pause_control.py's unload failure: the pause stands and a later one retries it.
    let a = fake("A");
    let b = fake("B");
    let config = RouterConfig { max_loaded: 2, ..RouterConfig::default() };
    let h = harness(&[a.clone(), b.clone()], config);
    h.complete_load(&a);
    h.complete_load(&b);
    a.set_unload(Err(ControlFailure::Engine(ServerFailure::EngineDied("checkpoint failed".into()))));
    // The death is caught: the unload reads "busy", and the model stays loaded.
    let busy = h.router.pause(true).unwrap();
    assert_eq!(busy.status, "busy");
    assert!(h.router.loaded_models().iter().any(|s| s.model() == "A"));
    // A refusal is not caught: it rides out.
    a.set_unload(Err(ControlFailure::Refused("the engine refused".into())));
    let raised = h.router.pause(true).err().expect("the refusal rides out");
    assert!(matches!(raised, ControlFailure::Refused(_)));
}

#[test]
fn sleep_model_sleeps_one_loaded_model_while_the_others_serve() {
    // test_sleep_control.py's per-model sleep: one model sleeps as idle-sleep does (its
    // next request wakes it), the others serve.
    let a = fake("A");
    let b = fake("B");
    let config = RouterConfig { max_loaded: 2, ..RouterConfig::default() };
    let h = harness(&[a.clone(), b.clone()], config);
    h.complete_load(&a);
    h.complete_load(&b);
    a.load().unwrap();
    b.load().unwrap();
    let asleep = h.router.sleep_model(&as_unit(&a), false).unwrap();
    assert_eq!(asleep.status, "asleep");
    // The per-model sleep is not the external hold: its next request wakes it.
    assert_eq!(a.controls.lock().unwrap().sleep_external, vec![false]);
    assert!(!a.controls.lock().unwrap().external_sleep);
    assert_eq!(b.controls.lock().unwrap().sleep_count, 0);
    assert!(h.router.state.lock().unwrap().unloading.is_none());
    // The wake path answers what it wanted.
    let awake = h.router.sleep_model(&as_unit(&b), true).unwrap();
    assert_eq!(awake.status, "awake");
    assert_eq!(b.controls.lock().unwrap().wake_count, 1);
}

#[test]
fn unload_single_model_goes_straight_to_the_engine() {
    // Python's `if not self.multi: return svc.unload(idle_for=idle_for)`: a lone model's
    // unload never claims, never checks the queue — the engine answers.
    let a = fake("A");
    let h = harness(&[a.clone()], RouterConfig::default());
    let unloaded = h.router.unload(&as_unit(&a), None).unwrap();
    assert_eq!(unloaded.status, "unloaded");
    assert_eq!(a.controls.lock().unwrap().unload_count, 1);
    assert_eq!(a.controls.lock().unwrap().unload_idle, vec![None]);
    let idle = h.router.unload(&as_unit(&a), Some(30.0)).unwrap();
    assert_eq!(idle.status, "unloaded");
    assert_eq!(a.controls.lock().unwrap().unload_idle, vec![None, Some(30.0)]);
}

#[test]
fn unload_multi_defers_for_busy_and_queued_models() {
    // Python's claimed-path checks: the swap's model or a loaded victim, another unload,
    // a running request — each defers; with the way clear, the unload claims.
    let a = fake("A");
    let b = fake("B");
    let config = RouterConfig { max_loaded: 2, ..RouterConfig::default() };
    let h = harness(&[a.clone(), b.clone()], config);
    h.complete_load(&a);
    h.complete_load(&b);
    let ua = as_unit(&a);
    // A running request defers.
    let turn = h.router.join(&ua, &JoinOpts::default());
    assert_eq!(h.router.unload(&ua, None).unwrap().status, "busy");
    h.router.leave(&turn);
    // Another model is unloading.
    h.router.state.lock().unwrap().unloading = Some(as_unit(&b));
    assert_eq!(h.router.unload(&ua, None).unwrap().status, "busy");
    h.router.state.lock().unwrap().unloading = None;
    // The swap's own model defers.
    h.router.state.lock().unwrap().swap = Some(SwapUnderWay {
        svc: ua.clone(),
        from: None,
        victims: Vec::new(),
        phase: "loading".to_string(),
        since: 1000.0,
    });
    assert_eq!(h.router.unload(&ua, None).unwrap().status, "busy");
    // A loaded victim of another model's swap defers.
    h.router.state.lock().unwrap().swap = Some(SwapUnderWay {
        svc: as_unit(&b),
        from: None,
        victims: vec![ua.clone()],
        phase: "unloading".to_string(),
        since: 1000.0,
    });
    assert_eq!(h.router.unload(&ua, None).unwrap().status, "busy");
    h.router.state.lock().unwrap().swap = None;
    // With the way clear, the unload claims and the model leaves the loaded set.
    let unloaded = h.router.unload(&ua, None).unwrap();
    assert_eq!(unloaded.status, "unloaded");
    assert_eq!(a.controls.lock().unwrap().unload_count, 1);
    assert!(h.router.loaded_models().iter().all(|s| s.model() != "A"));
}

#[test]
fn unload_parked_model_evicts_without_waking() {
    // Python's parked path: a parked model is evicted without waking; an idle unload waits
    // for the idle time first, reading the last request's time or the creation's.
    let a = fake("A");
    let b = fake("B");
    let c = fake("C");
    let config = RouterConfig { cache_mib: 1024, max_loaded: 3, ..RouterConfig::default() };
    let h = harness(&[a.clone(), b.clone(), c.clone()], config);
    // A is parked, not loaded: its engine is ended through the cache's books.
    park_entries(&h, &[("A", 100)]);
    let unloaded = h.router.unload(&as_unit(&a), None).unwrap();
    assert_eq!(unloaded.status, "unloaded");
    assert_eq!(a.evict_count.load(Ordering::Relaxed), 1);
    assert!(parked(&h).is_empty());
    // An idle unload of a recently-used model defers.
    park_entries(&h, &[("A", 100)]);
    a.set_last_request_at(990.0);
    assert_eq!(h.router.unload(&as_unit(&a), Some(30.0)).unwrap().status, "busy");
    assert!(parked(&h).iter().any(|name| name == "A"));
    // With the idle time reached, the eviction runs.
    h.clock.set(1200.0);
    let unloaded = h.router.unload(&as_unit(&a), Some(30.0)).unwrap();
    assert_eq!(unloaded.status, "unloaded");
    assert_eq!(a.evict_count.load(Ordering::Relaxed), 2);
    // With no request time, the creation's time stands in.
    let uc = as_unit(&c);
    park_entries(&h, &[("C", 50)]);
    c.set_started_at(1190.0);
    assert_eq!(h.router.unload(&uc, Some(30.0)).unwrap().status, "busy");
    h.clock.set(1300.0);
    assert_eq!(h.router.unload(&uc, Some(30.0)).unwrap().status, "unloaded");
    assert_eq!(c.evict_count.load(Ordering::Relaxed), 1);
}

#[test]
fn unload_unsupported_engine_says_unsupported() {
    // Python's `hasattr(svc.engine, "unload")`: the multi-model path answers before claiming.
    let a = fake("A");
    let b = fake("B");
    let config = RouterConfig { max_loaded: 2, ..RouterConfig::default() };
    let h = harness(&[a.clone(), b.clone()], config);
    h.complete_load(&a);
    a.set_no_unload();
    let unsupported = h.router.unload(&as_unit(&a), None).unwrap();
    assert_eq!(unsupported.status, "unsupported");
    assert_eq!(a.controls.lock().unwrap().unload_count, 0);
}

#[test]
fn a_pool_unloads_together_and_leaves_the_loaded_set() {
    // Python's `_unload_pool`: the replicas unload together, parked ones are evicted without
    // waking, and the primary leaves the loaded set when every replica did.
    let p = fake("P");
    let r1 = fake("P1");
    let r2 = fake("P2");
    let config = RouterConfig {
        cache_mib: 1024,
        pools: vec![(as_unit(&p), vec![as_unit(&r1), as_unit(&r2)])],
        ..RouterConfig::default()
    };
    let h = harness(&[p.clone()], config);
    h.complete_load(&p);
    r1.load().unwrap();
    r2.load().unwrap();
    park_entries(&h, &[("P1", 100), ("P2", 100)]);
    let unloaded = h.router.unload(&as_unit(&p), None).unwrap();
    assert_eq!(unloaded.status, "unloaded");
    // Every parked replica was evicted without waking, and every engine was stopped.
    assert_eq!(r1.evict_count.load(Ordering::Relaxed), 1);
    assert_eq!(r2.evict_count.load(Ordering::Relaxed), 1);
    assert_eq!(r1.controls.lock().unwrap().unload_count, 1);
    assert_eq!(r2.controls.lock().unwrap().unload_count, 1);
    assert!(parked(&h).is_empty());
    // The primary left the loaded set: every replica is unloaded.
    assert!(h.router.loaded_models().is_empty());
    assert!(h.router.state.lock().unwrap().unloading.is_none());
    // An idle unload of a pool whose primary is not loaded finds nothing to unload.
    let nothing = h.router.unload(&as_unit(&p), Some(30.0)).unwrap();
    assert_eq!(nothing.status, "not loaded");
}

// -- the swap worker ----------------------------------------------------

/// Wait for `pred`: the worker thread runs the swap asynchronously (Python's tests wait on
/// their engine gates; the Rust slice polls with a deadline instead).
fn eventually(pred: impl Fn() -> bool) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !pred() {
        assert!(
            std::time::Instant::now() < deadline,
            "the swap worker did not finish in time"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// A harness whose swap worker runs: `join`/`preload` really start the thread.
fn worker_harness(units: &[Arc<FakeUnit>], config: RouterConfig) -> Harness {
    let h = harness(units, config);
    h.router.set_worker_enabled(true);
    h
}

fn active_names(h: &Harness) -> Vec<String> {
    h.router
        .loaded_models()
        .iter()
        .map(|svc| svc.model())
        .collect()
}

fn log_of(log: &Arc<Mutex<Vec<String>>>) -> Vec<String> {
    log.lock().unwrap().clone()
}

#[test]
fn the_worker_ends_the_victim_before_it_starts_the_next() {
    // test_router.py::Swap::test_a_swap_ends_one_engine_before_it_starts_the_next
    let log = Arc::new(Mutex::new(Vec::new()));
    let a = fake_logged("A", Arc::clone(&log));
    let b = fake_logged("B", Arc::clone(&log));
    let h = worker_harness(&[a.clone(), b.clone()], RouterConfig::default());
    let unit_a = as_unit(&a);
    let unit_b = as_unit(&b);
    // The first model loads through the queue: a start, no end.
    let first = h.router.join(&unit_a, &generation_opts(None, ""));
    eventually(|| active_names(&h) == ["A".to_string()]);
    assert_eq!(
        log_of(&log),
        vec!["kind:A:weights".to_string(), "start:A".to_string()]
    );
    // The request ends: a running request holds its model back from the swap (Python's
    // test_running_requests_finish_before_a_swap).
    h.router.leave(&first);
    // The second request swaps: the victim ends before the new model starts.
    h.router.join(&unit_b, &generation_opts(None, ""));
    eventually(|| active_names(&h) == ["B".to_string()]);
    assert_eq!(
        log_of(&log),
        vec![
            "kind:A:weights".to_string(),
            "start:A".to_string(),
            "kind:B:weights".to_string(),
            "end:A".to_string(),
            "start:B".to_string(),
        ]
    );
    assert!(!a.loaded.load(Ordering::Relaxed));
    // Both the first load and the swap count (Python's `router.swaps`).
    assert_eq!(h.router.state.lock().unwrap().swaps, 2);
}

#[test]
fn the_same_model_does_not_swap_again() {
    // test_router.py::Swap::test_the_same_model_does_not_swap
    let log = Arc::new(Mutex::new(Vec::new()));
    let a = fake_logged("A", Arc::clone(&log));
    let b = fake_logged("B", Arc::clone(&log));
    let h = worker_harness(&[a.clone(), b.clone()], RouterConfig::default());
    let unit_a = as_unit(&a);
    h.router.join(&unit_a, &generation_opts(None, ""));
    eventually(|| active_names(&h) == ["A".to_string()]);
    // The loaded model's next requests are granted at once: no swap, no second load.
    let first = h.router.join(&unit_a, &generation_opts(None, ""));
    let second = h.router.join(&unit_a, &generation_opts(None, ""));
    assert_eq!(first.live.lock().unwrap().state, TurnState::Granted);
    assert_eq!(second.live.lock().unwrap().state, TurnState::Granted);
    assert_eq!(a.load_count.load(Ordering::Relaxed), 1);
    assert_eq!(
        log_of(&log),
        vec!["kind:A:weights".to_string(), "start:A".to_string()]
    );
}

#[test]
fn a_failed_load_fails_its_batch_and_the_next_request_retries() {
    // test_router.py::FailedLoad::test_waiting_clients_get_the_error_and_the_server_stays_up
    // with test_a_failed_load_fails_its_batch_once_and_the_queue_goes_on, at the router's seam.
    let log = Arc::new(Mutex::new(Vec::new()));
    let a = fake_logged("A", Arc::clone(&log));
    let b = fake_logged("B", Arc::clone(&log));
    let h = worker_harness(&[a.clone(), b.clone()], RouterConfig::default());
    let unit_a = as_unit(&a);
    let unit_b = as_unit(&b);
    b.set_first_load_result(Err(ServerFailure::EngineDied(
        "not enough device memory".into(),
    )));
    // Two requests for the failing model queue as one batch.
    let first = h.router.join(&unit_b, &generation_opts(None, ""));
    let second = h.router.join(&unit_b, &generation_opts(None, ""));
    eventually(|| {
        first.live.lock().unwrap().state == TurnState::Failed
            && second.live.lock().unwrap().state == TurnState::Failed
    });
    assert_eq!(
        first.live.lock().unwrap().error.as_ref().unwrap().message(),
        "B did not load: not enough device memory"
    );
    // One load for the batch, the failure recorded, and the server stays up.
    assert_eq!(b.load_count.load(Ordering::Relaxed), 1);
    assert_eq!(
        h.router.state.lock().unwrap().errors.get(&unit_key(&unit_b)).cloned(),
        Some("not enough device memory".to_string())
    );
    // The other model still serves; its request ends so the retry's swap is not held back.
    let a_turn = h.router.join(&unit_a, &generation_opts(None, ""));
    eventually(|| active_names(&h) == ["A".to_string()]);
    h.router.leave(&a_turn);
    // The next try of the failing model works once its cause is gone.
    let retry = h.router.join(&unit_b, &generation_opts(None, ""));
    eventually(|| active_names(&h).contains(&"B".to_string()));
    assert_eq!(b.load_count.load(Ordering::Relaxed), 2);
    assert!(h.router.state.lock().unwrap().errors.is_empty());
    assert_ne!(retry.live.lock().unwrap().state, TurnState::Waiting);
}

#[test]
fn a_parked_model_wakes_with_no_victim_and_no_end() {
    // test_router.py::Swap::test_a_request_for_a_sleeping_engine_wakes_it_with_no_swap, at
    // the router's seam: the parked state leaves the cache and the load is a wake.
    let log = Arc::new(Mutex::new(Vec::new()));
    let a = fake_logged("A", Arc::clone(&log));
    let b = fake_logged("B", Arc::clone(&log));
    let config = RouterConfig {
        cache_mib: 10_000,
        ram_floor_mib: 3072,
        ..RouterConfig::default()
    };
    let h = worker_harness(&[a.clone(), b.clone()], config);
    let unit_a = as_unit(&a);
    park_entries(&h, &[("A", 500)]);
    h.router.join(&unit_a, &generation_opts(None, ""));
    eventually(|| active_names(&h) == ["A".to_string()]);
    // The parked state left the cache and the load was a wake: no victim, no end.
    assert!(parked(&h).is_empty());
    assert_eq!(
        log_of(&log),
        vec!["kind:A:wake".to_string(), "start:A".to_string()]
    );
    assert_eq!(a.load_count.load(Ordering::Relaxed), 1);
}

#[test]
fn a_cache_parks_the_victim_instead_of_ending_it() {
    // The cache's victim path of test_router.py::Swap::test_a_swap_ends_one_engine_before_it_
    // starts_the_next: with a model cache the loaded victim sleeps in RAM instead of ending.
    let log = Arc::new(Mutex::new(Vec::new()));
    let a = fake_logged("A", Arc::clone(&log));
    let b = fake_logged("B", Arc::clone(&log));
    let config = RouterConfig {
        cache_mib: 10_000,
        ram_floor_mib: 3072,
        ..RouterConfig::default()
    };
    let h = worker_harness(&[a.clone(), b.clone()], config);
    let unit_a = as_unit(&a);
    let unit_b = as_unit(&b);
    a.set_park("asleep");
    a.set_park_need(500);
    a.set_park_held(500);
    // A loads first.
    let first = h.router.join(&unit_a, &generation_opts(None, ""));
    eventually(|| active_names(&h) == ["A".to_string()]);
    // The request ends so the swap is not held back by it.
    h.router.leave(&first);
    // The swap parks A instead of ending it: its state stays in the cache's budget.
    h.router.join(&unit_b, &generation_opts(None, ""));
    eventually(|| active_names(&h) == ["B".to_string()]);
    assert_eq!(parked(&h), vec!["A".to_string()]);
    let controls = a.controls.lock().unwrap();
    assert_eq!(controls.park_count, 1);
    assert_eq!(controls.swap_out_count, 0);
    drop(controls);
    assert_eq!(
        log_of(&log),
        vec![
            "kind:A:weights".to_string(),
            "start:A".to_string(),
            "kind:B:weights".to_string(),
            "park:A".to_string(),
            "start:B".to_string(),
        ]
    );
}

#[test]
fn a_start_that_cannot_end_the_old_engine_keeps_it_current() {
    // test_router.py::FailedLoad::test_a_start_that_cannot_end_the_old_engine_keeps_it_current
    let log = Arc::new(Mutex::new(Vec::new()));
    let a = fake_logged("A", Arc::clone(&log));
    let b = fake_logged("B", Arc::clone(&log));
    let h = worker_harness(&[a.clone(), b.clone()], RouterConfig::default());
    let unit_a = as_unit(&a);
    let unit_b = as_unit(&b);
    // A loads.
    let first = h.router.join(&unit_a, &generation_opts(None, ""));
    eventually(|| active_names(&h) == ["A".to_string()]);
    // The request ends so the swap is not held back by it.
    h.router.leave(&first);
    // The swap's victim will not end: the failed swap leaves A current, never starts B, and
    // the waiting request gets the load's error.
    a.set_swap_out_result(Err(ServerFailure::EngineStuck("still releasing".into())));
    let queued = h.router.join(&unit_b, &generation_opts(None, ""));
    eventually(|| queued.live.lock().unwrap().state == TurnState::Failed);
    assert_eq!(
        queued.live.lock().unwrap().error.as_ref().unwrap().message(),
        "B did not load: still releasing"
    );
    assert_eq!(b.load_count.load(Ordering::Relaxed), 0);
    assert_eq!(h.router.current().unwrap().model(), "A");
    assert!(!log_of(&log).iter().any(|event| event == "start:B"));
}

// -- the peak sampler (prometheus.py's router-coupled half) ---------------

/// One high-water mark of `peak_marks`' answer.
fn mark(marks: &[(String, i64)], key: &str) -> Option<i64> {
    marks.iter().find(|(name, _)| name == key).map(|(_, value)| *value)
}

#[test]
fn note_peaks_sums_the_replicas_and_adds_the_router_s_waiting_turns() {
    // test_kv_metrics.py::Server::test_queueing_counts_the_wait_and_the_peaks, at the router's
    // seam: each model's marks are raised to its replicas' figures summed and the router's
    // turns waiting for the model added; the marks never fall (test_peaks_only_rise).
    let a = fake("A");
    a.set_slot_stats(SlotStats { total: 2, active: 1, queue_depth: 2 });
    a.set_kv_cells(KvCell { used_tokens: 100, capacity_tokens: Some(1000) });
    let b = fake("B");
    b.set_slot_stats(SlotStats { total: 2, active: 1, queue_depth: 0 });
    b.set_kv_cells(KvCell { used_tokens: 50, capacity_tokens: Some(1000) });
    let h = harness(&[a.clone(), b.clone()], RouterConfig::default());
    // A turn waits for A (the worker is off): its waiting figure gains the router's queued turn.
    h.router.join(&as_unit(&a), &generation_opts(None, ""));
    h.router.note_peaks();
    assert_eq!(mark(&h.router.peak_marks("A"), "running"), Some(1));
    assert_eq!(mark(&h.router.peak_marks("A"), "waiting"), Some(3)); // the engine's 2 + the turn
    assert_eq!(mark(&h.router.peak_marks("A"), "kv_used_tokens"), Some(100));
    assert_eq!(mark(&h.router.peak_marks("B"), "running"), Some(1));
    assert_eq!(mark(&h.router.peak_marks("B"), "waiting"), Some(0));
    assert_eq!(mark(&h.router.peak_marks("B"), "kv_used_tokens"), Some(50));
    // Lower figures do not lower the marks.
    a.set_slot_stats(SlotStats { total: 2, active: 0, queue_depth: 0 });
    a.set_kv_cells(KvCell { used_tokens: 0, capacity_tokens: Some(1000) });
    h.router.note_peaks();
    assert_eq!(mark(&h.router.peak_marks("A"), "running"), Some(1));
    assert_eq!(mark(&h.router.peak_marks("A"), "waiting"), Some(3));
    assert_eq!(mark(&h.router.peak_marks("A"), "kv_used_tokens"), Some(100));
}

#[test]
fn prom_entries_raise_the_marks_and_pair_metrics_with_counters() {
    // test_kv_metrics.py::Server::test_kv_cells_of_a_running_request's scrape: each entry's
    // peaks are its live figures raised into the high-water marks, and the marks stay.
    let a = fake("A");
    a.set_metrics_report(json!({
        "engine": { "model": "A" },
        "live": {
            "slots": { "total": 2, "active": 2, "queue_depth": 1 },
            "queued": 1,
            "kv": { "used_tokens": 70000, "capacity_tokens": 180224 }
        }
    }));
    let h = harness(&[a.clone()], RouterConfig::default());
    let entries = h.router.prom_entries(&[as_unit(&a)]);
    assert_eq!(entries.len(), 1);
    let (m, snapshot) = &entries[0];
    assert!(snapshot.is_object());
    let peaks = m.get("peaks").expect("the entry carries its peaks");
    assert_eq!(peaks.get("running").and_then(Value::as_i64), Some(2));
    assert_eq!(peaks.get("waiting").and_then(Value::as_i64), Some(1));
    assert_eq!(peaks.get("kv_used_tokens").and_then(Value::as_i64), Some(70000));
    // A second scrape at lower figures: the marks stay (each scrape notes them again).
    a.set_metrics_report(json!({
        "engine": { "model": "A" },
        "live": {
            "slots": { "total": 2, "active": 0, "queue_depth": 0 },
            "queued": 0,
            "kv": { "used_tokens": 0 }
        }
    }));
    let entries = h.router.prom_entries(&[as_unit(&a)]);
    let peaks = entries[0].0.get("peaks").expect("the entry carries its peaks");
    assert_eq!(peaks.get("running").and_then(Value::as_i64), Some(2));
    assert_eq!(peaks.get("waiting").and_then(Value::as_i64), Some(1));
    assert_eq!(peaks.get("kv_used_tokens").and_then(Value::as_i64), Some(70000));
}

#[test]
fn start_telemetry_builds_a_sampler_and_stop_telemetry_stops_it() {
    // test_kv_metrics.py::Server::start's stop_telemetry and test_metrics.py's sampler
    // lifecycle: one sampler over the models' cards; a running one is kept, a stopped one is
    // replaced by a fresh one.
    let a = fake("A");
    let h = harness(&[a.clone()], RouterConfig::default());
    h.router.start_telemetry();
    let sampler = h.router.telemetry().expect("start_telemetry builds a sampler");
    assert!(!sampler.stopped());
    // A running sampler is kept: starting again does not build a second one.
    h.router.start_telemetry();
    assert!(Arc::ptr_eq(&h.router.telemetry().unwrap(), &sampler));
    h.router.stop_telemetry();
    assert!(h.router.telemetry().unwrap().stopped());
    // A stopped sampler is replaced by a fresh one.
    h.router.start_telemetry();
    let fresh = h.router.telemetry().expect("the stopped sampler is replaced");
    assert!(!fresh.stopped());
    assert!(!Arc::ptr_eq(&fresh, &sampler));
    h.router.stop_telemetry();
}
