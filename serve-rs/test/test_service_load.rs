use super::*;
use crate::qwen::Qwen;
use crate::service_core::EngineFacts;
use crate::text::ByteTokenizer;
use serde_json::json;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// An engine the gates never read: they decide on the service's own flags.
struct IdleEngine;
impl EngineFacts for IdleEngine {
    fn max_context(&self) -> u64 {
        4096
    }
}

fn make_core(more_samplers: bool, grammar: bool, grammar_engine: bool) -> ServiceCore<ByteTokenizer> {
    let engine: Arc<dyn EngineFacts> = Arc::new(IdleEngine);
    let mut core = ServiceCore::new(engine, ByteTokenizer, Box::new(Qwen::new()), "m", None);
    core.more_samplers = more_samplers;
    core.grammar = grammar;
    core.grammar_engine = grammar_engine;
    core
}

fn req(pairs: &[(&str, Value)]) -> Map<String, Value> {
    pairs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect()
}

/// test_raw_gates.py::MoreSamplersOff::test_a_sampler_any_raw_api_sets_is_a_400_naming_the_flag.
#[test]
fn a_sampler_the_server_was_not_started_for_is_refused_naming_the_flag() {
    let core = make_core(false, true, true);
    for body in [
        req(&[("tfs", json!(0.9))]),
        req(&[("typical", json!(0.8))]),
        req(&[("top_a", json!(0.2))]),
        req(&[("xtc_probability", json!(0.5))]),
        req(&[("dynatemp_min", json!(0.5)), ("dynatemp_max", json!(1.5))]),
        req(&[("smoothing_factor", json!(0.3))]),
    ] {
        let err = core.require_more_samplers(&body).unwrap_err();
        assert!(err.contains("--more-samplers on"), "{err}");
    }
    // the dynatemp pair names the inserted sampler
    let err = core
        .require_more_samplers(&req(&[("dynatemp_min", json!(0.5)), ("dynatemp_max", json!(1.5))]))
        .unwrap_err();
    assert!(err.starts_with("dynatemp_min:"), "{err}");
}

/// test_raw_gates.py::MoreSamplersOff::test_values_that_switch_nothing_pass.
#[test]
fn values_that_switch_nothing_pass() {
    let core = make_core(false, true, true);
    core.require_more_samplers(&req(&[
        ("tfs", json!(1.0)),
        ("typical", json!(1.0)),
        ("top_a", json!(0.0)),
        ("xtc_probability", json!(0.0)),
        ("smoothing_factor", json!(0.0)),
    ]))
    .unwrap();
    core.require_more_samplers(&req(&[("dynatemp_min", json!(1.0)), ("dynatemp_max", json!(1.0))]))
        .unwrap();
    // and with the flag on, the samplers pass too
    let core = make_core(true, true, true);
    core.require_more_samplers(&req(&[("tfs", json!(0.9))])).unwrap();
}

/// test_grammar.py::test_chat_json_format_is_refused: the JSON formats are refused while grammar
/// is off; the gate's message names the option. A strict schema is its own enforcement.
#[test]
fn a_json_format_the_engine_would_not_enforce_is_refused() {
    let core = make_core(false, false, true);
    for fmt in [
        json!({"type": "json_object"}),
        json!({"type": "json_schema", "json_schema": {"name": "s", "strict": false, "schema": {"type": "object", "properties": {"a": {"type": "integer"}}}}}),
    ] {
        let err = core.require_grammar(Some(&fmt)).unwrap_err();
        assert!(err.contains("need grammar enabled"), "{err}");
    }
    // a strict schema enforces itself: it passes even with grammar off
    let strict =
        json!({"type": "json_schema", "json_schema": {"name": "s", "strict": true, "schema": {"type": "object"}}});
    core.require_grammar(Some(&strict)).unwrap();
    // a text format is not refused; nor is any format once grammar is on
    core.require_grammar(Some(&json!({"type": "text"}))).unwrap();
    core.require_grammar(None).unwrap();
    let core = make_core(false, true, true);
    core.require_grammar(Some(&json!({"type": "json_object"}))).unwrap();
}

/// test_grammar.py::EngineWithoutTheFlag::test_no_key_sent: an engine that cannot take the key
/// gets no grammar, whatever the request asks; an engine that can gets grammar_spec's answer.
#[test]
fn grammar_for_is_gated_on_the_engine_flag() {
    let fmt = json!({"type": "json_schema", "json_schema": {"name": "s", "strict": false, "schema": {"type": "object", "properties": {"a": {"type": "integer"}}}}});
    // the engine has no grammar key: None whatever the request asks
    let core = make_core(false, true, false);
    assert_eq!(core.grammar_for(None, None, None, Some(&fmt), true).unwrap(), None);
    // the engine takes it: grammar_spec's json_schema answer, schema and all
    let core = make_core(false, true, true);
    let spec = core.grammar_for(None, None, None, Some(&fmt), true).unwrap().expect("a grammar");
    assert_eq!(spec.get("kind"), Some(&json!("json_schema")));
    assert_eq!(spec.get("schema"), Some(&fmt["json_schema"]["schema"]));
}

// ─── the model lifecycle: the load/wake/ensure cluster over a scripted engine ───

/// A scripted engine for the lifecycle: every command's answer is set by the test, and every call
/// is recorded so the tests can assert what ran and with what argument.
struct ScriptedEngine {
    alive: bool,
    asleep: bool,
    known_ctx: u64,
    unloaded: bool,
    death_note: String,
    log_path: Option<String>,
    exit_code: Option<i64>,
    restore_s: f64,
    load_status: Option<Map<String, Value>>,
    restart_result: Result<(), ServerFailure>,
    wake_result: Result<(), ServerFailure>,
    reap_result: Result<(), ServerFailure>,
    restart_tries: Mutex<Vec<Option<i64>>>,
    wake_calls: Mutex<usize>,
    vram_reserves: Mutex<Vec<i64>>,
    /// Python's `engine.can_sleep`: the idle-sleep tests set it; the default false is the
    /// trait's "an engine that does not answer the seam keeps the cannot-sleep behaviour".
    can_sleep_answer: bool,
    /// Every `engine.sleep` the service asked for, counted — the idle-sleep thread's proof.
    sleep_calls: Mutex<usize>,
}

impl ScriptedEngine {
    /// A loaded, awake engine that answers every command successfully.
    fn new() -> ScriptedEngine {
        ScriptedEngine {
            alive: true,
            asleep: false,
            known_ctx: 0,
            unloaded: false,
            death_note: String::new(),
            log_path: None,
            exit_code: None,
            restore_s: 0.0,
            load_status: None,
            restart_result: Ok(()),
            wake_result: Ok(()),
            reap_result: Ok(()),
            restart_tries: Mutex::new(Vec::new()),
            wake_calls: Mutex::new(0),
            vram_reserves: Mutex::new(Vec::new()),
            can_sleep_answer: false,
            sleep_calls: Mutex::new(0),
        }
    }
    fn tries(&self) -> Vec<Option<i64>> {
        self.restart_tries.lock().unwrap().clone()
    }
    fn wake_count(&self) -> usize {
        *self.wake_calls.lock().unwrap()
    }
    fn reserves(&self) -> Vec<i64> {
        self.vram_reserves.lock().unwrap().clone()
    }
    fn sleep_count(&self) -> usize {
        *self.sleep_calls.lock().unwrap()
    }
}

impl EngineFacts for ScriptedEngine {
    fn max_context(&self) -> u64 {
        4096
    }
    fn alive(&self) -> Option<bool> {
        Some(self.alive)
    }
    fn asleep(&self) -> bool {
        self.asleep
    }
    fn known_ctx(&self) -> u64 {
        self.known_ctx
    }
    fn unloaded(&self) -> bool {
        self.unloaded
    }
    fn death_note(&self) -> String {
        self.death_note.clone()
    }
    fn log_path(&self) -> Option<String> {
        self.log_path.clone()
    }
    fn exit_code(&self) -> Option<i64> {
        self.exit_code
    }
    fn restore_s(&self) -> f64 {
        self.restore_s
    }
    fn load_status(&self) -> Option<Map<String, Value>> {
        self.load_status.clone()
    }
    fn restart(&self, tries: Option<i64>) -> Result<(), ServerFailure> {
        self.restart_tries.lock().unwrap().push(tries);
        self.restart_result.clone()
    }
    fn reap(&self) -> Result<(), ServerFailure> {
        self.reap_result.clone()
    }
    fn wake(&self, _vram_check: &dyn Fn(Option<&HashMap<u32, u64>>) -> Option<String>) -> Result<(), ServerFailure> {
        *self.wake_calls.lock().unwrap() += 1;
        self.wake_result.clone()
    }
    fn apply_vram_reserve(&self, reserve_mib: i64) -> Result<(), ServerFailure> {
        self.vram_reserves.lock().unwrap().push(reserve_mib);
        Ok(())
    }
    fn can_sleep(&self) -> bool {
        self.can_sleep_answer
    }
    fn sleep(&self, _ram_check: &dyn Fn() -> Result<(), ControlFailure>) -> Result<(), ControlFailure> {
        *self.sleep_calls.lock().unwrap() += 1;
        Ok(())
    }
}

/// A service over a [`ScriptedEngine`]; the second half is the same engine for assertions.
fn lifecycle_core(engine: ScriptedEngine) -> (ServiceCore<ByteTokenizer>, Arc<ScriptedEngine>) {
    let eng = Arc::new(engine);
    let facts: Arc<dyn EngineFacts> = eng.clone();
    let core = ServiceCore::new(facts, ByteTokenizer, Box::new(Qwen::new()), "m", None);
    (core, eng)
}

// ─── the idle-sleep task (Python's `start_idle_sleep`, service_load.py:547-562) ───

/// server.py:799 starts the task per replica; the plan half carries no idle sleep when the
/// model sets none (Python's `not self.idle_sleep_s`).
#[test]
fn the_idle_sleep_plan_refuses_when_no_sleep_is_set() {
    let (core, _eng) = lifecycle_core(ScriptedEngine::new());
    assert_eq!(core.idle_sleep_plan(true, None), None, "no idle sleep carries no task");
}

/// service_load.py:552-554: a driver that cannot suspend the process refuses with the
/// warning and no task. The default engine seam answers no.
#[test]
fn the_idle_sleep_plan_refuses_when_the_driver_cannot_suspend() {
    let (mut core, _eng) = lifecycle_core(ScriptedEngine::new());
    core.idle_sleep_s = 300.0;
    assert_eq!(core.idle_sleep_plan(true, None), None, "the engine cannot sleep");
}

/// service_load.py:549, :555-556: an engine that can sleep starts the task, and the
/// announce line is the caller's to skip (`announce`); the plan answers the seconds.
#[test]
fn the_idle_sleep_plan_starts_when_the_engine_can_sleep() {
    let mut scripted = ScriptedEngine::new();
    scripted.can_sleep_answer = true;
    let (mut core, _eng) = lifecycle_core(scripted);
    core.idle_sleep_s = 300.0;
    assert_eq!(core.idle_sleep_plan(true, Some("/m.basalt")), Some(300.0));
    assert_eq!(core.idle_sleep_plan(false, None), Some(300.0));
}

/// The `loop()` thread (service_load.py:558-562): every `max(1, min(30, idle/4))` seconds it
/// asks the service to sleep after `idle` — and the service's own idle clock says "not idle
/// yet" until the model has truly been idle that long, so a 0.5 s sleep starts about a
/// second in. A failed sleep warns and the loop goes on.
#[test]
fn the_idle_sleep_thread_puts_the_engine_to_sleep_when_idle() {
    let mut scripted = ScriptedEngine::new();
    scripted.can_sleep_answer = true;
    let (mut core, eng) = lifecycle_core(scripted);
    core.idle_sleep_s = 0.5;
    let core = Arc::new(Mutex::new(core));
    spawn_idle_sleep_thread(Arc::clone(&core), 0.5);
    std::thread::sleep(Duration::from_millis(2400));
    assert!(
        eng.sleep_count() >= 1,
        "the thread put the engine to sleep (calls: {})",
        eng.sleep_count()
    );
}

/// ensure_loaded on a running, awake engine is a no-op: no restart, no wake, and the idle clock is
/// left alone (only a real load refreshes it; `load()` is the one that always does).
#[test]
fn an_running_engine_is_not_restarted() {
    let (mut core, eng) = lifecycle_core(ScriptedEngine::new());
    core.ensure_loaded().unwrap();
    assert!(eng.tries().is_empty(), "restart ran: {:?}", eng.tries());
    assert_eq!(eng.wake_count(), 0);
    assert!(core.last_request_at.is_none(), "a no-op load does not refresh the idle clock");
}

/// external_sleep refuses with GpuBusy naming POST /wake, before touching the engine.
#[test]
fn external_sleep_is_refused() {
    let (mut core, eng) = lifecycle_core(ScriptedEngine::new());
    core.external_sleep = true;
    let err = core.ensure_loaded().unwrap_err();
    assert!(matches!(err, ServerFailure::GpuBusy(ref m) if m.contains("POST /wake")), "{err}");
    assert!(eng.tries().is_empty());
}

/// A kept boot error is re-raised for the requests queued behind it — its message and log — rather
/// than retried.
#[test]
fn a_kept_boot_error_is_re_raised() {
    let (mut core, eng) = lifecycle_core(ScriptedEngine::new());
    core.boot_error = Some(ServerFailure::EngineStartError {
        message: "out of memory".into(),
        log: Some("/var/log/basalt/m.log".into()),
        shown: false,
    });
    let err = core.ensure_loaded().unwrap_err();
    match &err {
        ServerFailure::EngineStartError { message, log, .. } => {
            assert_eq!(message, "out of memory");
            assert_eq!(log.as_deref(), Some("/var/log/basalt/m.log"));
        }
        other => panic!("expected an EngineStartError, got {other}"),
    }
    assert!(eng.tries().is_empty(), "a kept boot error is not retried");
}

/// A cold load restarts the engine with the engine's own tries, runs on_loaded and refreshes the
/// idle clock; `loading` clears and the load is a weights load.
#[test]
fn a_cold_load_restarts_the_engine() {
    let (mut core, eng) = lifecycle_core(ScriptedEngine { alive: false, ..ScriptedEngine::new() });
    let calls = Arc::new(AtomicUsize::new(0));
    core.on_loaded = Some(Arc::new({
        let c = calls.clone();
        move || {
            c.fetch_add(1, Ordering::SeqCst);
        }
    }));
    core.ensure_loaded().unwrap();
    assert_eq!(eng.tries(), vec![None], "a non-start-up load uses the engine's own tries");
    assert_eq!(calls.load(Ordering::SeqCst), 1, "on_loaded ran");
    assert!(core.last_request_at.is_some(), "the idle clock is refreshed");
    assert!(!core.loading, "loading clears after the load");
    assert_eq!(core.load_kind, LoadKind::Weights);
}

/// A start-up load tries once, and its failure is marked shown (the swap does not reprint it) and
/// kept in boot_error for the queued requests.
#[test]
fn a_boot_failure_is_kept_while_booting() {
    let (mut core, eng) = lifecycle_core(ScriptedEngine {
        alive: false,
        restart_result: Err(ServerFailure::EngineStartError {
            message: "cuda init failed".into(),
            log: Some("/var/log/basalt/m.log".into()),
            shown: false,
        }),
        ..ScriptedEngine::new()
    });
    core.booting = true;
    let err = core.ensure_loaded().unwrap_err();
    assert_eq!(eng.tries(), vec![Some(1)], "the start-up load tries once");
    match &err {
        ServerFailure::EngineStartError { shown, .. } => assert!(*shown, "the printed error is marked shown"),
        other => panic!("expected an EngineStartError, got {other}"),
    }
    let kept = core.boot_error.clone().expect("boot_error kept");
    match &kept {
        ServerFailure::EngineStartError { message, shown, .. } => {
            assert_eq!(message, "cuda init failed");
            assert!(*shown);
        }
        other => panic!("expected an EngineStartError, got {other}"),
    }
}

/// A blocked wake keeps the engine asleep: GpuBusy naming the blocked memory, nothing else touched.
#[test]
fn a_blocked_wake_keeps_the_model_asleep() {
    let (mut core, eng) = lifecycle_core(ScriptedEngine {
        asleep: true,
        alive: false,
        wake_result: Err(ServerFailure::WakeBlocked("GPU 0 needs 8000 MiB".into())),
        ..ScriptedEngine::new()
    });
    let err = core.ensure_loaded().unwrap_err();
    assert!(matches!(err, ServerFailure::GpuBusy(ref m) if m.contains("cannot wake")), "{err}");
    assert_eq!(eng.wake_count(), 1);
    assert!(eng.tries().is_empty(), "a blocked wake touches nothing else");
    assert_eq!(core.load_kind, LoadKind::Wake);
}

/// A failed wake ends the engine, so the caller loads it again at once: a restart follows the wake.
#[test]
fn a_failed_wake_reloads_the_engine() {
    let (mut core, eng) = lifecycle_core(ScriptedEngine {
        asleep: true,
        alive: false, // the wake failed and the engine ended
        wake_result: Err(ServerFailure::EngineDied("the engine ended".into())),
        ..ScriptedEngine::new()
    });
    core.ensure_loaded().unwrap();
    assert_eq!(eng.wake_count(), 1);
    assert_eq!(eng.tries(), vec![None], "the caller loads it again");
    assert_eq!(core.load_kind, LoadKind::Wake);
}

/// A successful wake restores the engine in place: no restart.
#[test]
fn a_successful_wake_does_not_restart() {
    let (mut core, eng) = lifecycle_core(ScriptedEngine {
        asleep: true,
        alive: true, // the wake restored it
        wake_result: Ok(()),
        restore_s: 1.5,
        ..ScriptedEngine::new()
    });
    core.ensure_loaded().unwrap();
    assert_eq!(eng.wake_count(), 1);
    assert!(eng.tries().is_empty(), "a restored engine is not restarted");
    assert_eq!(core.load_kind, LoadKind::Wake);
}

/// load_progress reports the running load's kind and, for a weights load, the engine's log figures;
/// a wake reports only its kind.
#[test]
fn load_progress_reports_the_running_load() {
    let (mut core, _) = lifecycle_core(ScriptedEngine {
        load_status: Some(json!({ "percent": 42, "gib": 1.5 }).as_object().cloned().unwrap()),
        ..ScriptedEngine::new()
    });
    assert!(core.load_progress().is_none(), "no load running");
    core.loading = true;
    core.load_kind = LoadKind::Weights;
    let prog = core.load_progress().unwrap();
    assert_eq!(prog["kind"], json!("weights"));
    assert_eq!(prog["percent"], json!(42));
    assert_eq!(prog["gib"], json!(1.5));
    core.load_kind = LoadKind::Wake;
    let prog = core.load_progress().unwrap();
    assert_eq!(prog["kind"], json!("wake"));
    assert_eq!(prog.get("percent"), None, "a wake has no engine log figures");
}

/// stop() ends the lifecycle: a load that has not started yet reports the server is stopping.
#[test]
fn stop_ends_the_lifecycle() {
    let (mut core, _) = lifecycle_core(ScriptedEngine { alive: false, ..ScriptedEngine::new() });
    core.stop();
    assert!(core.stopping.load(Ordering::SeqCst));
    let err = core.ensure_loaded().unwrap_err();
    assert!(matches!(err, ServerFailure::EngineDied(ref m) if m == "the server is stopping"), "{err}");
}

/// _say_died's wording: a death note already in the error stands alone; a different note is
/// appended; an unknown note leaves the message bare. The log is named when there is one.
#[test]
fn the_died_line_explains_the_note() {
    let (core, _) = lifecycle_core(ScriptedEngine {
        death_note: "CUDA error".into(),
        log_path: Some("/var/log/basalt/m.log".into()),
        ..ScriptedEngine::new()
    });
    let line = core.died_line(&ServerFailure::EngineDied("CUDA error at layer 5".into()));
    assert_eq!(
        line,
        "[server] warning: CUDA error at layer 5 (the next request restarts it, log /var/log/basalt/m.log)"
    );
    let line = core.died_line(&ServerFailure::EngineDied("the engine ended".into()));
    assert_eq!(
        line,
        "[server] warning: the engine ended: CUDA error (the next request restarts it, log /var/log/basalt/m.log)"
    );

    let (core, _) = lifecycle_core(ScriptedEngine {
        death_note: String::new(),
        log_path: None,
        ..ScriptedEngine::new()
    });
    let line = core.died_line(&ServerFailure::EngineDied("the engine ended".into()));
    assert_eq!(line, "[server] warning: the engine ended (the next request restarts it)");
}

/// A VRAM floor any readable free memory clears loads without a wait.
#[test]
fn a_satisfied_vram_floor_loads() {
    let (mut core, eng) = lifecycle_core(ScriptedEngine { alive: false, ..ScriptedEngine::new() });
    core.min_free_vram_mib = 1; // any readable free VRAM clears this; an unreadable one skips the check
    core.ensure_loaded().unwrap();
    assert_eq!(eng.tries(), vec![None]);
}

/// A VRAM floor above the free memory is refused after the wait window, naming the floor and who
/// holds the GPU. (Waits the 15s window: the free reading stays below the floor.)
#[test]
fn an_unsatisfied_vram_floor_is_refused() {
    let (mut core, _) = lifecycle_core(ScriptedEngine { alive: false, ..ScriptedEngine::new() });
    // A readable GPU is the premise: with none, free_vram_mib is None, the floor check is
    // skipped and the load succeeds, so there is nothing to refuse. Skip the same way vram.rs
    // skips its live NVML tests on a machine without a card.
    if core.free_vram_mib().is_none() {
        return;
    }
    core.min_free_vram_mib = 1_000_000; // above any card
    let err = core.ensure_loaded().unwrap_err();
    assert!(matches!(err, ServerFailure::GpuBusy(ref m) if m.contains("the GPU is in use")), "{err}");
    let ServerFailure::GpuBusy(m) = &err else { unreachable!() };
    assert!(m.contains("min_free_vram_mib"), "{m}");
    assert!(m.contains("stays unloaded until that is free"), "{m}");
}

/// before_load runs before the engine, and neither a successful nor a non-zero-exit hook bars the
/// load (Python's subprocess.run only raises on OSError/timeout).
#[test]
fn before_load_runs_and_a_failure_loads_anyway() {
    let (mut core, eng) = lifecycle_core(ScriptedEngine { alive: false, ..ScriptedEngine::new() });
    core.before_load = Some("true".into());
    core.ensure_loaded().unwrap();
    assert_eq!(eng.tries(), vec![None], "the hook does not bar the load");

    let (mut core, eng) = lifecycle_core(ScriptedEngine { alive: false, ..ScriptedEngine::new() });
    core.before_load = Some("exit 3".into());
    core.ensure_loaded().unwrap();
    assert_eq!(eng.tries(), vec![None], "a non-zero exit is not a failure");
}

/// A VRAM reserve set before a load is reapplied after it.
#[test]
fn a_vram_reserve_is_reapplied_after_a_load() {
    let (mut core, eng) = lifecycle_core(ScriptedEngine { alive: false, ..ScriptedEngine::new() });
    core.vram_reserve = Some(2048);
    core.ensure_loaded().unwrap();
    assert_eq!(eng.reserves(), vec![2048]);
}

/// A runtime load (not the start-up's) uses the configured start_tries.
#[test]
fn a_runtime_load_uses_the_configured_tries() {
    let (mut core, eng) = lifecycle_core(ScriptedEngine { alive: false, ..ScriptedEngine::new() });
    core.start_tries = Some(3);
    core.ensure_loaded().unwrap();
    assert_eq!(eng.tries(), vec![Some(3)]);
}

/// wake_vram_check: nothing parked (or nothing recorded) is free; a card with free VRAM above its
/// need is free; a card below its need names itself after the wait window.
#[test]
fn the_wake_vram_check_reports_who_holds_the_memory() {
    let (core, _) = lifecycle_core(ScriptedEngine::new());
    assert_eq!(core.wake_vram_check(None), None, "nothing parked is free");
    assert_eq!(core.wake_vram_check(Some(&HashMap::new())), None, "an empty park is free");
    // a card whose need any readable free clears is free (an unreadable card also passes)
    let mut parked = HashMap::new();
    parked.insert(0u32, 1u64);
    assert_eq!(core.wake_vram_check(Some(&parked)), None);
    // a need above any card is short: after the window the card names itself. Only a readable
    // card can be short — with no GPU every reading is None and the check finds nothing, so
    // this is skipped the same way vram.rs skips its live NVML tests without a card.
    if crate::vram::free_mib(0).is_some() {
        let mut big = HashMap::new();
        big.insert(0u32, 1_000_000_000u64);
        let who = core.wake_vram_check(Some(&big)).expect("a card below its need is reported");
        assert!(who.contains("GPU 0 needs"), "{who}");
        assert!(who.contains("the model stays asleep until that is free"), "{who}");
    }
}

// ─── the control commands: the ported service operations over a scripted engine ───

/// A scripted engine for the control operations: every command's answer is set by the test, and
/// every call is recorded (Python's `ControlledEngine` in test_sleep.py).
struct ControlEngine {
    alive: bool,
    asleep: bool,
    can_sleep: bool,
    sleep_result: Result<(), ControlFailure>,
    sleep_calls: Mutex<usize>,
    trim_answer: Result<Map<String, Value>, ControlFailure>,
    trace_answer: Result<Map<String, Value>, ControlFailure>,
    clear_cache_answer: Result<Map<String, Value>, ControlFailure>,
    vram_answer: Result<Map<String, Value>, ControlFailure>,
    unload_result: Result<(), ServerFailure>,
    unload_calls: Mutex<usize>,
    held: Option<i64>,
}

impl ControlEngine {
    /// A loaded, awake engine that answers every control command successfully.
    fn new() -> ControlEngine {
        ControlEngine {
            alive: true,
            asleep: false,
            can_sleep: true,
            sleep_result: Ok(()),
            sleep_calls: Mutex::new(0),
            trim_answer: Ok(Map::new()),
            trace_answer: Ok(Map::new()),
            clear_cache_answer: Ok(Map::new()),
            vram_answer: Ok(Map::new()),
            unload_result: Ok(()),
            unload_calls: Mutex::new(0),
            held: None,
        }
    }
    fn sleep_count(&self) -> usize {
        *self.sleep_calls.lock().unwrap()
    }
    fn unload_count(&self) -> usize {
        *self.unload_calls.lock().unwrap()
    }
}

impl EngineFacts for ControlEngine {
    fn max_context(&self) -> u64 {
        4096
    }
    fn alive(&self) -> Option<bool> {
        Some(self.alive)
    }
    fn asleep(&self) -> bool {
        self.asleep
    }
    fn can_sleep(&self) -> bool {
        self.can_sleep
    }
    fn sleep(&self, _ram_check: &dyn Fn() -> Result<(), ControlFailure>) -> Result<(), ControlFailure> {
        *self.sleep_calls.lock().unwrap() += 1;
        self.sleep_result.clone()
    }
    fn supports_trim(&self) -> bool {
        true
    }
    fn trim(&self) -> Result<Map<String, Value>, ControlFailure> {
        self.trim_answer.clone()
    }
    fn supports_trace(&self) -> bool {
        true
    }
    fn trace(&self) -> Result<Map<String, Value>, ControlFailure> {
        self.trace_answer.clone()
    }
    fn supports_clear_cache(&self) -> bool {
        true
    }
    fn clear_cache(&self) -> Result<Map<String, Value>, ControlFailure> {
        self.clear_cache_answer.clone()
    }
    fn supports_vram(&self) -> bool {
        true
    }
    fn vram(&self, _reserve_mib: Option<i64>) -> Result<Map<String, Value>, ControlFailure> {
        self.vram_answer.clone()
    }
    fn supports_unload(&self) -> bool {
        true
    }
    fn unload(&self) -> Result<(), ServerFailure> {
        *self.unload_calls.lock().unwrap() += 1;
        self.unload_result.clone()
    }
    fn held_mib(&self) -> Option<i64> {
        self.held
    }
}

/// A service over a [`ControlEngine`]; the second half is the same engine for assertions.
fn control_core(engine: ControlEngine) -> (ServiceCore<ByteTokenizer>, Arc<ControlEngine>) {
    let eng = Arc::new(engine);
    let facts: Arc<dyn EngineFacts> = eng.clone();
    let core = ServiceCore::new(facts, ByteTokenizer, Box::new(Qwen::new()), "m", None);
    (core, eng)
}

/// test_sleep.py's sleeping engine: the SLEEP command runs and the model answers "asleep"; an
/// external sleep holds the GPU until POST /wake, a held one does not.
#[test]
fn a_sleeping_engine_answers_asleep() {
    let (mut core, eng) = control_core(ControlEngine::new());
    let out = core.sleep(None, None, false).unwrap();
    assert_eq!(out.status, "asleep");
    assert_eq!(eng.sleep_count(), 1);
    assert!(!core.external_sleep, "a held sleep does not hold the GPU");

    let (mut core, eng) = control_core(ControlEngine::new());
    let out = core.sleep(None, None, true).unwrap();
    assert_eq!(out.status, "asleep");
    assert!(core.external_sleep, "an external sleep holds the GPU until POST /wake");
    assert_eq!(eng.sleep_count(), 1);
}

/// test_sleep.py:182-184's unsupported engine: an engine without the sleep command answers the
/// refusal, and the engine is never asked.
#[test]
fn an_engine_without_the_sleep_command_is_unsupported() {
    let (mut core, eng) = control_core(ControlEngine {
        can_sleep: false,
        ..ControlEngine::new()
    });
    let out = core.sleep(None, None, false).unwrap();
    assert_eq!(out.status, "unsupported");
    assert_eq!(out.reason.as_deref(), Some("this engine cannot sleep"));
    assert_eq!(eng.sleep_count(), 0, "the engine is never asked");
}

/// test_sleep_control.py:101-107's RAM refusal: a RamShort leaves the model awake, and the
/// outcome carries the refusal's numbers (Python's `.fields`).
#[test]
fn a_ram_refusal_leaves_the_model_awake() {
    let (mut core, _) = control_core(ControlEngine {
        sleep_result: Err(ControlFailure::Ram(RamShort::new(1, 2, 3, false))),
        ..ControlEngine::new()
    });
    let out = core.sleep(None, None, false).unwrap();
    assert_eq!(out.status, "no ram");
    assert_eq!(out.reason.as_deref(), Some("the GPU state would not fit in RAM"));
    assert_eq!(out.fields.get("ram_free_mib").and_then(Value::as_i64), Some(1));
    assert_eq!(out.fields.get("state_mib").and_then(Value::as_i64), Some(2));
    assert_eq!(out.fields.get("keep_mib").and_then(Value::as_i64), Some(3));
}

/// test_sleep_control.py:108's engine that ended: a sleep of nothing answers "not loaded".
#[test]
fn a_sleep_of_nothing_answers_not_loaded() {
    let (mut core, eng) = control_core(ControlEngine {
        alive: false,
        ..ControlEngine::new()
    });
    let out = core.sleep(None, None, false).unwrap();
    assert_eq!(out.status, "not loaded");
    assert_eq!(eng.sleep_count(), 0);
}

/// test_sleep.py:255-269's idle sleep: before the idle clock runs out the engine is left awake
/// ("busy"); a refused idle sleep is remembered, and the next one answers without asking the
/// engine again.
#[test]
fn an_idle_sleep_waits_for_the_idle_clock() {
    let (mut core, eng) = control_core(ControlEngine::new());
    core.last_request_at = Some(now());
    let out = core.sleep(Some(60.0), None, false).unwrap();
    assert_eq!(out.status, "busy");
    assert_eq!(out.reason.as_deref(), Some("not idle for 60 s yet"));
    assert_eq!(eng.sleep_count(), 0);

    // The idle clock has run out: the engine sleeps, and the refusal is remembered.
    let (mut core, eng) = control_core(ControlEngine {
        sleep_result: Err(ControlFailure::Refused("the engine refused".into())),
        ..ControlEngine::new()
    });
    core.last_request_at = Some(now() - 120.0);
    let out = core.sleep(Some(60.0), None, false).unwrap();
    assert_eq!(out.status, "unsupported");
    assert_eq!(out.reason.as_deref(), Some("the engine refused"));
    let out = core.sleep(Some(60.0), None, false).unwrap();
    assert_eq!(out.status, "unsupported");
    assert_eq!(
        out.reason.as_deref(),
        Some("the engine refused an idle sleep after the last request")
    );
    assert_eq!(eng.sleep_count(), 1, "the remembered refusal is not asked again");
}

/// test_lifecycle.py's unload: a loaded engine stops ("unloaded"), and nothing loaded answers
/// "not loaded" without the engine being asked.
#[test]
fn the_unload_answers_the_engine() {
    let (mut core, eng) = control_core(ControlEngine::new());
    let out = core.unload(None).unwrap();
    assert_eq!(out.status, "unloaded");
    assert_eq!(eng.unload_count(), 1);

    let (mut core, eng) = control_core(ControlEngine {
        alive: false,
        ..ControlEngine::new()
    });
    let out = core.unload(None).unwrap();
    assert_eq!(out.status, "not loaded");
    assert_eq!(eng.unload_count(), 0);
}

/// test_trim.py's trim: the engine's answer rides the outcome, nothing loaded answers "not
/// loaded", and an asleep engine does not trim.
#[test]
fn the_trim_answers_the_engine() {
    let (mut core, _) = control_core(ControlEngine {
        trim_answer: Ok({
            let mut answer = Map::new();
            answer.insert("before_mib".into(), Value::from(100));
            answer.insert("after_mib".into(), Value::from(200));
            answer
        }),
        ..ControlEngine::new()
    });
    let out = core.trim(Duration::from_secs_f64(TRIM_FIFO_WAIT_S)).unwrap();
    assert_eq!(out.get("status").and_then(Value::as_str), Some("ok"));
    assert_eq!(out.get("before_mib").and_then(Value::as_i64), Some(100));
    assert_eq!(out.get("after_mib").and_then(Value::as_i64), Some(200));

    let (mut core, _) = control_core(ControlEngine {
        alive: false,
        ..ControlEngine::new()
    });
    let out = core.trim(Duration::from_secs_f64(TRIM_FIFO_WAIT_S)).unwrap();
    assert_eq!(out.get("status").and_then(Value::as_str), Some("not loaded"));

    let (mut core, _) = control_core(ControlEngine {
        asleep: true,
        ..ControlEngine::new()
    });
    let out = core.trim(Duration::from_secs_f64(TRIM_FIFO_WAIT_S)).unwrap();
    assert_eq!(out.get("status").and_then(Value::as_str), Some("asleep"));
}

/// test_trace.py and test_cache_clear.py's answers: the engine's dump and the cache's figures
/// ride the outcome; a cache clear of nothing is refused.
#[test]
fn the_trace_and_cache_clear_answer_the_engine() {
    let (core, _) = control_core(ControlEngine {
        trace_answer: Ok({
            let mut answer = Map::new();
            answer.insert("path".into(), Value::String("/tmp/trace.json".into()));
            answer
        }),
        clear_cache_answer: Ok({
            let mut answer = Map::new();
            answer.insert("cleared".into(), Value::from(7));
            answer
        }),
        ..ControlEngine::new()
    });
    let out = core.trace().unwrap();
    assert_eq!(out.get("path").and_then(Value::as_str), Some("/tmp/trace.json"));
    let out = core.clear_cache().unwrap();
    assert_eq!(out.get("cleared").and_then(Value::as_i64), Some(7));

    let (core, _) = control_core(ControlEngine {
        alive: false,
        ..ControlEngine::new()
    });
    let err = core.clear_cache().unwrap_err();
    assert!(
        matches!(err, ControlFailure::Refused(ref message) if message.contains("not loaded")),
        "{err:?}"
    );
}

/// test_vram_queue.py's resize: with no request running the reserve applies at once, the engine
/// is asked, and the reserve is remembered.
#[test]
fn a_vram_resize_applies_at_once_when_nothing_runs() {
    let (mut core, _) = control_core(ControlEngine {
        vram_answer: Ok({
            let mut answer = Map::new();
            answer.insert("vram_free_mib".into(), Value::from(4096));
            answer
        }),
        ..ControlEngine::new()
    });
    let (out, starts_worker) = core.vram(Some(2048)).unwrap();
    assert_eq!(out.get("status").and_then(Value::as_str), Some("ok"));
    assert_eq!(out.get("vram_free_mib").and_then(Value::as_i64), Some(4096));
    assert!(!starts_worker, "an applied resize needs no worker");
    assert_eq!(core.vram_reserve, Some(2048), "the reserve is remembered");
}

/// test_vram_queue.py's queued resize: with a request running the resize queues and the worker
/// must take it; the reserve is not applied yet.
#[test]
fn a_vram_resize_during_a_request_is_queued() {
    let (mut core, _) = control_core(ControlEngine::new());
    core.status.lock().unwrap().busy = true;
    let (out, starts_worker) = core.vram(Some(2048)).unwrap();
    assert_eq!(out.get("status").and_then(Value::as_str), Some("pending"));
    assert_eq!(out.get("reserve_mib").and_then(Value::as_i64), Some(2048));
    assert!(starts_worker, "the queued resize needs the worker");
    assert_eq!(core.vram_reserve, None, "the queued resize is not applied yet");
}

#[test]
fn before_load_hook_times_out_and_kills_hung_command() {
    let started = std::time::Instant::now();
    let err = run_before_load_hook("sleep 10", Duration::from_millis(60)).unwrap_err();
    assert!(err.contains("timed out"), "{err}");
    assert!(started.elapsed() < Duration::from_secs(2), "hook timed out promptly: {:?}", started.elapsed());
}

#[test]
fn close_also_closes_vision_workdir() {
    let vision = crate::vision::Vision::new(false);
    let dir = vision.dir.clone();
    assert!(dir.is_dir());
    let (core, _) = control_core(ControlEngine::new());
    let mut core = core.with_vision(Arc::new(Mutex::new(vision)));
    core.close().unwrap();
    assert!(!dir.exists(), "ServiceCore::close cleans up the vision workdir");
}
