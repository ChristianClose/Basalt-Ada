use super::*;
use crate::engine_solo::{SoloFlow, SoloYield};
use crate::logprobs::PickToken;
use crate::qwen::Qwen;
use crate::service_core::{EngineFacts, EnginePass};
use crate::service_finish::{HistoryRow, LiveEntry, RequestStatus};
use crate::text::ByteTokenizer;
use crate::tool_calls::EventKind;
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::Ordering;

/// A scripted engine: the facts the unit reads back, nothing more.
struct TestEngine {
    max_context: u64,
    batch: u64,
    alive: Option<bool>,
    model_path: Option<String>,
}
impl EngineFacts for TestEngine {
    fn max_context(&self) -> u64 {
        self.max_context
    }
    fn batch(&self) -> u64 {
        self.batch
    }
    fn alive(&self) -> Option<bool> {
        self.alive
    }
    fn model_path(&self) -> Option<String> {
        self.model_path.clone()
    }
}

fn engine(batch: u64, alive: Option<bool>, model_path: Option<&str>) -> Arc<dyn EngineFacts> {
    Arc::new(TestEngine {
        max_context: 4096,
        batch,
        alive,
        model_path: model_path.map(|p| p.to_string()),
    })
}

fn core_for(eng: Arc<dyn EngineFacts>) -> ServiceCore<ByteTokenizer> {
    ServiceCore::new(eng, ByteTokenizer, Box::new(Qwen::new()), "m", None)
}

fn unit_for(eng: Arc<dyn EngineFacts>, vision_card: Option<i64>) -> ServiceUnit<ByteTokenizer> {
    ServiceUnit::new(core_for(eng), vision_card)
}

// -- the chat run seam --------------------------------------------------

/// A scripted engine that replays one reply and records every prompt it is handed — the shape
/// `service_run.rs`'s `ReplayEngine` gives the service's own tests.
struct ChatReplayEngine {
    reply: Vec<u32>,
    prompts: Mutex<Vec<Vec<u32>>>,
}

impl EngineFacts for ChatReplayEngine {
    fn max_context(&self) -> u64 {
        4096
    }
    fn generate(
        &self,
        pass: &mut EnginePass<'_>,
        emit: &mut dyn FnMut(SoloYield) -> SoloFlow,
    ) -> Result<(), SoloFailure> {
        // Record the prompt (Python's `Rec.generate` appends `list(ids)`).
        let ids: Vec<u32> = match &mut pass.prompt {
            PassPrompt::Ids(v) => v.to_vec(),
            PassPrompt::Text(pt) => pt.ids(),
        };
        self.prompts.lock().unwrap().push(ids);
        for &token in self.reply.iter() {
            let yielded = SoloYield::Token(PickToken {
                id: token as i64,
                lp: None,
            });
            if emit(yielded) == SoloFlow::Stop {
                return Ok(());
            }
        }
        Ok(())
    }
}

/// The reply's tokens: the script's text plus the turn's end, as `ReplayEngine` scripts them.
fn scripted_reply(text: &str) -> Vec<u32> {
    let tok = ByteTokenizer;
    let mut ids = tok.encode_simple(text, true);
    ids.extend_from_slice(&tok.encode_simple(crate::qwen4::IM_END, true));
    ids
}

fn chat_args(prompt: ChatPrompt) -> ChatRunArgs {
    ChatRunArgs {
        prompt,
        thinking: false,
        tools: None,
        max_new: 100,
        sampling: Some(Map::new()),
        cancel: Arc::new(crate::engine_control::WakeEvent::new()),
        force: None,
        session: None,
        live: None,
        stream_tools: false,
        pin_session: false,
        embeddings: None,
    }
}

/// The chat `run` seam reaches `ServiceCore::run`: a chat request handed to the unit comes out
/// as the service's own items — the reply's events and the done line — over a scripted engine.
/// Python's chat routes drive `svc.run(...)` the same way (`handler_chat.py`).
#[test]
fn a_chat_request_reaches_the_service_run_through_the_seam() {
    let tok = ByteTokenizer;
    let prompt_ids = tok.encode_simple("hi", false);
    let engine = Arc::new(ChatReplayEngine {
        reply: scripted_reply("hello from the engine"),
        prompts: Mutex::new(Vec::new()),
    });
    let unit = unit_for(engine.clone(), None);
    let mut texts = String::new();
    let mut done = false;
    let result = unit.run(chat_args(ChatPrompt::Ids(prompt_ids.clone())), &mut |item| {
        match item {
            ServiceItem::Event(ev) if ev.kind == EventKind::Content => {
                texts.push_str(&ev.text);
                ServiceFlow::Continue
            }
            ServiceItem::Done(_) => {
                done = true;
                ServiceFlow::Continue
            }
            _ => ServiceFlow::Continue,
        }
    });
    assert!(result.is_ok(), "the run completed: {result:?}");
    assert_eq!(
        texts, "hello from the engine",
        "the reply's events came through"
    );
    assert!(done, "the run emitted its done line");
    let prompts = engine.prompts.lock().unwrap();
    assert_eq!(prompts.len(), 1, "the engine saw the prompt once");
    assert_eq!(prompts[0], prompt_ids, "the ids prompt reached the engine");
}

/// The prepare seam: a handler converts its request, prepares it on the unit, and runs the
/// settled prompt back through the same seam — Python's `handler_chat.py` order (prepare on the
/// granted replica after the load, then `svc.run`), over the replaying engine. All three chat
/// routes convert their own messages and then share this pair of seams.
#[test]
fn a_handler_prepares_a_request_and_runs_it_through_the_seam() {
    let engine = Arc::new(ChatReplayEngine {
        reply: scripted_reply("prepared and run"),
        prompts: Mutex::new(Vec::new()),
    });
    let template = crate::chat_template::ChatTemplate::new(include_str!("../../serve/chat_template.jinja"))
        .expect("the qwen template compiles");
    let unit = ServiceUnit::new(
        ServiceCore::new(engine.clone(), ByteTokenizer, Box::new(Qwen::new()), "m", None)
            .with_template(template, false),
        None,
    );
    // The request as the client sent it; the converter is the route's own (the OpenAI route's here).
    let req = serde_json::json!({"messages": [{"role": "user", "content": "hi"}]});
    let (messages, _tools, _kw) = crate::frontend::openai_to_messages(&req, false).expect("converts");
    // Thinking off: the settled request then needs no wrap-up continuation pass, so the engine
    // reads the prepared prompt exactly once.
    let mut kwargs = Map::new();
    kwargs.insert("enable_thinking".to_string(), serde_json::json!(false));
    let prepared = unit
        .prepare(&ChatPrepareArgs {
            messages: &messages,
            tools: None,
            kwargs: &kwargs,
            max_new: 100,
            force: None,
        })
        .expect("the seam prepares on the unit's core");
    assert!(
        matches!(prepared.prompt, ChatPrompt::Ids(_)),
        "an ids engine encodes the prompt"
    );
    assert_eq!(prepared.max_new, 100, "the asked cap fits the context and stays");
    assert!(!prepared.thinking, "the request's thinking switch settles off");
    // The settled request runs through the same seam: its prompt, thinking and cap become the
    // run's args, exactly as the handler feeds them back.
    let mut texts = String::new();
    let result = unit.run(
        ChatRunArgs {
            prompt: prepared.prompt,
            thinking: prepared.thinking,
            tools: None,
            max_new: prepared.max_new,
            sampling: Some(Map::new()),
            cancel: Arc::new(crate::engine_control::WakeEvent::new()),
            force: None,
            session: None,
            live: None,
            stream_tools: false,
            pin_session: false,
            embeddings: prepared.embeddings,
        },
        &mut |item| match item {
            ServiceItem::Event(ev) if ev.kind == EventKind::Content => {
                texts.push_str(&ev.text);
                ServiceFlow::Continue
            }
            _ => ServiceFlow::Continue,
        },
    );
    assert!(result.is_ok(), "the run completed: {result:?}");
    assert_eq!(texts, "prepared and run", "the prepared prompt's reply came back");
    let prompts = engine.prompts.lock().unwrap();
    assert_eq!(prompts.len(), 1, "the engine read the prepared prompt once");
}

/// The default of the seam: a unit that carries no service refuses to prepare, worded as the
/// run seam's refusal is — the chat routes' shared 5xx for a model without a service.
#[test]
fn a_unit_without_a_service_refuses_to_prepare() {
    struct Bare;
    impl RouterUnit for Bare {
        fn model(&self) -> String {
            "bare".to_string()
        }
        fn gpu_indices(&self) -> Option<Vec<i64>> {
            None
        }
        fn gpu_index(&self) -> Option<i64> {
            None
        }
        fn vision_card(&self) -> Option<i64> {
            None
        }
        fn reading(&self) -> usize {
            0
        }
        fn expected_slots(&self) -> Option<usize> {
            None
        }
        fn batch(&self) -> usize {
            0
        }
        fn load(&self) -> Result<(), ServerFailure> {
            Ok(())
        }
        fn stop(&self) {}
    }
    let messages = [serde_json::json!({"role": "user", "content": "hi"})];
    let kwargs = Map::new();
    let failure = Bare
        .prepare(&ChatPrepareArgs {
            messages: &messages,
            tools: None,
            kwargs: &kwargs,
            max_new: 100,
            force: None,
        })
        .expect_err("the bare unit refuses");
    match failure {
        PrepareFailure::Request(crate::errors::RequestError::Client(text)) => {
            assert!(text.contains("cannot prepare"), "the refusal says so: {text}");
        }
        other => panic!("not a client refusal: {other:?}"),
    }
}

/// The text case of the seam: a rendered text prompt reaches the engine as a `PromptText` —
/// the unit builds it from the core's tokenizer and the engine counts it (Python's text path,
/// `service_prompt.py`'s `_prepare_text`).
#[test]
fn a_text_chat_prompt_reaches_the_engine_through_the_seam() {
    let tok = ByteTokenizer;
    let engine = Arc::new(ChatReplayEngine {
        reply: scripted_reply("hello"),
        prompts: Mutex::new(Vec::new()),
    });
    let unit = unit_for(engine.clone(), None);
    let result = unit.run(
        chat_args(ChatPrompt::Text {
            text: "hi".to_string(),
            plain: Vec::new(),
            cuts: Vec::new(),
            tail: String::new(),
            clip: false,
            asked: false,
        }),
        &mut |_| ServiceFlow::Continue,
    );
    assert!(result.is_ok(), "the run completed: {result:?}");
    let prompts = engine.prompts.lock().unwrap();
    assert_eq!(prompts.len(), 1, "the engine saw the prompt once");
    assert_eq!(
        prompts[0],
        <ByteTokenizer as PromptTokenizer>::encode(&tok, "hi", true, &[], &[]),
        "the rendered text reached the engine, encoded through the core's tokenizer"
    );
}

fn live(busy: bool, first_token: Option<f64>) -> LiveEntry {
    LiveEntry {
        status: Arc::new(Mutex::new(RequestStatus {
            busy,
            first_token,
            ..Default::default()
        })),
        rate: Arc::new(Mutex::new(VecDeque::new())),
    }
}

#[test]
fn the_unit_states_the_models_facts() {
    let mut core = core_for(engine(0, Some(true), None));
    core.gpu_index = 3;
    let unit = ServiceUnit::new(core, Some(2));
    assert_eq!(unit.model(), "m");
    assert_eq!(unit.gpu_indices(), None, "no multi-card pinning yet: none reads as the single card");
    assert_eq!(unit.gpu_index(), Some(3));
    assert_eq!(unit.vision_card(), Some(2));
    assert_eq!(unit.served_names(), vec!["m".to_string()], "no model file: only the model name");
}

#[test]
fn the_more_samplers_flag_comes_through_the_seam() {
    // Python's `require_more_samplers` (service_load.py:334-338) reads `self.more_samplers`
    // (service_core.py:326) off the service the request takes: the unit must state it, and
    // the request gates read it off the unit (openai.rs's chat route, handler_raw.rs's raw
    // routes, anthropic.rs's messages route).
    let mut core = core_for(engine(0, Some(true), None));
    assert!(!core.more_samplers, "a fresh core reads the flag off, as ServiceCore::new sets it");
    let off = ServiceUnit::new(core_for(engine(0, Some(true), None)), None);
    assert!(!off.more_samplers(), "a server started without the flag reads off");
    core.more_samplers = true;
    let on = ServiceUnit::new(core, None);
    assert!(
        on.more_samplers(),
        "the service's --more-samplers flag reaches the request gate"
    );
}

#[test]
fn served_names_adds_the_engine_model_files_name() {
    let unit = unit_for(engine(0, Some(true), Some("/models/qwen.gguf")), None);
    assert_eq!(
        unit.served_names(),
        vec!["m".to_string(), "qwen.gguf".to_string()]
    );
    assert_eq!(unit.engine_model_path(), Some("/models/qwen.gguf".to_string()));
}

#[test]
fn reading_counts_the_live_requests_with_no_token_yet() {
    let mut core = core_for(engine(0, Some(true), None));
    core.live_reqs.push(live(true, None)); // reading: busy, no token
    core.live_reqs.push(live(true, None)); // reading
    core.live_reqs.push(live(true, Some(1.0))); // decoding: has a token, not reading
    core.live_reqs.push(live(false, None)); // idle: not busy, not reading
    let unit = ServiceUnit::new(core, None);
    assert_eq!(unit.reading(), 2);
}

#[test]
fn the_engine_facts_come_through_the_seam() {
    let unit = unit_for(engine(8, Some(true), None), None);
    assert_eq!(unit.batch(), 8);
    assert_eq!(unit.expected_slots(), Some(8));
    assert!(unit.alive());
    assert!(unit.loaded());
}

#[test]
fn an_engine_that_states_no_slots_says_nothing() {
    let unit = unit_for(engine(0, Some(true), None), None);
    assert_eq!(unit.batch(), 0);
    assert_eq!(unit.expected_slots(), None);
}

#[test]
fn a_dead_engine_reads_as_not_alive() {
    let unit = unit_for(engine(4, Some(false), None), None);
    assert!(!unit.alive());
    assert!(!unit.loaded());
}

#[test]
fn the_lifecycle_flags_round_trip_through_the_seam() {
    let mut core = core_for(engine(0, Some(true), None));
    core.before_load = Some("nvidia-smi".to_string());
    core.totals_since = 100.0;
    core.last_request_at = Some(42.0);
    let unit = ServiceUnit::new(core, None);

    assert!(!unit.loading());
    unit.set_loading(true);
    assert!(unit.loading());

    unit.set_load_kind("wake");
    assert_eq!(unit.core.lock().unwrap().load_kind.as_str(), "wake");
    unit.set_load_kind("weights");
    assert_eq!(unit.core.lock().unwrap().load_kind.as_str(), "weights");

    assert!(!unit.external_sleep());
    unit.set_external_sleep(true);
    assert!(unit.external_sleep());

    assert!(unit.before_load(), "a pre-load hook forces the serial path");
    assert_eq!(unit.last_request_at(), Some(42.0));
    assert_eq!(unit.started_at(), 100.0);
}

/// An engine that reports its load's progress from its log — Python's `engine.load_status`,
/// which `Service.load_progress` merges into the progress dict (service_load.py:41-46).
struct StatusEngine;
impl EngineFacts for StatusEngine {
    fn max_context(&self) -> u64 {
        4096
    }
    fn load_status(&self) -> Option<serde_json::Map<String, serde_json::Value>> {
        let mut map = serde_json::Map::new();
        map.insert("percent".to_string(), serde_json::json!(42));
        Some(map)
    }
}

/// Python's `Service.load_progress` (service_load.py:41-46): None when no load runs; for a
/// weights load the kind with the engine's own status merged in, for a wake the kind alone.
/// The `/health` 503 reads percent and kind off it (handler.py:511-524).
#[test]
fn load_progress_reports_the_running_load() {
    let unit = ServiceUnit::new(core_for(engine(0, Some(true), None)), None);
    assert_eq!(unit.load_progress(), None, "no load runs");

    unit.set_loading(true);
    assert_eq!(
        unit.load_progress(),
        Some(serde_json::json!({"kind": "weights"})),
        "an engine with no status adds nothing"
    );

    unit.set_load_kind("wake");
    assert_eq!(
        unit.load_progress(),
        Some(serde_json::json!({"kind": "wake"})),
        "a wake reads no engine status"
    );

    let unit = ServiceUnit::new(core_for(Arc::new(StatusEngine)), None);
    unit.set_loading(true);
    assert_eq!(
        unit.load_progress(),
        Some(serde_json::json!({"kind": "weights", "percent": 42})),
        "the engine's own progress merges in"
    );
    unit.set_load_kind("wake");
    assert_eq!(
        unit.load_progress(),
        Some(serde_json::json!({"kind": "wake"})),
        "the merge is for a weights load only"
    );
}

#[test]
fn load_of_a_healthy_engine_is_a_no_op_that_touches_the_idle_clock() {
    let unit = unit_for(engine(0, Some(true), None), None);
    assert!(unit.last_request_at().is_none(), "a fresh service has not answered");
    unit.load().expect("a loaded engine needs no load");
    assert!(unit.last_request_at().is_some(), "load refreshes the idle clock");
}

#[test]
fn stop_ends_the_service() {
    let unit = unit_for(engine(0, Some(true), None), None);
    unit.stop();
    assert!(unit.core.lock().unwrap().stopping.load(Ordering::SeqCst));
}

/// The unit's `run_state_report` states the core's run state at the wall clock: an idle loaded
/// engine states `idle` with no figures, a live request states its own state, and a dead engine
/// states `unloaded`.
#[test]
fn the_unit_reports_the_cores_run_state() {
    // a loaded, awake engine with no requests: idle, with no figures to report
    let unit = unit_for(engine(0, Some(true), None), None);
    let report = unit.run_state_report();
    assert_eq!(report["state"], "idle");
    assert!(report["prompt_tokens"].is_null());
    assert!(report["tok_s"].is_null());

    // a live request reading its prompt: the unit states the core's reading
    let mut core = core_for(engine(0, Some(true), None));
    core.live_reqs.push(live(true, None));
    let unit = ServiceUnit::new(core, None);
    assert_eq!(unit.run_state_report()["state"], "reading");

    // a dead engine with nothing running: unloaded
    let unit = unit_for(engine(0, Some(false), None), None);
    assert_eq!(unit.run_state_report()["state"], "unloaded");
}

/// The unit reports the core's status port: the slot rows, the slot stats and the KV cells, all
/// delegated to the core at the wall clock.
#[test]
fn the_unit_reports_the_cores_slot_table_and_stats() {
    let unit = unit_for(engine(2, Some(true), None), None);
    // slot_table_rows: the core builds one row per slot the engine's batch states
    let rows = unit.slot_table_rows();
    assert_eq!(rows.len(), 2, "batch 2 states two slots");
    assert!(rows.iter().all(|row| row.is_object()), "each row is a report");
    // slot_stats: the core's slot arithmetic — two slots, none running
    let stats = unit.slot_stats();
    assert_eq!(stats.total, 2);
    assert_eq!(stats.active, 0);
    // kv_cells: the core reads them off its own slot table and the engine's INFO
    let cells = unit.kv_cells();
    assert_eq!(cells.used_tokens, 0, "an idle engine holds no cells");
}

/// The unit's `/metrics` report and Prometheus snapshot carry the core's real figures; the
/// hardware block reads the fallback, as the seam carries no sampler.
#[test]
fn the_unit_reports_the_cores_metrics_and_prom() {
    let unit = unit_for(engine(1, Some(true), None), None);
    let report = unit.metrics_report(false);
    for key in [
        "engine", "live", "requests", "best", "experts_map", "gaps", "started", "totals",
        "conversation", "hardware", "hardware_static", "history",
    ] {
        assert!(report.get(key).is_some(), "missing {key}");
    }
    assert!(report.get("slots").is_none(), "without slots");
    // the Prometheus snapshot: the counters as they stand
    let snap = unit.prom_report();
    assert!(snap["kv_refused"].is_object());
    assert!(snap["finished"].is_object());
    assert_eq!(snap["drafts_offered"], 0);
}

/// The unit's history reports the core's finished requests (newest last), and its speeds ride
/// the core's rate windows.
#[test]
fn the_unit_reports_the_cores_history_and_speeds() {
    let mut core = core_for(engine(1, Some(true), None));
    core.history.push_back(HistoryRow {
        id: "r_0001".to_string(),
        output_tokens: 5,
        ..Default::default()
    });
    let unit = ServiceUnit::new(core, None);
    // history: newest last, one row per finished request, without a pool GPU
    let history = unit.history();
    assert_eq!(history.len(), 1);
    assert_eq!(history[0]["id"], "r_0001");
    assert_eq!(history[0]["output_tokens"], 5);
    assert!(history[0].get("gpu").is_none(), "a service that shares no pool's GPU");
    // telemetry_extra: the speeds block the hardware history records
    let extra = unit.telemetry_extra();
    assert!(extra.get("tok_s").is_some());
    assert!(extra.get("prefill_tok_s_mean").is_some());
    assert!(extra.get("slot_tok_s").is_some());
}

/// The unit's `/status` and `/v1/status` bodies carry the core's real figures, delegated at the
/// wall clock; the machine block reads the fallback, as the seam carries no sampler.
#[test]
fn the_unit_reports_the_cores_status_and_v1_status() {
    // a loaded, awake engine with no requests: idle
    let unit = unit_for(engine(1, Some(true), None), None);
    // status_body: the /status report — an idle engine is not busy and states no phase
    let body = unit.status_body();
    assert_eq!(body["busy"], false);
    assert!(body["phase"].is_null());
    assert_eq!(body["generated"], 0);
    // v1_status: the /v1/status report — the model's identity and a loaded engine
    let v1 = unit.v1_status();
    assert_eq!(v1["service"], "basalt");
    assert_eq!(v1["model"], "m");
    assert_eq!(v1["loaded"], true, "an awake engine is loaded");
    assert!(v1.get("concurrency").is_some());
}

// -----------------------------------------------------------------------
// Hang suspect 2: reproduction test.
// -----------------------------------------------------------------------

/// An engine whose generation blocks until the test releases it — stands in for a long
/// generation so a test can observe what `run_raw` holds while one is in flight.
struct GatedEngine {
    gate: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
}
impl EngineFacts for GatedEngine {
    fn max_context(&self) -> u64 {
        200000
    }
    fn generate(
        &self,
        _pass: &mut crate::service_core::EnginePass<'_>,
        _emit: &mut dyn FnMut(crate::engine_solo::SoloYield) -> crate::engine_solo::SoloFlow,
    ) -> Result<(), crate::engine_solo::SoloFailure> {
        // Block until the test releases, standing in for a long generation.
        let release = self.gate.lock().unwrap().take();
        if let Some(release) = release {
            let _ = release.recv();
        }
        Ok(())
    }
}

/// Suspect 2: `ServiceUnit::run_raw` locks the core mutex (`service_unit.rs:544`) and holds
/// it across the whole generation (`core.run_raw` at `:586`), so a status read that needs the
/// core — a concurrent `/v1/models` or `/status` poll — blocks until the generation ends. With
/// more concurrent polls than the CPU count this queues the whole server. The test drives one
/// generation (blocked inside the engine) and checks whether a status read completes while it
/// runs. On the current code the read blocks, so the test FAILS (it reproduces the hang).
#[test]
fn a_running_generation_holds_the_core_mutex_so_status_reads_block() {
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let engine: Arc<dyn EngineFacts> = Arc::new(GatedEngine {
        gate: Mutex::new(Some(release_rx)),
    });
    let unit = Arc::new(ServiceUnit::new(core_for(engine), None));

    // Drive one raw generation on a background thread: it locks the core and blocks inside
    // the engine's generate — the "long /v1/completions" of the suspect.
    let runner = Arc::clone(&unit);
    let generation = std::thread::spawn(move || {
        let args = RawRunArgs {
            prompt: "Tell me a story.".to_string(),
            suffix: String::new(),
            max_tokens: 8,
            sampling: serde_json::Value::Null,
            session: None,
            pin_session: false,
            cancel: Arc::new(crate::engine_control::WakeEvent::new()),
            live: None,
        };
        runner.run_raw(args, &mut |_item| ServiceFlow::Continue)
    });

    // Let the generation lock the core and block inside the engine.
    std::thread::sleep(Duration::from_millis(150));

    // A status read needs the core (the "concurrent status poll"). Run it on a thread and
    // give it a bounded wait: with the defect it blocks behind the core mutex.
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let reader = Arc::clone(&unit);
    let status = std::thread::spawn(move || {
        let _ = reader.status_body();
        let _ = done_tx.send(());
    });
    let status_completed = done_rx.recv_timeout(Duration::from_millis(500)).is_ok();

    // Clean up: release the generation, then reap both threads.
    release_tx.send(()).expect("the test releases the generation");
    let _ = generation.join().expect("the generation thread completes");
    let _ = status.join().expect("the status thread completes");

    assert!(
        status_completed,
        "REPRO suspect 2: a status read should not block behind a running generation, but \
             run_raw holds the core mutex (service_unit.rs:544) across the whole generation \
             (core.run_raw at :586), so the read waits for it"
    );
}

/// Suspect 2's deadlock shape, two requests: a single-stream engine whose first request's
/// gated generation holds the FIFO turn, and a second request queued behind it. The second
/// request's turn wait must poll the FIFO WITHOUT the core's mutex — if it held the lock
/// (the naive release-around-the-generation fix), the first request's settle could never
/// re-take the lock to give the turn back, and the two would hang forever. The test releases
/// the first generation and checks the second request completes; a status read runs while
/// both are in flight, so the core's mutex must be free throughout.
#[test]
fn two_concurrent_requests_neither_turn_wait_nor_generation_holds_the_core_mutex() {
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let engine: Arc<dyn EngineFacts> = Arc::new(GatedEngine {
        gate: Mutex::new(Some(release_rx)),
    });
    let unit = Arc::new(ServiceUnit::new(core_for(engine), None));

    let raw_args = |prompt: &str| RawRunArgs {
        prompt: prompt.to_string(),
        suffix: String::new(),
        max_tokens: 8,
        sampling: serde_json::Value::Null,
        session: None,
        pin_session: false,
        cancel: Arc::new(crate::engine_control::WakeEvent::new()),
        live: None,
    };

    // Request A: its gated generation holds the FIFO turn while it runs. The result rides a
    // channel so a stuck A fails the test instead of hanging it.
    let (a_done_tx, a_done_rx) = std::sync::mpsc::channel();
    let runner = Arc::clone(&unit);
    let a = std::thread::spawn(move || {
        let result = runner.run_raw(raw_args("A."), &mut |_item| ServiceFlow::Continue);
        let _ = a_done_tx.send(result.is_ok());
    });
    // Let A lock the core, queue, take the turn and block inside the engine.
    std::thread::sleep(Duration::from_millis(150));

    // Request B: queued behind A's turn. Its turn wait must not hold the core's mutex, or A's
    // settle (which needs the lock to give the turn back) would never run.
    let (b_done_tx, b_done_rx) = std::sync::mpsc::channel();
    let runner = Arc::clone(&unit);
    let b = std::thread::spawn(move || {
        let result = runner.run_raw(raw_args("B."), &mut |_item| ServiceFlow::Continue);
        let _ = b_done_tx.send(result.is_ok());
    });
    // Let B reach its turn wait, polling the FIFO A holds.
    std::thread::sleep(Duration::from_millis(150));

    // A status read while both are in flight: the core's mutex must be free.
    let (status_done_tx, status_done_rx) = std::sync::mpsc::channel();
    let reader = Arc::clone(&unit);
    let status = std::thread::spawn(move || {
        let _ = reader.status_body();
        let _ = status_done_tx.send(());
    });
    let status_completed = status_done_rx.recv_timeout(Duration::from_millis(500)).is_ok();

    // Release A's generation; A settles and gives the turn back, B takes it and runs (the
    // gate is already taken, so B's generation returns at once).
    release_tx.send(()).expect("the test releases the generation");
    let a_ok = a_done_rx.recv_timeout(Duration::from_secs(5)).unwrap_or(false);
    let b_ok = b_done_rx.recv_timeout(Duration::from_secs(5)).unwrap_or(false);
    let _ = status.join();
    let _ = a.join();
    let _ = b.join();

    assert!(status_completed, "a status read must not block behind the queued pair");
    assert!(
        a_ok,
        "REPRO suspect 2 (two-request shape): request A must complete once its generation \
             is released — its settle needs the core's mutex, which request B's turn wait must \
             not be holding while it polls the FIFO"
    );
    assert!(
        b_ok,
        "REPRO suspect 2 (two-request shape): request B's turn wait must complete once A \
             gives the turn back — with the core's mutex held across the turn wait, B polls the \
             FIFO while holding the lock and A's settle deadlocks against it"
    );
}

#[test]
fn chat_run_does_not_hold_core_mutex_during_generation_or_turn_wait() {
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let engine: Arc<dyn EngineFacts> = Arc::new(GatedEngine {
        gate: Mutex::new(Some(release_rx)),
    });
    let unit = Arc::new(ServiceUnit::new(core_for(engine), None));

    let (a_tx, a_rx) = std::sync::mpsc::channel();
    let runner = Arc::clone(&unit);
    let a = std::thread::spawn(move || {
        let res = runner.run(chat_args(ChatPrompt::Ids(vec![1, 2])), &mut |_| {
            ServiceFlow::Continue
        });
        let _ = a_tx.send(res.is_ok());
    });
    std::thread::sleep(Duration::from_millis(120));

    let (b_tx, b_rx) = std::sync::mpsc::channel();
    let runner = Arc::clone(&unit);
    let b = std::thread::spawn(move || {
        let res = runner.run(chat_args(ChatPrompt::Ids(vec![3, 4])), &mut |_| {
            ServiceFlow::Continue
        });
        let _ = b_tx.send(res.is_ok());
    });
    std::thread::sleep(Duration::from_millis(120));

    let (status_tx, status_rx) = std::sync::mpsc::channel();
    let reader = Arc::clone(&unit);
    let status = std::thread::spawn(move || {
        let _ = reader.status_body();
        let _ = status_tx.send(());
    });
    let status_ok = status_rx.recv_timeout(Duration::from_millis(500)).is_ok();

    release_tx.send(()).unwrap();
    let a_ok = a_rx.recv_timeout(Duration::from_secs(5)).unwrap_or(false);
    let b_ok = b_rx.recv_timeout(Duration::from_secs(5)).unwrap_or(false);
    let _ = status.join();
    let _ = a.join();
    let _ = b.join();

    assert!(status_ok, "status_body must not block behind ServiceUnit::run");
    assert!(a_ok, "first chat request completes");
    assert!(b_ok, "queued chat request completes without deadlocking on core mutex");
}

#[test]
fn unit_exposes_dialect_late_system_and_anthropic_think_unasked() {
    let mistral = crate::mistral5::Mistral5::new();
    let mut core = ServiceCore::new(
        engine(0, Some(true), None),
        ByteTokenizer,
        Box::new(mistral),
        "mistral5",
        None,
    );
    core.anthropic_think_unasked = false;
    let unit = ServiceUnit::new(core, None);
    assert!(unit.late_system());
    assert!(!unit.anthropic_think_unasked());

    let default_unit = unit_for(engine(0, Some(true), None), None);
    assert!(!default_unit.late_system());
    assert!(default_unit.anthropic_think_unasked());
}

#[test]
fn unit_load_releases_core_lock_so_loading_and_status_do_not_block() {
    struct GatedLoadEngine {
        entered: std::sync::mpsc::Sender<()>,
        release: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
        alive: std::sync::atomic::AtomicBool,
    }
    impl EngineFacts for GatedLoadEngine {
        fn max_context(&self) -> u64 {
            4096
        }
        fn alive(&self) -> Option<bool> {
            Some(self.alive.load(Ordering::SeqCst))
        }
        fn load_status(&self) -> Option<Map<String, Value>> {
            let mut m = Map::new();
            m.insert("percent".into(), serde_json::json!(42.0));
            Some(m)
        }
        fn restart(&self, _tries: Option<i64>) -> Result<(), ServerFailure> {
            let _ = self.entered.send(());
            if let Some(rx) = self.release.lock().unwrap().take() {
                let _ = rx.recv();
            }
            self.alive.store(true, Ordering::SeqCst);
            Ok(())
        }
    }

    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let eng: Arc<dyn EngineFacts> = Arc::new(GatedLoadEngine {
        entered: entered_tx,
        release: Mutex::new(Some(release_rx)),
        alive: std::sync::atomic::AtomicBool::new(false),
    });
    let unit = Arc::new(ServiceUnit::new(core_for(eng), None));

    let loader_unit = Arc::clone(&unit);
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let loader = std::thread::spawn(move || {
        let _ = done_tx.send(loader_unit.load());
    });
    entered_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("unit.load reached restart()");

    let probe_unit = Arc::clone(&unit);
    let (probe_tx, probe_rx) = std::sync::mpsc::channel();
    let probe = std::thread::spawn(move || {
        let loading = probe_unit.loading();
        let prog = probe_unit.load_progress();
        let status = probe_unit.status_body();
        let _ = probe_tx.send((loading, prog, status));
    });
    let (loading, prog, _status) = probe_rx
        .recv_timeout(Duration::from_millis(500))
        .expect("loading/load_progress/status_body must not block on core mutex during unit.load()");
    assert!(loading, "unit.loading() reads true while load is in flight");
    assert_eq!(prog.as_ref().and_then(|v| v.get("percent")).and_then(|v| v.as_f64()), Some(42.0));

    release_tx.send(()).unwrap();
    assert!(done_rx.recv_timeout(Duration::from_secs(2)).unwrap().is_ok());
    let _ = probe.join();
    let _ = loader.join();
    assert!(!unit.loading());
}

#[test]
fn unit_prepare_embeddings_guard_is_per_request_and_unlinks_on_drop() {
    let mut vision = crate::vision::Vision::new(false);
    let dir = vision.dir.clone();
    vision.load_image = Arc::new(|src, _allowed| Ok(src.as_bytes().to_vec()));
    vision.normalize = Box::new(|raw| Ok(raw.to_vec()));
    vision.enc = Box::new(|_img, out| {
        std::fs::write(out, b"sve-bytes").map_err(|e| e.to_string())?;
        Ok("OK 7 2 2 5".to_string())
    });
    let template = crate::chat_template::ChatTemplate::new(include_str!(
        "../../serve/chat_template.jinja"
    ))
    .unwrap();
    let core = ServiceCore::new(
        engine(0, Some(true), None),
        ByteTokenizer,
        Box::new(Qwen::new()),
        "qwen",
        None,
    )
    .with_template(template, false)
    .with_vision(Arc::new(Mutex::new(vision)));
    let unit = ServiceUnit::new(core, None);

    let media_req = serde_json::json!({"messages": [{
        "role": "user",
        "content": [
            {"type": "text", "text": "look"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}
        ]
    }]});
    let (with_image, _, _) = crate::frontend::openai_to_messages(&media_req, false).unwrap();
    let kwargs = Map::new();
    let prep_media = unit
        .prepare(&ChatPrepareArgs {
            messages: &with_image,
            tools: None,
            kwargs: &kwargs,
            max_new: 0,
            force: None,
        })
        .expect("media request prepares");
    let emb_path = std::path::PathBuf::from(
        &prep_media
            .embeddings
            .as_ref()
            .expect("media prepare owns EmbeddingsGuard")
            .0,
    );
    assert!(emb_path.exists(), "embeddings file exists after prepare");

    let text_req = serde_json::json!({"messages": [{"role": "user", "content": "hi"}]});
    let (text_only, _, _) = crate::frontend::openai_to_messages(&text_req, false).unwrap();
    let prep_text = unit
        .prepare(&ChatPrepareArgs {
            messages: &text_only,
            tools: None,
            kwargs: &kwargs,
            max_new: 0,
            force: None,
        })
        .expect("text request prepares");
    assert!(prep_text.embeddings.is_none());
    assert!(
        emb_path.exists(),
        "second concurrent prepare must not clobber first request's embeddings file"
    );

    drop(prep_media);
    assert!(
        !emb_path.exists(),
        "dropping ChatPrepared unlinks its per-request embeddings file"
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn unit_prepare_with_down_vision_does_not_deadlock_on_fifo() {
    struct DownVisionEngine {
        restarts: std::sync::atomic::AtomicUsize,
        alive: std::sync::atomic::AtomicBool,
    }
    impl EngineFacts for DownVisionEngine {
        fn max_context(&self) -> u64 {
            4096
        }
        fn alive(&self) -> Option<bool> {
            Some(self.alive.load(Ordering::SeqCst))
        }
        fn restart(&self, _tries: Option<i64>) -> Result<(), ServerFailure> {
            self.restarts.fetch_add(1, Ordering::SeqCst);
            self.alive.store(true, Ordering::SeqCst);
            Ok(())
        }
    }

    struct FakeVisionEngine;
    impl crate::vision::VisionEngine for FakeVisionEngine {
        fn encode_images(
            &mut self,
            jobs: &[(std::path::PathBuf, std::path::PathBuf)],
            _register: bool,
        ) -> Result<Vec<String>, String> {
            for (_, out) in jobs {
                std::fs::write(out, b"sve-bytes").map_err(|e| e.to_string())?;
            }
            Ok(vec!["OK 7 2 2 5".to_string(); jobs.len()])
        }
        fn encode_video(
            &mut self,
            _video: &std::path::Path,
            _out: &std::path::Path,
            _words: &str,
        ) -> Result<String, String> {
            Ok("OK 0 0 0 0".to_string())
        }
    }
    let mut vision = crate::vision::Vision::new(false);
    let dir = vision.dir.clone();
    vision.in_engine = true;
    vision.engine = Some(Box::new(FakeVisionEngine));
    vision.load_image = Arc::new(|src, _allowed| Ok(src.as_bytes().to_vec()));
    vision.normalize = Box::new(|raw| Ok(raw.to_vec()));
    // `in_engine` is true and `eng.alive()` is initially false, exercising `encode_items`'s
    // FIFO-held `ensure_loaded()` path without deadlocking on the non-reentrant FIFO.
    let eng = Arc::new(DownVisionEngine {
        restarts: std::sync::atomic::AtomicUsize::new(0),
        alive: std::sync::atomic::AtomicBool::new(false),
    });
    let template = crate::chat_template::ChatTemplate::new(include_str!(
        "../../serve/chat_template.jinja"
    ))
    .unwrap();
    let core = ServiceCore::new(
        eng.clone(),
        ByteTokenizer,
        Box::new(Qwen::new()),
        "qwen",
        None,
    )
    .with_template(template, false)
    .with_vision(Arc::new(Mutex::new(vision)));
    let unit = Arc::new(ServiceUnit::new(core, None));

    let media_req = serde_json::json!({"messages": [{
        "role": "user",
        "content": [
            {"type": "text", "text": "look"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}
        ]
    }]});
    let (with_image, _, _) = crate::frontend::openai_to_messages(&media_req, false).unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let u = Arc::clone(&unit);
    let handle = std::thread::spawn(move || {
        let kwargs = Map::new();
        let res = u.prepare(&ChatPrepareArgs {
            messages: &with_image,
            tools: None,
            kwargs: &kwargs,
            max_new: 0,
            force: None,
        });
        let _ = tx.send(res.is_ok());
    });
    let ok = rx
        .recv_timeout(Duration::from_secs(2))
        .expect("unit.prepare must not deadlock on non-reentrant FIFO when vision is down");
    assert!(ok, "unit.prepare succeeds after reloading");
    assert_eq!(eng.restarts.load(Ordering::SeqCst), 1);
    let _ = handle.join();
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn unit_prepare_downloads_media_outside_vision_lock() {
    let mut vision = crate::vision::Vision::new(false);
    let dir = vision.dir.clone();
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let release_rx = Arc::new(Mutex::new(release_rx));
    vision.load_image = Arc::new(move |src, _allowed| {
        let _ = entered_tx.send(());
        let _ = release_rx.lock().unwrap().recv_timeout(Duration::from_secs(2));
        Ok(src.as_bytes().to_vec())
    });
    vision.normalize = Box::new(|raw| Ok(raw.to_vec()));
    vision.enc = Box::new(|_img, out| {
        std::fs::write(out, b"sve-bytes").map_err(|e| e.to_string())?;
        Ok("OK 7 2 2 5".to_string())
    });
    let vision_arc = Arc::new(Mutex::new(vision));
    let template = crate::chat_template::ChatTemplate::new(include_str!(
        "../../serve/chat_template.jinja"
    ))
    .unwrap();
    let core = ServiceCore::new(
        engine(0, Some(true), None),
        ByteTokenizer,
        Box::new(Qwen::new()),
        "qwen",
        None,
    )
    .with_template(template, false)
    .with_vision(Arc::clone(&vision_arc));
    let unit = Arc::new(ServiceUnit::new(core, None));

    let media_req = serde_json::json!({"messages": [{
        "role": "user",
        "content": [
            {"type": "text", "text": "look"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}
        ]
    }]});
    let (with_image, _, _) = crate::frontend::openai_to_messages(&media_req, false).unwrap();
    let u = Arc::clone(&unit);
    let handle = std::thread::spawn(move || {
        let kwargs = Map::new();
        u.prepare(&ChatPrepareArgs {
            messages: &with_image,
            tools: None,
            kwargs: &kwargs,
            max_new: 0,
            force: None,
        })
    });

    entered_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("load_image started");
    let lock_free = vision_arc.try_lock().is_ok();
    let _ = release_tx.send(());
    let res = handle.join().expect("prepare thread joined");
    assert!(lock_free, "vision.lock() must not be held during load_image downloads");
    assert!(res.is_ok());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn control_load_releases_core_lock_so_model_and_served_names_never_stall() {
    struct BlockingLoadEngine {
        entered: Mutex<Option<std::sync::mpsc::Sender<()>>>,
        release: Mutex<std::sync::mpsc::Receiver<()>>,
        alive: std::sync::atomic::AtomicBool,
    }
    impl EngineFacts for BlockingLoadEngine {
        fn max_context(&self) -> u64 {
            4096
        }
        fn alive(&self) -> Option<bool> {
            Some(self.alive.load(Ordering::SeqCst))
        }
        fn model_path(&self) -> Option<String> {
            Some("/models/qwen.gguf".to_string())
        }
        fn restart(&self, _tries: Option<i64>) -> Result<(), ServerFailure> {
            if let Some(tx) = self.entered.lock().unwrap().take() {
                let _ = tx.send(());
            }
            let _ = self.release.lock().unwrap().recv_timeout(Duration::from_secs(2));
            self.alive.store(true, Ordering::SeqCst);
            Ok(())
        }
    }
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let eng = Arc::new(BlockingLoadEngine {
        entered: Mutex::new(Some(entered_tx)),
        release: Mutex::new(release_rx),
        alive: std::sync::atomic::AtomicBool::new(false),
    });
    let core = ServiceCore::new(eng, ByteTokenizer, Box::new(Qwen::new()), "qwen", None);
    let unit = Arc::new(ServiceUnit::new(core, None));

    let u = Arc::clone(&unit);
    let handle = std::thread::spawn(move || u.control_load());
    entered_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("control_load entered restart");

    assert!(unit.core.try_lock().is_ok(), "core.lock() must be released during control_load");
    assert_eq!(unit.model(), "qwen");
    assert_eq!(unit.served_names(), vec!["qwen".to_string(), "qwen.gguf".to_string()]);
    assert!(unit.loading());

    let _ = release_tx.send(());
    assert!(handle.join().unwrap().is_ok());
    assert!(!unit.loading());
}

#[test]
fn batch_mode_concurrent_reloads_run_restart_once_without_blocking_health() {
    struct BatchReloadEngine {
        restarts: std::sync::atomic::AtomicUsize,
        alive: std::sync::atomic::AtomicBool,
        entered: Mutex<Option<std::sync::mpsc::Sender<()>>>,
        release: Mutex<std::sync::mpsc::Receiver<()>>,
    }
    impl EngineFacts for BatchReloadEngine {
        fn max_context(&self) -> u64 {
            4096
        }
        fn batch(&self) -> u64 {
            4
        }
        fn alive(&self) -> Option<bool> {
            Some(self.alive.load(Ordering::SeqCst))
        }
        fn restart(&self, _tries: Option<i64>) -> Result<(), ServerFailure> {
            self.restarts.fetch_add(1, Ordering::SeqCst);
            if let Some(tx) = self.entered.lock().unwrap().take() {
                let _ = tx.send(());
            }
            let _ = self.release.lock().unwrap().recv_timeout(Duration::from_secs(2));
            self.alive.store(true, Ordering::SeqCst);
            Ok(())
        }
        fn generate(
            &self,
            _pass: &mut crate::service_core::EnginePass<'_>,
            _emit: &mut dyn FnMut(crate::engine_solo::SoloYield) -> crate::engine_solo::SoloFlow,
        ) -> Result<(), crate::engine_solo::SoloFailure> {
            Ok(())
        }
    }

    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let eng = Arc::new(BatchReloadEngine {
        restarts: std::sync::atomic::AtomicUsize::new(0),
        alive: std::sync::atomic::AtomicBool::new(false),
        entered: Mutex::new(Some(entered_tx)),
        release: Mutex::new(release_rx),
    });
    let core = ServiceCore::new(eng.clone(), ByteTokenizer, Box::new(Qwen::new()), "qwen-batch", None);
    let unit = Arc::new(ServiceUnit::new(core, None));

    let make_args = || ChatRunArgs {
        prompt: ChatPrompt::Ids(vec![1, 2, 3]),
        thinking: false,
        tools: None,
        max_new: 4,
        sampling: None,
        cancel: Arc::new(crate::engine_control::WakeEvent::new()),
        force: None,
        session: None,
        live: None,
        stream_tools: false,
        pin_session: false,
        embeddings: None,
    };

    let u1 = Arc::clone(&unit);
    let t1 = std::thread::spawn(move || u1.run(make_args(), &mut |_| ServiceFlow::Continue));
    entered_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("first batch request entered restart");

    let u2 = Arc::clone(&unit);
    let t2 = std::thread::spawn(move || u2.run(make_args(), &mut |_| ServiceFlow::Continue));
    // Give the second batch request time to reach ensure_loaded_shared (it holds no FIFO turn).
    std::thread::sleep(Duration::from_millis(80));

    assert!(unit.core.try_lock().is_ok(), "core.lock() must stay free during batch reload");
    assert_eq!(unit.model(), "qwen-batch");
    assert!(unit.loading());
    assert_eq!(
        eng.restarts.load(Ordering::SeqCst),
        1,
        "concurrent batch requests must not invoke restart() twice"
    );

    let _ = release_tx.send(());
    assert!(t1.join().unwrap().is_ok());
    assert!(t2.join().unwrap().is_ok());
    assert_eq!(eng.restarts.load(Ordering::SeqCst), 1);
    assert!(!unit.loading());
}

#[test]
fn telemetry_sampler_and_metrics_report_do_not_deadlock() {
    let core = ServiceCore::new(
        engine(4096, Some(true), None),
        ByteTokenizer,
        Box::new(Qwen::new()),
        "qwen",
        None,
    );
    let unit = Arc::new(ServiceUnit::new(core, None));
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let entered_tx = Mutex::new(Some(entered_tx));
    let release_rx = Mutex::new(Some(release_rx));
    let u_extra = Arc::clone(&unit);
    let extra: Arc<dyn Fn() -> Map<String, Value> + Send + Sync> = Arc::new(move || {
        if let Some(tx) = entered_tx.lock().unwrap().take() {
            let _ = tx.send(());
        }
        if let Some(rx) = release_rx.lock().unwrap().take() {
            let _ = rx.recv_timeout(Duration::from_secs(2));
        }
        u_extra
            .telemetry_extra()
            .as_object()
            .cloned()
            .unwrap_or_default()
    });
    let tel = Arc::new(Telemetry::build(Some(vec![]), Some(extra), None, |_| {
        panic!("no GPU factory calls for empty gpu_indices")
    }));
    unit.set_telemetry(Some(Arc::clone(&tel)));

    entered_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("telemetry extra callback started");

    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let u_reader = Arc::clone(&unit);
    let reader = std::thread::spawn(move || {
        let _ = u_reader.metrics_report(true);
        let _ = u_reader.v1_status();
        let _ = done_tx.send(());
    });

    done_rx
        .recv_timeout(Duration::from_secs(1))
        .expect("metrics_report and v1_status must not block or deadlock against Telemetry::extra");
    let _ = release_tx.send(());
    reader.join().expect("reader thread joined");
    tel.stop();
    tel.join();
}

#[test]
fn idle_unload_plan_and_thread_wake_immediately_on_stop() {
    struct UnloadableEngine;
    impl EngineFacts for UnloadableEngine {
        fn max_context(&self) -> u64 {
            4096
        }
        fn supports_unload(&self) -> bool {
            true
        }
    }
    let mut core = ServiceCore::new(
        Arc::new(UnloadableEngine),
        ByteTokenizer,
        Box::new(Qwen::new()),
        "qwen",
        None,
    );
    assert_eq!(core.idle_unload_plan(), None);
    core.idle_unload_s = 120.0;
    let stopping = Arc::clone(&core.stopping);
    let stop_cv = Arc::clone(&core.stop_cv);
    let idle = core.idle_unload_plan().expect("positive idle_unload_s returns plan");
    assert_eq!(idle, 120.0);

    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let calls_c = Arc::clone(&calls);
    let handle = crate::service_load::spawn_idle_unload_thread(
        stopping,
        stop_cv,
        idle,
        Box::new(move |_| {
            calls_c.fetch_add(1, Ordering::SeqCst);
            Ok(crate::service_core::Outcome::new("busy", None, Map::new()))
        }),
    );
    // Stop must wake the condvar immediately rather than sleeping 30 seconds.
    let t0 = std::time::Instant::now();
    core.stop();
    handle.join().expect("idle unload thread exited cleanly");
    assert!(t0.elapsed() < Duration::from_secs(2), "idle unload thread did not wake promptly");
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

#[test]
fn control_ops_do_not_hold_core_mutex_across_engine_io() {
    use std::sync::Barrier;

    struct GateEngine {
        entered: Barrier,
        release: Barrier,
        asleep: AtomicBool,
        alive: AtomicBool,
    }
    impl GateEngine {
        fn new() -> Self {
            Self {
                entered: Barrier::new(2),
                release: Barrier::new(2),
                asleep: AtomicBool::new(false),
                alive: AtomicBool::new(true),
            }
        }
        fn pause(&self) {
            self.entered.wait();
            self.release.wait();
        }
    }
    impl EngineFacts for GateEngine {
        fn max_context(&self) -> u64 {
            4096
        }
        fn alive(&self) -> Option<bool> {
            Some(self.alive.load(Ordering::SeqCst))
        }
        fn asleep(&self) -> bool {
            self.asleep.load(Ordering::SeqCst)
        }
        fn can_sleep(&self) -> bool {
            true
        }
        fn supports_trim(&self) -> bool {
            true
        }
        fn supports_unload(&self) -> bool {
            true
        }
        fn supports_trace(&self) -> bool {
            true
        }
        fn trim(&self) -> Result<Map<String, Value>, ControlFailure> {
            self.pause();
            Ok(Map::new())
        }
        fn sleep(
            &self,
            _ram_check: &dyn Fn() -> Result<(), ControlFailure>,
        ) -> Result<(), ControlFailure> {
            self.pause();
            self.asleep.store(true, Ordering::SeqCst);
            Ok(())
        }
        fn wake(
            &self,
            _vram_check: &dyn Fn(Option<&std::collections::HashMap<u32, u64>>) -> Option<String>,
        ) -> Result<(), ServerFailure> {
            self.pause();
            self.asleep.store(false, Ordering::SeqCst);
            Ok(())
        }
        fn unload(&self) -> Result<(), ServerFailure> {
            self.pause();
            Ok(())
        }
        fn discard(&self) -> Result<(), String> {
            self.pause();
            Ok(())
        }
        fn close(&self) -> Result<(), String> {
            self.pause();
            Ok(())
        }
        fn trace(&self) -> Result<Map<String, Value>, ControlFailure> {
            self.pause();
            Ok(Map::new())
        }
        fn clear_cache(&self) -> Result<Map<String, Value>, ControlFailure> {
            self.pause();
            Ok(Map::new())
        }
    }

    let check = |name: &str, asleep_init: bool, op: fn(&ServiceUnit<ByteTokenizer>)| {
        let eng = Arc::new(GateEngine::new());
        eng.asleep.store(asleep_init, Ordering::SeqCst);
        let unit = Arc::new(unit_for(Arc::clone(&eng) as Arc<dyn EngineFacts>, None));
        let u = Arc::clone(&unit);
        let worker = std::thread::spawn(move || op(&u));
        eng.entered.wait();
        // While the control command is blocked inside the engine, `model_entry` and `status_body`
        // must acquire `core.lock()` immediately without waiting for the engine to finish.
        let entry = unit.model_entry();
        assert_eq!(entry["id"], "m", "{name}: model_entry blocked during engine IO");
        let status = unit.status_body();
        assert!(status.is_object(), "{name}: status_body blocked during engine IO");
        eng.release.wait();
        worker.join().unwrap_or_else(|_| panic!("{name}: worker panicked"));
    };

    check("trim", false, |u| {
        assert_eq!(u.trim().unwrap()["status"], "ok");
    });
    check("sleep", false, |u| {
        assert_eq!(u.sleep(false).unwrap().status, "asleep");
    });
    check("wake", true, |u| {
        assert_eq!(u.wake().unwrap().status, "awake");
    });
    check("unload", false, |u| {
        assert_eq!(u.unload(None).unwrap().status, "unloaded");
    });
    check("evict", false, |u| {
        assert!(u.evict().is_ok());
    });
    check("swap_out", false, |u| {
        assert!(u.swap_out().is_ok());
    });
    check("close", false, |u| {
        assert!(u.close().is_ok());
    });
    check("trace", false, |u| {
        assert!(u.trace().is_ok());
    });
    check("clear_cache", false, |u| {
        assert!(u.clear_cache().is_ok());
    });
}
