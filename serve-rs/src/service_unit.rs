//! The production `RouterUnit` over a [`ServiceCore`].
//!
//! Python's `Service` (`serve/service.py`) is the unit the Router drives: it states the model's
//! facts and carries the load/stop lifecycle. The Rust half of that logic lives in
//! [`ServiceCore`], but `ServiceCore::load` takes `&mut self` while [`RouterUnit::load`] takes
//! `&self`, and the Router holds its units as `Arc<dyn RouterUnit>` shared across the handler and
//! the swap worker. So the Router gets a wrapper that owns the core behind a [`Mutex`] and delegates
//! to it — the interior-mutability shape `service_load.rs`'s staged note anticipates ("the
//! interior-mutability wrapper `start_load` spawns into").
//!
//! The core is `Send`: its dialect is a `Box<dyn Dialect + Send + Sync>`, its engine seam an
//! `Arc<dyn EngineFacts>` (the trait is `Send + Sync`) and its `on_loaded` an
//! `Arc<dyn Fn() + Send + Sync>`, so `Mutex<ServiceCore<T>>` satisfies `RouterUnit: Send + Sync`.

use serde_json::{Map, Value};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::anthropic::ServiceItem;
use crate::dialect::Caps;
use crate::engine_solo::SoloFailure;
use crate::errors::{ControlFailure, ServerFailure, MODEL_BUSY_MESSAGE};
use crate::monitor::{Monitor, MonitorHost};
use crate::prompt::{PromptText, PromptTokenizer};
use crate::router::{RouterUnit, TotalsResetError};
use crate::service_core::{CoreTokenizer, EngineFacts, LoadKind, Outcome, PassPrompt, ServiceCore};
use crate::service_load::TRIM_FIFO_WAIT_S;
use crate::service_raw::{RawItem, RawRunArgs};
use crate::service_run::{
    ChatPrepared, ChatPrepareArgs, ChatPrompt, ChatRunArgs, PrepareFailure, ReqPrompt, RunRequest, ServiceFlow,
};
use crate::service_turn::TurnWait;
use crate::service_status::{prompt_progress_view, KvCell, PromptProgressView, SlotStats};
use crate::telemetry::Telemetry;
use crate::text::{ControlSource, DetokSource};

/// The [`MonitorHost`] over a unit's core: Python's `Monitor(self)` reads the service itself —
/// its model name, its live requests and its last timings (`serve/monitor.py`'s `self.svc`).
///
/// The monitor is built with a lock of its own rather than the core's shared `status_lock`
/// (Python's `Monitor.__init__` takes `svc.status_lock`): the host reads through the core's
/// mutex, and the service's own paths take the core lock before `status_lock`, so sharing it
/// here would be an AB-BA deadlock against a request finishing. The monitor's lock orders
/// before the core's one way only, which cannot cycle.
struct CoreHost<T: CoreTokenizer + ControlSource + DetokSource>(Arc<Mutex<ServiceCore<T>>>);

impl<T: CoreTokenizer + ControlSource + DetokSource> MonitorHost for CoreHost<T> {
    fn model(&self) -> String {
        self.0.lock().unwrap().model.clone()
    }

    fn live_reqs(&self) -> usize {
        self.0.lock().unwrap().live_reqs.len()
    }

    fn last_timings(&self) -> Option<Value> {
        // Python's `svc.last_timings`: the timings plus the `at` stamp the finish wrote
        // (`service_finish.py`'s `dict(timings, at=int(time.time()))`), as the status report
        // folds it (`service_status.rs`).
        let core = self.0.lock().unwrap();
        let (timings, at) = core.last_timings.as_ref()?;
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
    core: Arc<Mutex<ServiceCore<T>>>,
    /// The request monitor the console reads and clears (Python's `svc.monitor`, built by
    /// `Service.__init__`): it reads the model, the live requests and the last timings through
    /// the same core.
    monitor: Monitor,
    /// The numbered vision sidecar's card (Python's `vision_card`); None when it has none. The
    /// service does not carry it yet — it lands with the vision sidecar config.
    vision_card: Option<i64>,
    /// The router's hardware sampler, mirrored on by [`RouterUnit::set_telemetry`] — Python's
    /// `svc.telemetry = sampler` (`serve/router.py:688`). None until the router starts one, so
    /// the reports read the machine block off their own fallback, exactly as Python's
    /// `getattr(self, "telemetry", None)` does for a service never mirrored onto.
    telemetry: Mutex<Option<Arc<Telemetry>>>,
    /// The engine the core runs against, held as its own handle (Python's `svc.engine`). The
    /// prompt-read figures [`RouterUnit::prompt_progress`] reports read it directly: the core's
    /// mutex is held across a running chat turn (see [`RouterUnit::run`]), so a read that went
    /// back through the core would deadlock on itself, while the engine keeps its read state
    /// behind a lock of its own.
    engine: Arc<dyn EngineFacts>,
}

impl<T: CoreTokenizer + ControlSource + DetokSource + 'static> ServiceUnit<T> {
    /// Wrap a constructed service as the unit the Router drives.
    pub fn new(core: ServiceCore<T>, vision_card: Option<i64>) -> Self {
        // The engine handle is taken before the core moves behind its mutex: the prompt-progress
        // read goes straight to the engine, never through the lock a running turn holds.
        let engine = Arc::clone(&core.engine);
        let core = Arc::new(Mutex::new(core));
        // Python's `Service.__init__`: `self.monitor = Monitor(self)`.
        let monitor = Monitor::new(Arc::new(CoreHost(Arc::clone(&core))));
        Self {
            core,
            monitor,
            vision_card,
            telemetry: Mutex::new(None),
            engine,
        }
    }

    /// Python's `Service.start_idle_sleep` (`service_load.py:547-562`), called per replica at
    /// server.py:799: run the plan, and when it says the model does sleep, start the `loop()`
    /// thread against a second handle on the same core.
    ///
    /// `announce` is Python's argument of the same name and carries the shared-sleep decision —
    /// server.py:799 passes `not shared_sleep`, because a sleep several models share is announced
    /// once on the engine's own line rather than per model. `name` names the model in that line.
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

impl<T: CoreTokenizer + ControlSource + DetokSource + PromptTokenizer + 'static> RouterUnit
    for ServiceUnit<T>
{
    fn model(&self) -> String {
        self.core.lock().unwrap().model.clone()
    }

    fn prompt_progress(&self, n_prompt: Option<i64>) -> Option<PromptProgressView> {
        // Python's `svc.prompt_progress` reads the engine's `prompt_progress` over the service's
        // own state. The engine handle is the unit's own — not reached through the core's mutex,
        // which a running chat turn holds — so this read is safe from the emit callback mid-run.
        let state = self.engine.prompt_progress()?;
        prompt_progress_view(&state, n_prompt)
    }

    fn gpu_indices(&self) -> Option<Vec<i64>> {
        // Python's `gpu_indices or [gpu_index]`: the core carries no multi-card pinning yet, so the
        // single card stands, which is what `None` reads as.
        None
    }

    fn gpu_index(&self) -> Option<i64> {
        Some(self.core.lock().unwrap().gpu_index)
    }

    fn vision_card(&self) -> Option<i64> {
        self.vision_card
    }

    /// Python's `require_more_samplers` (service_load.py:334-338) reads the service's own
    /// `--more-samplers` flag (service_core.py:326); the request gates read it off the unit.
    fn more_samplers(&self) -> bool {
        self.core.lock().unwrap().more_samplers
    }

    /// Python's `svc.monitor`: the console's monitor routes read and clear it through the
    /// router's services.
    fn monitor(&self) -> Option<&Monitor> {
        Some(&self.monitor)
    }

    fn reading(&self) -> usize {
        // Python's `Router._reading` (router.py:785): the live requests that are busy with no first
        // token yet — reading their prompt, or waiting for the engine's one read. An empty set of
        // live requests reads as none.
        let core = self.core.lock().unwrap();
        core.live_reqs
            .iter()
            .filter(|entry| {
                let status = entry.status.lock().unwrap();
                status.busy && status.first_token.is_none()
            })
            .count()
    }

    fn expected_slots(&self) -> Option<usize> {
        // Python's `engine.expected_slots`: the engine's stated slot count. The seam exposes the
        // batch width (the `batch_slots` fact); the ran-slots / max-running fallbacks land with the
        // EngineControl port, so an engine that states nothing reads as "says nothing".
        let batch = self.core.lock().unwrap().engine.batch();
        if batch > 0 {
            Some(batch as usize)
        } else {
            None
        }
    }

    fn batch(&self) -> usize {
        self.core.lock().unwrap().engine.batch() as usize
    }

    fn load(&self) -> Result<(), ServerFailure> {
        self.core.lock().unwrap().load()
    }

    /// Python's `/v1/load` non-pool load (handler.py:691-703): the request's turn is already
    /// held, so the service's FIFO is taken without waiting — a held FIFO is
    /// [`ServerFailure::ModelBusy`] — then a busy/queued status refuses the same way, and the
    /// load is the core's ensure, with the idle clock touched as Python's
    /// `target.last_request_at = time.time()` does.
    fn control_load(&self) -> Result<(), ServerFailure> {
        let mut core = self.core.lock().unwrap();
        if !core.fifo.try_acquire() {
            return Err(ServerFailure::ModelBusy(MODEL_BUSY_MESSAGE.to_string()));
        }
        let result = (|| {
            {
                let status = core.status.lock().unwrap();
                if status.busy || status.queued > 0 {
                    return Err(ServerFailure::ModelBusy(MODEL_BUSY_MESSAGE.to_string()));
                }
            }
            core.ensure_loaded()?;
            core.last_request_at = Some(crate::service_finish::now());
            Ok(())
        })();
        core.fifo.release();
        result
    }

    // The control commands (Python's `Service`'s control half): the core carries the operation,
    // the seam hands it the core's lock. The core's own answers — the outcomes, the refusals, the
    // busy waits — are [`ServiceCore`]'s port of `service_load.py`; see the module's deviation
    // note there for the lock-hold shape Python's threads do not have.

    /// Python's `svc.wake()` (POST /wake): reclaim the GPU from an external owner.
    fn wake(&self) -> Result<Outcome, ControlFailure> {
        self.core.lock().unwrap().wake()
    }

    /// Python's `svc.sleep(external=...)` (POST /sleep and the external sleep): put the engine to
    /// sleep; `external` holds the GPU until POST /wake.
    fn sleep(&self, external: bool) -> Result<Outcome, ControlFailure> {
        self.core.lock().unwrap().sleep(None, None, external)
    }

    /// Python's `svc.unload(idle_for=...)` (POST /unload, /v1/unload, the idle unloader).
    fn unload(&self, idle_for: Option<f64>) -> Result<Outcome, ControlFailure> {
        self.core.lock().unwrap().unload(idle_for)
    }

    /// Python's `hasattr(svc.engine, "unload")` (the router's multi-model unload gate).
    fn supports_unload(&self) -> bool {
        self.core.lock().unwrap().engine.supports_unload()
    }

    /// Python's `svc.trim()` (POST /v1/trim): the engine's TRIM answer, the busy answer, or the
    /// refusal.
    fn trim(&self) -> Result<Value, ControlFailure> {
        self.core
            .lock()
            .unwrap()
            .trim(Duration::from_secs_f64(TRIM_FIFO_WAIT_S))
    }

    /// Python's `svc.trace()` (POST /v1/trace): the flight recorder's dump.
    fn trace(&self) -> Result<Value, ControlFailure> {
        self.core.lock().unwrap().trace()
    }

    /// Python's `svc.clear_cache()` (POST /v1/cache/clear): the conversation cache's figures.
    fn clear_cache(&self) -> Result<Value, ControlFailure> {
        self.core.lock().unwrap().clear_cache()
    }

    /// Python's `svc.vram(reserve_mib)` (POST /v1/vram): the resize answer — applied, pending or
    /// the refusal. The worker the core's pending answer calls for is spawned here: the core does
    /// not carry its own `Arc`, and Python's `vram` starts the thread against the service itself.
    fn vram(&self, reserve_mib: Option<i64>) -> Result<Value, ControlFailure> {
        let core = Arc::clone(&self.core);
        let (out, start_worker) = {
            let mut guard = core.lock().unwrap();
            guard.vram(reserve_mib)?
        };
        if start_worker {
            std::thread::spawn(move || crate::service_load::vram_worker(&core));
        }
        Ok(out)
    }

    /// Python's `svc.vram_reserve = reserve_mib`: carry the machine's reserve for the model's next
    /// load (the router's `vram` sets it on every engine outside the swap's set).
    fn set_vram_reserve(&self, reserve_mib: Option<i64>) {
        self.core.lock().unwrap().vram_reserve = reserve_mib;
    }

    // The shutdown's teardown and the swap's eviction (Python's `svc.engine.asleep`/`.discard`/
    // `.close` and `svc.evict`/`svc.swap_out`).

    /// Python's `svc.engine.asleep` (the shutdown's sleeping-engine check).
    fn asleep(&self) -> bool {
        self.core.lock().unwrap().engine.asleep()
    }

    /// Python's `svc.engine.discard()` (the shutdown's sleeping-engine teardown).
    fn discard(&self) -> Result<(), String> {
        self.core.lock().unwrap().discard()
    }

    /// Python's `svc.engine.close()` (the shutdown's engine teardown).
    fn close(&self) -> Result<(), String> {
        self.core.lock().unwrap().close()
    }

    /// Python's `svc.evict()` (the swap's eviction of a parked engine).
    fn evict(&self) -> Result<(), String> {
        self.core.lock().unwrap().evict()
    }

    /// Python's `svc.swap_out()` (the swap's ending of an engine for another model's turn).
    fn swap_out(&self) -> Result<(), ServerFailure> {
        self.core.lock().unwrap().swap_out()
    }

    // The park's books (Python's `svc.park_refusal`/`park_need_mib`/`held_mib`), which the router's
    // swap worker reads. The park itself (`RouterUnit::park`) stays the default: porting it needs
    // the interior-mutability rework `service_load.rs`'s staged note anticipates — the park's
    // `fits` closure reads these seams back through the core's lock.

    /// Python's `svc.park_refusal(floor_mib)`: why the engine may not be parked in RAM.
    fn park_refusal(&self, floor_mib: i64) -> Option<String> {
        self.core
            .lock()
            .unwrap()
            .park_refusal(floor_mib)
            .map(|why| why.message())
    }

    /// Python's `svc.park_need_mib()`: the RAM the engine would hold asleep.
    fn park_need_mib(&self) -> Option<i64> {
        self.core.lock().unwrap().park_need_mib()
    }

    /// Python's `svc.held_mib()`: the RAM a sleeping engine holds.
    fn held_mib(&self) -> Option<i64> {
        self.core.lock().unwrap().held_mib()
    }

    fn stop(&self) {
        self.core.lock().unwrap().stop()
    }

    fn served_names(&self) -> Vec<String> {
        self.core.lock().unwrap().served_names()
    }

    fn model_entry(&self) -> Value {
        self.core.lock().unwrap().model_entry()
    }

    fn alive(&self) -> bool {
        // Python's `svc.engine.alive()`, which `svc.loaded()` reads the same way: an engine the seam
        // cannot ask reads as alive, so nothing is pruned on a guess.
        self.core.lock().unwrap().loaded()
    }

    fn loaded(&self) -> bool {
        self.core.lock().unwrap().loaded()
    }

    fn loading(&self) -> bool {
        self.core.lock().unwrap().loading
    }

    fn set_loading(&self, loading: bool) {
        self.core.lock().unwrap().loading = loading;
    }

    fn set_load_kind(&self, kind: &str) {
        // Python assigns the string `replica.load_kind = "wake" | "weights"`; anything that is not
        // a wake is a weights load.
        self.core.lock().unwrap().load_kind =
            if kind == "wake" { LoadKind::Wake } else { LoadKind::Weights };
    }

    fn load_progress(&self) -> Option<Value> {
        // Python's `Service.load_progress` (service_load.py:41-46): the kind, plus the engine's
        // own load status merged in for a weights load; None when no load is running.
        let core = self.core.lock().unwrap();
        if !core.loading {
            return None;
        }
        let mut map = Map::new();
        map.insert("kind".to_string(), serde_json::json!(core.load_kind.as_str()));
        if core.load_kind.as_str() == "weights" {
            if let Some(status) = core.engine.load_status() {
                for (key, value) in status {
                    map.insert(key, value);
                }
            }
        }
        Some(Value::Object(map))
    }

    fn external_sleep(&self) -> bool {
        self.core.lock().unwrap().external_sleep
    }

    fn set_external_sleep(&self, held: bool) {
        self.core.lock().unwrap().external_sleep = held;
    }

    fn last_request_at(&self) -> Option<f64> {
        self.core.lock().unwrap().last_request_at
    }

    fn started_at(&self) -> f64 {
        self.core.lock().unwrap().totals_since
    }

    fn before_load(&self) -> bool {
        self.core.lock().unwrap().before_load.is_some()
    }

    fn engine_model_path(&self) -> Option<String> {
        self.core.lock().unwrap().engine.model_path()
    }

    fn run_state_report(&self) -> Value {
        // Python's `svc.run_state()`: the core states what the model does now, read at the wall
        // clock — Python reads `time.time()` inside the method, so the unit reads it here.
        self.core.lock().unwrap().run_state(crate::service_finish::now())
    }

    // The status port's reports (Python's `Service.slot_table` / `metrics` / `prom_snapshot` /
    // `history` / `telemetry_extra` / `slot_stats` / `kv_cells`). Each delegates to the core at the
    // wall clock, exactly as `run_state_report` above does: Python reads `time.time()` inside each
    // method, so the unit reads it here.

    /// The replica's slot rows (Python's `svc.slot_table()[0]`): the core builds them.
    fn slot_table_rows(&self) -> Vec<Value> {
        self.core.lock().unwrap().slot_table(crate::service_finish::now()).0
    }

    /// Mirror the router's hardware sampler onto this service — Python's
    /// `svc.telemetry = sampler` (`serve/router.py:688`); the mirror the `metrics` and
    /// `v1_status` reports read through.
    fn set_telemetry(&self, sampler: Option<Arc<Telemetry>>) {
        *self.telemetry.lock().unwrap() = sampler;
    }

    /// Python's `/api/pricing` (handler.py:707-731) over this service: the price updates applied
    /// under `status_lock`, the totals file rewritten when one is configured, and the totals body
    /// answered — the core carries the whole decision ([`ServiceCore::set_pricing`]).
    fn set_pricing(&self, updates: &[(String, Option<f64>)]) -> Value {
        let mut core = self.core.lock().unwrap();
        Value::Object(core.set_pricing(updates))
    }

    /// Python's `/api/totals-reset` (handler.py:733-745) over this service: the totals file moved
    /// aside, the counts zeroed and the window restarted — the core carries the whole decision
    /// ([`ServiceCore::reset_totals`]).
    fn reset_totals(&self) -> Result<Value, TotalsResetError> {
        let mut core = self.core.lock().unwrap();
        core.reset_totals()
    }

    /// The model's `/metrics` report (Python's `svc.metrics()`). The hardware sampler: Python
    /// mirrors it onto the service (`router.py`'s `svc.telemetry = sampler`) and `metrics` reads
    /// `getattr(self, "telemetry", None)`; [`RouterUnit::set_telemetry`] is that mirror, so the
    /// hardware/history block reads the mirrored sampler when the router has one and the same
    /// fallback Python takes for a service without one when it has not.
    fn metrics_report(&self, include_slots: bool) -> Value {
        let sampler = self.telemetry.lock().unwrap().clone();
        self.core
            .lock()
            .unwrap()
            .metrics(crate::service_finish::now(), include_slots, sampler.as_deref())
    }

    /// The model's Prometheus snapshot (Python's `svc.prom_snapshot()`).
    fn prom_report(&self) -> Value {
        self.core.lock().unwrap().prom_snapshot()
    }

    /// The model's recent finished requests (Python's `svc.history`), newest last: the router's
    /// `requests_of` reverses and truncates them, as Python's `hist[::-1][:REQUESTS_SHOWN]` does.
    fn history(&self) -> Vec<Value> {
        self.core.lock().unwrap().history.iter().map(|row| row.to_json()).collect()
    }

    /// The speeds the hardware history records for this model (Python's `svc.telemetry_extra()`).
    fn telemetry_extra(&self) -> Value {
        self.core.lock().unwrap().telemetry_extra(crate::service_finish::now())
    }

    /// The request slots as the engine's status reports them (Python's `Service.slot_stats()`): the
    /// peak sampler sums them over a pool's replicas.
    fn slot_stats(&self) -> SlotStats {
        self.core.lock().unwrap().slot_stats()
    }

    /// The engine's KV cells (Python's `Service.kv_cells()`): the core reads them off its own slot
    /// table and the engine's INFO, so the seam passes neither.
    fn kv_cells(&self) -> KvCell {
        self.core.lock().unwrap().kv_cells(None, None)
    }

    /// The model's `/status` body — the logic Python inlines in the handler (`handler.py:527`),
    /// ported here as `ServiceCore::status_body`. The core builds it at the wall clock, as every
    /// report override above does.
    fn status_body(&self) -> Value {
        self.core.lock().unwrap().status_body(crate::service_finish::now())
    }

    /// The model's `/v1/status` body (Python's `svc.v1_status()`): the core builds it at the wall
    /// clock, reading the machine block off the mirrored sampler when the router has one
    /// ([`RouterUnit::set_telemetry`]) and off the fallback when it has not.
    fn v1_status(&self) -> Value {
        let sampler = self.telemetry.lock().unwrap().clone();
        self.core
            .lock()
            .unwrap()
            .v1_status(crate::service_finish::now(), sampler.as_deref())
    }

    // The console's `/props` seams (handler_pages.py's `_props`, 25-60). Each degrades the way
    // Python's `getattr` default does: an engine that does not report a fact reads as none, never
    // as a failure.

    /// Python's `svc.wait_load()` (`service_load.py`), mapped to the 503 `ServerFailure`s the
    /// `/props` branch answers.
    fn wait_load(&self) -> Result<(), ServerFailure> {
        self.core.lock().unwrap().wait_load()
    }

    /// Python's `svc.engine.max_context`: the engine's context size.
    fn engine_max_context(&self) -> u64 {
        self.core.lock().unwrap().engine.max_context()
    }

    /// Python's `getattr(svc.engine, "unloaded", False)`: an engine that ended without being
    /// unloaded. An engine that does not report it reads as loaded, the Python default.
    fn engine_unloaded(&self) -> bool {
        self.core.lock().unwrap().engine.unloaded()
    }

    /// The engine's start-up `INFO` facts as strings. [`EngineFacts::info`] hands them on as JSON
    /// strings (the start-up parses every fact into one), so this unwraps them back — the shape
    /// `logit_bias::checked` reads. Read off the unit, so a pool's granted replica states its own
    /// card's facts (Python's `checked(req, self.svc.engine)`).
    fn engine_info(&self) -> Option<std::collections::HashMap<String, String>> {
        let facts = self.core.lock().unwrap().engine.info()?;
        Some(
            facts
                .into_iter()
                .map(|(key, value)| {
                    let text = match &value {
                        serde_json::Value::String(text) => text.clone(),
                        other => other.to_string(),
                    };
                    (key, text)
                })
                .collect(),
        )
    }

    /// Python's `svc.sampling_defaults` (`service_core.py`): the model's generation defaults.
    fn sampling_defaults(&self) -> Map<String, Value> {
        self.core.lock().unwrap().sampling_defaults.clone()
    }

    /// Python's `svc.template.source`: the chat template's Jinja source. None when the service
    /// carries no template.
    fn template_source(&self) -> Option<String> {
        self.core
            .lock()
            .unwrap()
            .template
            .as_ref()
            .map(|template| template.source().to_string())
    }

    /// Python's `video_on`: whether a video is readable right now.
    fn video_on(&self) -> bool {
        self.core.lock().unwrap().video_on()
    }

    /// Whether the service reads images at all (Python's `svc.vision is not None`).
    fn has_vision(&self) -> bool {
        self.core.lock().unwrap().vision.is_some()
    }

    /// Python's `hasattr(svc.engine, "restart")`: the console's `/props` reports `models_autoload`.
    fn supports_restart(&self) -> bool {
        self.core.lock().unwrap().engine.supports_restart()
    }

    /// The model's template caps, as llama.cpp's `/props` names them (Python's `caps`).
    fn chat_template_caps(&self) -> Caps {
        self.core.lock().unwrap().dialect.caps()
    }

    fn apply_template(&self, req: &Value) -> Result<String, String> {
        // Python's `RawRoutes._apply_template` renders through the service's dialect and template.
        let mut core = self.core.lock().unwrap();
        core.apply_template(req)
    }

    fn count_tokens(&self, req: &Value) -> Result<usize, String> {
        // Python's `RawRoutes._count_tokens` counts through the service's dialect and template.
        let mut core = self.core.lock().unwrap();
        core.count_tokens(req)
    }

    fn run_raw(
        &self,
        args: RawRunArgs,
        emit: &mut dyn FnMut(RawItem) -> ServiceFlow,
    ) -> Result<(), SoloFailure> {
        // Python's `RawRoutes._completions` / `_kobold_generate` answer budget: an unset cap (`<= 0`)
        // fills the rest of the context, read off the engine the way the handler reads
        // `svc.engine.max_context` / `known_ctx`, and the cap is clipped to the room the context leaves
        // when it is unset or the server clamps (`svc.fit_max_tokens`).
        let (max_new, clip, tok) = {
            let core = self.core.lock().unwrap();
            let mut max_new = args.max_tokens;
            let unset = max_new <= 0;
            let mut ctx = core.engine.max_context();
            if ctx == 0 {
                ctx = core.engine.known_ctx();
            }
            if unset {
                max_new = if ctx > 0 {
                    (ctx as i64 - crate::errors::CTX_SLACK).max(0)
                } else {
                    4096
                };
            }
            let clip = unset || core.fit_max_tokens;
            (max_new, clip, core.tok.clone())
        };
        // Python's `PromptText(tok, prompt + suffix if suffix else prompt, (), tail=suffix or "",
        // clip=...)`: the raw prompt as the text, the suffix as the tail the engine reads after it.
        let text = if args.suffix.is_empty() {
            args.prompt.clone()
        } else {
            format!("{}{}", args.prompt, args.suffix)
        };
        let mut prompt_text = PromptText::new(
            Box::new(tok),
            text,
            Vec::new(),
            args.suffix.clone(),
            clip,
            Vec::new(),
        );
        prompt_text.max_new = Some(max_new);
        let req = crate::service_raw::RawRequest {
            ids: ReqPrompt::Text(&mut prompt_text),
            max_new,
            sampling: Some(&args.sampling),
            cancel: &args.cancel,
            session: args.session.as_deref(),
            // The live-request handle (Python's `live=self.live`) the handler registered; a raw run
            // without one still runs, it just updates no live entry.
            live: args.live,
            pin_session: args.pin_session,
        };

        // ── The phased raw run (hang suspect 2's fix): the core's mutex is held only for the
        // phases that write its plain fields — the setup, the admission and the settle. The two
        // blocking phases run without it: the turn wait (`wait_turn_shared`) and the engine
        // generation (`RawRun::generate`). A status reader therefore never queues behind a
        // running generation, and — the subtlety the naive release-around-the-generation would
        // miss — a second request's turn wait can poll the FIFO while a first request generates,
        // instead of holding the mutex the first request's settle needs to give the turn back.
        let mut run = match self.core.lock().unwrap().run_raw_begin(req) {
            Ok(run) => run,
            Err(e) => return Err(e),
        };

        // The turn wait, without the lock: the Cancelled/Closed exits' `unqueue` re-locks the
        // core briefly through this closure.
        let core = Arc::clone(&self.core);
        let turn = run.wait_turn_shared(&mut |key: usize| core.lock().unwrap().unqueue(key));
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
                run.unlink_emb();
                return Ok(());
            }
        }

        // The admission (dequeue + ensure_loaded + the status registration), under the lock.
        self.core.lock().unwrap().run_raw_admit(&mut run);

        // The generation, without the lock: status readers run while it blocks.
        let gen = run.generate(emit);

        // The settle, under the lock; the turn is given back there, after the settle has mirrored
        // into the shared status, so the next request's registration lands after this one's.
        let settle = self.core.lock().unwrap().run_raw_settle(&mut run, gen);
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

    /// Python's chat routes' `svc.prepare(...)`: prepare one chat request over the core — the
    /// same lock [`RouterUnit::run`] takes, taken before it. The handler prepares on the granted
    /// replica after the load, exactly as `handler_chat.py` does, and hands the settled
    /// [`ChatPrepared`] back through [`RouterUnit::run`]; all three chat routes share this seam.
    fn prepare(&self, args: &ChatPrepareArgs) -> Result<ChatPrepared, PrepareFailure> {
        let mut core = self.core.lock().unwrap();
        core.prepare(args)
    }

    /// Python's handler-level `kw.update(self.svc.dialect.format_kwargs(response_format))`
    /// (`handler_chat.py:37`), over the core's dialect under the same lock the run takes.
    fn format_kwargs(&self, response_format: Option<&Value>) -> Map<String, Value> {
        let core = self.core.lock().unwrap();
        core.dialect
            .format_kwargs(response_format.unwrap_or(&Value::Null))
    }

    /// The core's dialect's opening of a forced call (Python's
    /// `forced_call(..., self.svc.dialect.forced_opening)`, `handler_chat.py:34`).
    fn forced_opening(&self, name: Option<&str>) -> String {
        let core = self.core.lock().unwrap();
        core.dialect.forced_opening(name)
    }

    /// Python's chat routes' `svc.run(...)`: run one chat request over the core — the owned
    /// [`ChatRunArgs`] bundle becomes a [`RunRequest`] over the prompt the core borrows. The text
    /// case builds the [`PromptText`] from the core's tokenizer, as [`RouterUnit::run_raw`] does
    /// for a raw prompt (the engine settles its count through it); the ids case hands its ids over
    /// as they are.
    ///
    /// Unlike the phased raw run above, the core's mutex is held across the whole run — the turn
    /// wait and the generation included. That is the shape [`ServiceCore::run`] has (Python's
    /// `Service.run` holds the service the same way); a status reader therefore queues behind a
    /// running chat generation, which the phased raw run exists to avoid. Phasing the chat run is
    /// a follow-up; nothing here deadlocks: a second request blocks on the mutex before its own
    /// turn wait, so the running request's settle always finds the mutex free.
    fn run(
        &self,
        args: ChatRunArgs,
        emit: &mut dyn FnMut(ServiceItem) -> ServiceFlow,
    ) -> Result<(), SoloFailure> {
        let mut core = self.core.lock().unwrap();
        let ChatRunArgs {
            prompt,
            thinking,
            tools,
            max_new,
            sampling,
            cancel,
            force,
            session,
            live,
            stream_tools,
            pin_session,
        } = args;
        // The owned prompt becomes what the core borrows: the text case a `PromptText` built from
        // the core's tokenizer, the ids case an owned id list.
        let mut text_prompt = None;
        let mut ids_prompt = Vec::new();
        match prompt {
            ChatPrompt::Text {
                text,
                plain,
                cuts,
                tail,
                clip,
                asked,
            } => {
                let mut prompt_text = PromptText::new(
                    Box::new(core.tok.clone()),
                    text,
                    plain,
                    tail,
                    clip,
                    cuts,
                );
                // Python's `prompt.asked_max_new = max_new` when `fit_max_tokens and not unset`
                // (service_prompt.py:277): the cap was asked and is eligible for fitting, so the
                // engine logs the shortening when it cuts it to the room the context leaves.
                if asked {
                    prompt_text.asked_max_new = Some(max_new);
                }
                text_prompt = Some(prompt_text);
            }
            ChatPrompt::Ids(ids) => ids_prompt = ids,
        }
        let req = RunRequest {
            ids: match text_prompt.as_mut() {
                Some(text) => PassPrompt::Text(text),
                None => PassPrompt::Ids(&ids_prompt),
            },
            thinking,
            tools: tools.as_deref(),
            max_new,
            sampling: sampling.as_ref(),
            cancel: &cancel,
            force,
            session: session.as_deref(),
            live,
            stream_tools,
            pin_session,
        };
        core.run(req, emit)
    }
}

#[cfg(test)]
#[path = "../test/test_service_unit.rs"]
mod tests;
