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
mod tests {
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
}