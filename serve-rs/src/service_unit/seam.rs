#[allow(unused_imports)]
use super::*;

impl<T: CoreTokenizer + ControlSource + DetokSource + PromptTokenizer + 'static> RouterUnit
    for ServiceUnit<T>
{
    fn model(&self) -> String {
        self.model.clone()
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
        Some(self.gpu_index)
    }

    fn vision_card(&self) -> Option<i64> {
        self.vision_card
    }

    /// Python's `require_more_samplers` (service_load.py:334-338) reads the service's own
    /// `--more-samplers` flag (service_core.py:326); the request gates read it off the unit.
    fn more_samplers(&self) -> bool {
        self.more_samplers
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
        let batch = self.engine.batch();
        if batch > 0 {
            Some(batch as usize)
        } else {
            None
        }
    }

    fn batch(&self) -> usize {
        self.engine.batch() as usize
    }

    fn load(&self) -> Result<(), ServerFailure> {
        self.unit_load()
    }

    /// Python's `/v1/load` non-pool load (handler.py:691-703): the request's turn is already
    /// held, so the service's FIFO is taken without waiting — a held FIFO is
    /// [`ServerFailure::ModelBusy`] — then a busy/queued status refuses the same way, and the
    /// load is the core's ensure, with the idle clock touched as Python's
    /// `target.last_request_at = time.time()` does.
    fn control_load(&self) -> Result<(), ServerFailure> {
        let fifo = {
            let core = self.core.lock().unwrap();
            Arc::clone(&core.fifo)
        };
        if !fifo.try_acquire() {
            return Err(ServerFailure::ModelBusy(MODEL_BUSY_MESSAGE.to_string()));
        }
        let busy = {
            let core = self.core.lock().unwrap();
            let status = core.status.lock().unwrap();
            status.busy || status.queued > 0
        };
        let result = if busy {
            Err(ServerFailure::ModelBusy(MODEL_BUSY_MESSAGE.to_string()))
        } else {
            let out = self.unit_ensure_loaded_with_fifo_held();
            if out.is_ok() {
                self.core.lock().unwrap().last_request_at = Some(crate::service_finish::now());
            }
            out
        };
        fifo.release();
        result
    }

    // The control commands (Python's `Service`'s control half): each runs through the phased
    // `service_load::*_shared` helpers so `self.core`'s mutex is never held across FIFO waits or
    // engine I/O, keeping status/health/models readers responsive even during slow control commands.

    /// Python's `svc.wake()` (POST /wake): reclaim the GPU from an external owner.
    fn wake(&self) -> Result<Outcome, ControlFailure> {
        crate::service_load::wake_shared(&self.core)
    }

    /// Python's `svc.sleep(external=...)` (POST /sleep and the external sleep): put the engine to
    /// sleep; `external` holds the GPU until POST /wake.
    fn sleep(&self, external: bool) -> Result<Outcome, ControlFailure> {
        crate::service_load::sleep_shared(&self.core, None, None, external)
    }

    /// Python's `svc.unload(idle_for=...)` (POST /unload, /v1/unload, the idle unloader).
    fn unload(&self, idle_for: Option<f64>) -> Result<Outcome, ControlFailure> {
        crate::service_load::unload_shared(&self.core, idle_for)
    }

    /// Python's `hasattr(svc.engine, "unload")` (the router's multi-model unload gate).
    fn supports_unload(&self) -> bool {
        self.engine.supports_unload()
    }

    /// Python's `svc.trim()` (POST /v1/trim): the engine's TRIM answer, the busy answer, or the
    /// refusal.
    fn trim(&self) -> Result<Value, ControlFailure> {
        crate::service_load::trim_shared(&self.core, Duration::from_secs_f64(TRIM_FIFO_WAIT_S))
    }

    /// Python's `svc.trace()` (POST /v1/trace): the flight recorder's dump.
    fn trace(&self) -> Result<Value, ControlFailure> {
        if !self.engine.supports_trace() {
            return Err(ControlFailure::Refused(
                "this engine cannot dump a trace".to_string(),
            ));
        }
        Ok(Value::Object(self.engine.trace()?))
    }

    /// Python's `svc.clear_cache()` (POST /v1/cache/clear): the conversation cache's figures.
    fn clear_cache(&self) -> Result<Value, ControlFailure> {
        if !self.engine.alive().unwrap_or(true) {
            return Err(ControlFailure::Refused(
                "the model is not loaded: the cache is emptied in the running engine".to_string(),
            ));
        }
        if self.engine.asleep() {
            return Err(ControlFailure::Refused(
                "the model is asleep: wake it first".to_string(),
            ));
        }
        Ok(Value::Object(self.engine.clear_cache()?))
    }

    /// Python's `svc.vram(reserve_mib)` (POST /v1/vram): the resize answer — applied, pending or
    /// the refusal. The worker the core's pending answer calls for is spawned here: the core does
    /// not carry its own `Arc`, and Python's `vram` starts the thread against the service itself.
    fn vram(&self, reserve_mib: Option<i64>) -> Result<Value, ControlFailure> {
        let core = Arc::clone(&self.core);
        let (out, start_worker) = crate::service_load::vram_shared(&core, reserve_mib)?;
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
        self.engine.asleep()
    }

    /// Python's `svc.engine.discard()` (the shutdown's sleeping-engine teardown).
    fn discard(&self) -> Result<(), String> {
        self.engine.discard()
    }

    /// Python's `svc.engine.close()` (the shutdown's engine teardown).
    fn close(&self) -> Result<(), String> {
        crate::service_load::close_shared(&self.core)
    }

    /// Python's `svc.evict()` (the swap's eviction of a parked engine).
    fn evict(&self) -> Result<(), String> {
        crate::service_load::evict_shared(&self.core)
    }

    /// Python's `svc.swap_out()` (the swap's ending of an engine for another model's turn).
    fn swap_out(&self) -> Result<(), ServerFailure> {
        crate::service_load::swap_out_shared(&self.core)
    }

    // The park's books (Python's `svc.park_refusal`/`park_need_mib`/`held_mib`), read directly off
    // `self.engine` and `self.gpu_index` without blocking on `self.core`.

    /// Python's `svc.park_refusal(floor_mib)`: why the engine may not be parked in RAM.
    fn park_refusal(&self, floor_mib: i64) -> Option<String> {
        crate::service_load::park_refusal_of(&self.engine, self.gpu_index, floor_mib)
    }

    /// Python's `svc.park_need_mib()`: the RAM the engine would hold asleep.
    fn park_need_mib(&self) -> Option<i64> {
        let own = self.engine.held_mib()?;
        let state = self.engine.pid().and_then(|pid| crate::vram::process_mib(pid, None))?;
        Some(own + state as i64)
    }

    /// Python's `svc.held_mib()`: the RAM a sleeping engine holds.
    fn held_mib(&self) -> Option<i64> {
        self.engine.held_mib()
    }

    fn stop(&self) {
        self.core.lock().unwrap().stop()
    }

    fn served_names(&self) -> Vec<String> {
        let mut names = vec![self.model.clone()];
        if let Some(path) = self.engine.model_path() {
            if !path.is_empty() {
                let normalized = path.replace('\\', "/");
                let base = normalized.rsplit('/').next().unwrap_or("");
                names.push(base.to_string());
            }
        }
        names
    }

    fn model_entry(&self) -> Value {
        self.core.lock().unwrap().model_entry()
    }

    fn alive(&self) -> bool {
        // Python's `svc.engine.alive()`, which `svc.loaded()` reads the same way: an engine the seam
        // cannot ask reads as alive, so nothing is pruned on a guess.
        self.engine.alive().unwrap_or(true)
    }

    fn loaded(&self) -> bool {
        self.engine.alive().unwrap_or(true)
    }

    fn loading(&self) -> bool {
        self.load_state.0.load(Ordering::Acquire) || self.core.try_lock().is_ok_and(|c| c.loading)
    }

    fn set_loading(&self, loading: bool) {
        self.load_state.0.store(loading, Ordering::Release);
        self.core.lock().unwrap().loading = loading;
    }

    fn set_load_kind(&self, kind: &str) {
        // Python assigns the string `replica.load_kind = "wake" | "weights"`; anything that is not
        // a wake is a weights load.
        let kind_u8 = if kind == "wake" { 1 } else { 0 };
        self.load_state.1.store(kind_u8, Ordering::Release);
        self.core.lock().unwrap().load_kind =
            if kind == "wake" { LoadKind::Wake } else { LoadKind::Weights };
    }

    fn load_progress(&self) -> Option<Value> {
        // Python's `Service.load_progress` (service_load.py:41-46): the kind, plus the engine's
        // own load status merged in for a weights load; None when no load is running.
        let (is_loading, kind_str) = if self.load_state.0.load(Ordering::Acquire) {
            let kind = if self.load_state.1.load(Ordering::Acquire) == 1 { "wake" } else { "weights" };
            (true, kind)
        } else if let Ok(core) = self.core.try_lock() {
            (core.loading, core.load_kind.as_str())
        } else {
            (false, "weights")
        };
        if !is_loading {
            return None;
        }
        let mut map = Map::new();
        map.insert("kind".to_string(), serde_json::json!(kind_str));
        if kind_str == "weights" {
            if let Some(status) = self.engine.load_status() {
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
        self.engine.model_path()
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
        // Snapshot telemetry BEFORE locking `self.core` so `core` and `Telemetry::st` are never nested.
        let tel = sampler.as_deref().map(Telemetry::snapshot);
        self.core
            .lock()
            .unwrap()
            .metrics_with_snapshot(crate::service_finish::now(), include_slots, tel)
    }

    /// The model's Prometheus snapshot (Python's `svc.prom_snapshot()`).
    fn prom_report(&self) -> Value {
        self.core.lock().unwrap().prom_snapshot()
    }

    /// The model's recent finished requests (Python's `svc.history`), newest last: the router's
    /// `requests_of` reverses and truncates them, as Python's `hist[::-1][:REQUESTS_SHOWN]` does.
    fn history(&self) -> Vec<Value> {
        let core = self.core.lock().unwrap();
        match &core.pool_accounting {
            Some(shared) => shared
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .history
                .iter()
                .map(|row| row.to_json())
                .collect(),
            None => core.history.iter().map(|row| row.to_json()).collect(),
        }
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
        // Snapshot telemetry BEFORE locking `self.core` so `core` and `Telemetry::st` are never nested.
        let tel = sampler.as_deref().map(Telemetry::current);
        self.core
            .lock()
            .unwrap()
            .v1_status_with_telemetry(crate::service_finish::now(), tel)
    }

    // The console's `/props` seams (handler_pages.py's `_props`, 25-60). Each degrades the way
    // Python's `getattr` default does: an engine that does not report a fact reads as none, never
    // as a failure.

    /// Python's `svc.wait_load()` (`service_load.py`), mapped to the 503 `ServerFailure`s the
    /// `/props` branch answers.
    fn wait_load(&self) -> Result<(), ServerFailure> {
        if self.loading() {
            self.load()
        } else {
            Ok(())
        }
    }

    /// Python's `svc.engine.max_context`: the engine's context size.
    fn engine_max_context(&self) -> u64 {
        self.engine.max_context()
    }

    /// Python's `getattr(svc.engine, "unloaded", False)`: an engine that ended without being
    /// unloaded. An engine that does not report it reads as loaded, the Python default.
    fn engine_unloaded(&self) -> bool {
        self.engine.unloaded()
    }

    /// The engine's start-up `INFO` facts as strings. [`EngineFacts::info`] hands them on as JSON
    /// strings (the start-up parses every fact into one), so this unwraps them back — the shape
    /// `logit_bias::checked` reads. Read off the unit, so a pool's granted replica states its own
    /// card's facts (Python's `checked(req, self.svc.engine)`).
    fn engine_info(&self) -> Option<std::collections::HashMap<String, String>> {
        let facts = self.engine.info()?;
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
        self.engine.supports_restart()
    }

    /// The model's template caps, as llama.cpp's `/props` names them (Python's `caps`).
    fn chat_template_caps(&self) -> Caps {
        self.core.lock().unwrap().dialect.caps()
    }

    fn apply_template(&self, req: &Value) -> Result<String, String> {
        // Python's `RawRoutes._apply_template` renders through the service's dialect and template.
        self.unit_apply_template(req)
    }

    fn count_tokens(&self, req: &Value) -> Result<usize, String> {
        // Python's `RawRoutes._count_tokens` counts through the service's dialect and template.
        self.unit_count_tokens(req)
    }

    fn run_raw(
        &self,
        args: RawRunArgs,
        emit: &mut dyn FnMut(RawItem) -> ServiceFlow,
    ) -> Result<(), SoloFailure> {
        self.unit_run_raw(args, emit)
    }

    /// Python's chat routes' `svc.prepare(...)`: prepare one chat request over the core without
    /// holding `core.lock()` across template rendering, BPE encoding, or media downloads/encodes.
    fn prepare(&self, args: &ChatPrepareArgs) -> Result<ChatPrepared, PrepareFailure> {
        self.unit_prepare(args)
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

    fn late_system(&self) -> bool {
        self.core.lock().unwrap().dialect.late_system()
    }

    fn anthropic_think_unasked(&self) -> bool {
        self.core.lock().unwrap().anthropic_think_unasked
    }

    /// Python's chat routes' `svc.run(...)`: run one chat request over the core — the owned
    /// [`ChatRunArgs`] bundle becomes a [`RunRequest`] over the prompt the core borrows. The text
    /// case builds the [`PromptText`] from the core's tokenizer, as [`RouterUnit::run_raw`] does
    /// for a raw prompt (the engine settles its count through it); the ids case hands its ids over
    /// as they are.
    ///
    /// Phased chat run over `ServiceCore`: releases the core's mutex across both `wait_turn` and
    /// `engine.generate`, so concurrent batched slots and status/monitor readers never stall behind
    /// an active chat generation.
    fn run(
        &self,
        args: ChatRunArgs,
        emit: &mut dyn FnMut(ServiceItem) -> ServiceFlow,
    ) -> Result<(), SoloFailure> {
        crate::service_run::run_chat_unit(&self.core, args, emit)
    }
}
