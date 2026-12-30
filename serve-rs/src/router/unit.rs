#[allow(unused_imports)]
use super::*;

/// The seam the router's turn rules read a model through. Python reads Service attributes with
/// `getattr` fallbacks; the Service implements this and the rule stays in the router.
pub trait RouterUnit: Send + Sync {
    /// The model's name (Python's `svc.model`): the queue-limit lines, the swap's record, the
    /// timeout's error.
    fn model(&self) -> String;
    /// The names this model answers to (Python's `svc.served_names()`); the model's own name
    /// until the Service states otherwise.
    fn served_names(&self) -> Vec<String> {
        vec![self.model()]
    }
    /// The cards the replica's engine is pinned to (Python's `gpu_indices`); none or empty reads
    /// as `gpu_index`.
    fn gpu_indices(&self) -> Option<Vec<i64>>;
    /// The replica's single card (Python's `gpu_index`); none reads as 0.
    fn gpu_index(&self) -> Option<i64>;
    /// The numbered vision sidecar's card (Python's `vision_card`); none when it has none.
    fn vision_card(&self) -> Option<i64>;
    /// Whether the replica's service was started with `--more-samplers on` (Python's
    /// `Service.more_samplers`, service_core.py:326): `require_more_samplers`
    /// (service_load.py:334-338) refuses a request that sets a sampler the flag did not turn
    /// on. A unit the seam cannot ask reads as off — exactly a server started without the flag.
    fn more_samplers(&self) -> bool {
        false
    }
    /// The requests on the replica with no token yet: reading their prompt, or waiting for the
    /// engine's one read (Python's `_reading`: the count under `status_lock` of live requests
    /// that are busy with no first token).
    fn reading(&self) -> usize;
    /// The engine's stated slot count (Python's `engine.expected_slots`); none when it says
    /// nothing.
    fn expected_slots(&self) -> Option<usize>;
    /// The engine's batch width (Python's `engine.batch`); 0 when it says nothing.
    fn batch(&self) -> usize;
    /// Start the replica's engine (Python's `replica.load`); the `Err` is the load's failure,
    /// which fails the swap's waiting batch (Python's `except` in `_swap`).
    fn load(&self) -> Result<(), ServerFailure>;
    /// Start the replica's engine without waiting for its FIFO — Python's `/v1/load` non-pool
    /// load (handler.py:691-703): the request's turn is already held, so the service's FIFO is
    /// taken without waiting and a held FIFO, or a busy/queued status, is
    /// [`ServerFailure::ModelBusy`]; the load itself is the service's ensure, not [`RouterUnit::load`]'s
    /// timeout-bound wait. The Service implements it over its core; the default is the plain load.
    fn control_load(&self) -> Result<(), ServerFailure> {
        self.load()
    }
    /// End the replica's engine (Python's `svc.stop`), the router's shutdown.
    fn stop(&self);
    /// End a parked replica's engine without waking it (Python's `svc.evict()`): the Service
    /// discards its engine and its vision sidecar. The `Err` names why the engine would not end.
    fn evict(&self) -> Result<(), String> {
        Ok(())
    }
    /// Whether the replica's engine process is alive (Python's `svc.engine.alive()`); a unit the
    /// seam cannot ask reads as alive, so nothing is pruned on a guess.
    fn alive(&self) -> bool {
        true
    }
    /// The replica's request monitor (Python's `svc.monitor`): the records the console's
    /// /api/monitor gathers and /api/monitor/clear clears. A unit without a service carries
    /// none, and the monitor routes then read and clear nothing for it.
    fn monitor(&self) -> Option<&crate::monitor::Monitor> {
        None
    }

    /// llama.cpp's `prompt_progress` for the request this unit runs (Python's `svc.prompt_progress`,
    /// which `serve/api/openai.py`'s `progress_chunk` reads on every ping while the prompt is read
    /// and once more as the first answer lands): the {total, cache, processed, time_ms} figures a
    /// streamed `prompt_progress` chunk carries, or None before the engine has said anything of the
    /// read. `n_prompt` stands in for the total when the engine has stated only the cached prefix.
    /// A unit without the service seam reads as None.
    fn prompt_progress(&self, n_prompt: Option<i64>) -> Option<crate::service_status::PromptProgressView> {
        let _ = n_prompt;
        None
    }

    // The swap worker's commands: a swap ends the victim engines (park them, with a cache, or
    // swap them out), marks the new model's replicas loading, then starts them. The Service
    // implements them over its engine; the defaults are the no-op answers of an engine that
    // cannot park, so a unit without the seam swaps without a cache.

    /// End the engine for another model's turn, its state spilling to disk (Python's
    /// `svc.swap_out()`); the `Err` is the engine's refusal.
    fn swap_out(&self) -> Result<(), ServerFailure> {
        Ok(())
    }
    /// Sleep the engine with its state kept in RAM (Python's `svc.park(fits)`): "asleep",
    /// "not loaded", "busy", "no ram" or "unsupported". `fits` asks the router whether the
    /// parked state fits the cache and the RAM; its answer is a reason, None when it fits. The
    /// `Err` is the engine's refusal, which fails the swap.
    fn park(&self, fits: &mut dyn FnMut() -> Option<String>) -> Result<String, ServerFailure> {
        let _ = fits;
        Ok("unsupported".to_string())
    }
    /// Why the engine cannot park in RAM at all (Python's `svc.park_refusal(floor_mib)`); None
    /// when it can.
    fn park_refusal(&self, floor_mib: i64) -> Option<String> {
        let _ = floor_mib;
        None
    }
    /// The RAM the engine would hold asleep (Python's `svc.park_need_mib()`); None when it cannot
    /// be read.
    fn park_need_mib(&self) -> Option<i64> {
        None
    }
    /// The RAM a sleeping engine holds (Python's `svc.held_mib()`); None when it cannot be read.
    fn held_mib(&self) -> Option<i64> {
        None
    }
    /// Mark the replica's load under way or ended (Python's `replica.loading = ...`).
    fn set_loading(&self, loading: bool) {
        let _ = loading;
    }
    /// The load's kind while it is under way (Python's `replica.load_kind = "wake"|"weights"`).
    fn set_load_kind(&self, kind: &str) {
        let _ = kind;
    }
    /// Clear the engine's load progress (Python's `replica.engine.load_status = {}`).
    fn clear_load_status(&self) {}
    /// The model file the caller named (Python's `svc.model_path`); the parallel-load admission
    /// reads it as a path candidate.
    fn model_path(&self) -> Option<String> {
        None
    }
    /// The engine's model file (Python's `svc.engine.model_path`).
    fn engine_model_path(&self) -> Option<String> {
        None
    }
    /// Whether the replica has a pre-load hook (Python's truthy `svc.before_load`); one forces
    /// the serial load path.
    fn before_load(&self) -> bool {
        false
    }

    // The shutdown's teardown: a sleeping engine is discarded (its VRAM is freed for the exit)
    // and every loaded or parked engine is closed. The defaults are the no-op answers of an
    // engine without the command.

    /// Whether the engine is asleep (Python's `svc.engine.asleep`).
    fn asleep(&self) -> bool {
        false
    }
    /// Discard a sleeping engine, freeing its VRAM (Python's `svc.engine.discard()`).
    fn discard(&self) -> Result<(), String> {
        Ok(())
    }
    /// Close the engine at shutdown, flushing its books (Python's `svc.engine.close()`).
    fn close(&self) -> Result<(), String> {
        Ok(())
    }

    // The control commands: the operational routes read and command a model through these. The
    // Service implements them over its engine; the defaults stand in for an engine without the
    // command, worded as the Service's own refusals (its `hasattr` checks).

    /// The engine's VRAM resize answer (Python's `svc.vram(reserve_mib)`): the figures, or the
    /// refusal, the silence or the death. `reserve_mib` is None for the starting reserve.
    fn vram(&self, reserve_mib: Option<i64>) -> Result<Value, ControlFailure> {
        let _ = reserve_mib;
        Err(ControlFailure::Refused("this engine cannot resize its VRAM use".to_string()))
    }
    /// Carry the machine's VRAM reserve for the model's next load (Python's
    /// `svc.vram_reserve = reserve_mib`).
    fn set_vram_reserve(&self, reserve_mib: Option<i64>) {
        let _ = reserve_mib;
    }
    /// The engine's TRIM answer (Python's `svc.trim()`): the figures, or the refusal or death.
    fn trim(&self) -> Result<Value, ControlFailure> {
        Err(ControlFailure::Refused("this engine cannot trim its memory".to_string()))
    }
    /// The flight recorder's dump (Python's `svc.trace()`).
    fn trace(&self) -> Result<Value, ControlFailure> {
        Err(ControlFailure::Refused("this engine cannot dump a trace".to_string()))
    }
    /// The conversation cache's emptied figures (Python's `r.clear_cache()`).
    fn clear_cache(&self) -> Result<Value, ControlFailure> {
        Err(ControlFailure::Refused("this engine has no conversation cache".to_string()))
    }

    // The ownership commands: an external owner takes or returns the GPU, one model sleeps as
    // idle-sleep does, and a model unloads between requests. The Service implements them over its
    // engine; the defaults answer "unsupported", the status Python's own Service gives an engine
    // without the command (its `hasattr` checks).

    /// Reclaim the GPU from an external owner (Python's `svc.wake()`): "awake" or "busy", or a
    /// refusal. A failed wake raises the engine-death family, which the `Err` carries.
    fn wake(&self) -> Result<Outcome, ControlFailure> {
        Ok(Outcome::new("unsupported", Some("this engine cannot reclaim the GPU"), Map::new()))
    }
    /// Put the engine to sleep (Python's `svc.sleep(external=...)`): "asleep", "not loaded",
    /// "busy", "no ram" or "unsupported". `external` holds the GPU until POST /wake.
    fn sleep(&self, external: bool) -> Result<Outcome, ControlFailure> {
        let _ = external;
        Ok(Outcome::new("unsupported", Some("this engine cannot sleep"), Map::new()))
    }
    /// Stop the engine between requests (Python's `svc.unload(idle_for=...)`): "unloaded",
    /// "not loaded", "busy" or "unsupported".
    fn unload(&self, idle_for: Option<f64>) -> Result<Outcome, ControlFailure> {
        let _ = idle_for;
        Ok(Outcome::new("unsupported", None, Map::new()))
    }
    /// Whether the engine can be unloaded at all (Python's `hasattr(svc.engine, "unload")`). An
    /// engine the seam cannot ask about reads as able to unload, so the unload path proceeds and
    /// the engine's own answer stands.
    fn supports_unload(&self) -> bool {
        true
    }
    /// Whether an external owner holds this model's GPU (Python's `svc.external_sleep`).
    fn external_sleep(&self) -> bool {
        false
    }
    /// An external owner takes or returns the GPU (Python's `svc.external_sleep = ...`).
    fn set_external_sleep(&self, held: bool) {
        let _ = held;
    }
    /// When the model last answered a request (Python's `svc.last_request_at`); None when it
    /// never has, and the idle check then reads `started_at`.
    fn last_request_at(&self) -> Option<f64> {
        None
    }
    /// When the model was created (Python's `svc.started_at`).
    fn started_at(&self) -> f64 {
        0.0
    }

    // The reporting half: the status routes read a model through these. The Service implements
    // them when the service layer lands; the defaults stand in for a model with nothing to
    // report, so the routing rules and their tests stay independent of the reports.

    /// Whether the replica's engine is loaded (Python's `svc.loaded()`).
    fn loaded(&self) -> bool {
        false
    }
    /// Whether the replica's load is under way (Python's `replica.loading`).
    fn loading(&self) -> bool {
        false
    }
    /// The running load (Python's `svc.load_progress()`, service_load.py:41-46): its kind and,
    /// for a weights load, the engine's own progress; None when no load is running. The
    /// `/health` 503 that `--health-loading 503` asks for reads it (handler.py:511-524).
    fn load_progress(&self) -> Option<Value> {
        None
    }
    /// The model's `/v1/models` row (Python's `svc.model_entry()`).
    fn model_entry(&self) -> Value {
        Value::Object(Map::new())
    }
    /// The replica's slot rows (Python's `svc.slot_table()[0]`).
    fn slot_table_rows(&self) -> Vec<Value> {
        Vec::new()
    }
    /// The model's `/metrics` report (Python's `svc.metrics()`).
    fn metrics_report(&self, include_slots: bool) -> Value {
        let _ = include_slots;
        Value::Object(Map::new())
    }
    /// The model's Prometheus snapshot (Python's `svc.prom_snapshot()`).
    fn prom_report(&self) -> Value {
        Value::Object(Map::new())
    }
    /// What the model does now (Python's `svc.run_state()`).
    fn run_state_report(&self) -> Value {
        Value::Object(Map::new())
    }
    /// The model's recent finished requests (Python's `svc.history`).
    fn history(&self) -> Vec<Value> {
        Vec::new()
    }
    /// The speeds the hardware history records for this model (Python's `svc.telemetry_extra()`).
    fn telemetry_extra(&self) -> Value {
        Value::Object(Map::new())
    }
    /// The engine binary's `{"version", "commit"}` (Python's `shared.build`); None when it could
    /// not be read.
    fn build_info(&self) -> Option<Value> {
        None
    }
    /// The request slots as the engine's status reports them: how many exist, how many run, how
    /// many wait (Python's `Service.slot_stats()`). The peak sampler sums them over a pool's
    /// replicas; the default states an idle engine.
    fn slot_stats(&self) -> SlotStats {
        SlotStats { total: 1, active: 0, queue_depth: 0 }
    }
    /// The engine's KV cells: the tokens its pool holds and its capacity (Python's
    /// `Service.kv_cells()`); the default states none in use.
    fn kv_cells(&self) -> KvCell {
        KvCell { used_tokens: 0, capacity_tokens: None }
    }
    /// The model's `/status` body — what the web status page reports (the logic Python inlines in
    /// the handler at `handler.py:527`, ported here as `ServiceCore::status_body`). The unit reads
    /// the wall clock itself, as every other report seam does. The default states an idle engine.
    fn status_body(&self) -> Value {
        Value::Object(Map::new())
    }
    /// The model's `/v1/status` body (Python's `svc.v1_status()`). The hardware sampler: Python
    /// mirrors it onto the service (`router.py`'s `svc.telemetry = sampler`) and `v1_status` reads
    /// `getattr(self, "telemetry", None)`; [`RouterUnit::set_telemetry`] is that mirror, and a
    /// unit never mirrored onto reads the fallback exactly as Python's `getattr` default does.
    /// The default states an idle engine.
    fn v1_status(&self) -> Value {
        Value::Object(Map::new())
    }
    /// Mirror the router's hardware sampler onto this unit — Python's
    /// `for svc in [*self.engines, self.shared]: svc.telemetry = sampler` in `start_telemetry`
    /// (`serve/router.py:688`). The sampler's readings feed the machine block of the unit's
    /// `metrics` and `v1_status` reports. The default drops the mirror; the Service stores it so
    /// its reports read the machine block off the real sampler.
    fn set_telemetry(&self, _sampler: Option<Arc<Telemetry>>) {
        let _ = _sampler;
    }

    // The console's `/props` seams (handler_pages.py's `_props`, 25-60). A unit that does not
    // implement one reports the graceful default — Python's `getattr` reading — never a failure:
    // an engine that does not report a fact reads as none.

    /// Python's `svc.wait_load()` (`service_load.py`), mapped to the 503 `ServerFailure`s the
    /// `/props` branch answers. The default is Python's `wait_load` on a service that is already
    /// loaded: it returns at once.
    fn wait_load(&self) -> Result<(), ServerFailure> {
        Ok(())
    }

    /// Python's `svc.engine.max_context`: the engine's context size. Zero reads as "the engine
    /// never reported one", which Python's `getattr` default is.
    fn engine_max_context(&self) -> u64 {
        0
    }

    /// Python's `getattr(svc.engine, "unloaded", False)`: an engine that ended without being
    /// unloaded. An engine that does not report it reads as loaded, the Python default.
    fn engine_unloaded(&self) -> bool {
        false
    }

    /// The engine's start-up `INFO` facts, in the string form [`crate::logit_bias::checked`]
    /// reads: Python's `checked(req, self.svc.engine)` (`handler_chat.py:54`,
    /// `handler_raw.py:129`) takes the **granted replica's** engine, so the facts have to come
    /// off the replica a turn resolved to and not off the server's own list of engines — a pool
    /// grants a replica whose vocab and batch are the card's, not the configured entry's. An
    /// engine that states no facts reads as none, and the check passes a bias through unchecked.
    fn engine_info(&self) -> Option<std::collections::HashMap<String, String>> {
        None
    }

    /// Python's `svc.sampling_defaults` (`service_core.py`): the model's generation defaults.
    fn sampling_defaults(&self) -> Map<String, Value> {
        Map::new()
    }

    /// Python's `svc.template.source`: the chat template's Jinja source. None when the service
    /// carries no template, which is what Python's `svc.template` reads as when none was set.
    fn template_source(&self) -> Option<String> {
        None
    }

    /// Python's `video_on`: whether a video is readable right now. The default reads as no.
    fn video_on(&self) -> bool {
        false
    }

    /// Whether the unit reads images at all (Python's `svc.vision is not None`). The default reads
    /// as no.
    fn has_vision(&self) -> bool {
        false
    }

    /// Python's `hasattr(svc.engine, "restart")`: the console's `/props` reports `models_autoload`.
    /// The default reads as no restart, so no autoload.
    fn supports_restart(&self) -> bool {
        false
    }

    /// The model's template caps, as llama.cpp's `/props` names them (Python's `caps`). The
    /// default is the base class's all-false dict.
    fn chat_template_caps(&self) -> Caps {
        Caps::default()
    }

    // The console's costing controls: Python's `/api/pricing` (handler.py:707) sets the shown
    // model's prices and answers the totals body, `/api/totals-reset` (handler.py:733) moves its
    // totals file aside and restarts the window. The defaults state an empty totals and no file:
    // a unit without a service carries neither, and the routes then report nothing.

    /// Set the shown model's prices and answer the totals body (Python's `/api/pricing`,
    /// handler.py:707-731): the updates applied under `status_lock`, the totals file rewritten,
    /// and the totals with their prices folded in. The default states an empty totals.
    fn set_pricing(&self, _updates: &[(String, Option<f64>)]) -> Value {
        let _ = _updates;
        Value::Object(Map::new())
    }

    /// Reset the shown model's costing window (Python's `/api/totals-reset`, handler.py:733-745):
    /// the current totals file moved aside, the counts zeroed, the window restarted and the file
    /// rewritten; the answer names the file the old window went to. The default states no file.
    fn reset_totals(&self) -> Result<Value, TotalsResetError> {
        Err(TotalsResetError::NoFile)
    }

    // The raw request operations: the raw routes render and count through a model's service. The
    // Service implements them over its core; the default stands in for a unit without the route.

    /// The chat template rendered for a request (Python's `RawRoutes._apply_template`). The default
    /// refuses, worded as the Service's own refusals are.
    fn apply_template(&self, req: &Value) -> Result<String, String> {
        let _ = req;
        Err("this model cannot render a template".to_string())
    }

    /// Python's `RawRoutes._count_tokens` counts the tokens in a request's prompt. The default refuses:
    /// only a unit carrying a service — and therefore a dialect and a template — can count.
    fn count_tokens(&self, req: &Value) -> Result<usize, String> {
        let _ = req;
        Err("this model cannot count tokens".to_string())
    }

    /// Python's `RawRoutes._completions` / `_kobold_generate` run a raw prompt through the model's
    /// service (`Service.run_raw`). The default refuses, worded as the Service's own refusals are; a
    /// unit carrying a service runs it over its core.
    fn run_raw(
        &self,
        args: RawRunArgs,
        emit: &mut dyn FnMut(RawItem) -> ServiceFlow,
    ) -> Result<(), SoloFailure> {
        let _ = (args, emit);
        Err(SoloFailure::Request(RequestError::Client(
            "this model cannot run a raw request".to_string(),
        )))
    }

    // The chat request operation: the chat routes run a prepared prompt through a model's service.

    /// Python's chat routes' `svc.prepare(...)` (`handler_chat.py:57`): render and settle a chat
    /// request's prompt on the model's service. Python prepares after `_take_turn` and `load`, on
    /// the granted replica, and the handler feeds the settled [`ChatPrepared`] back as
    /// [`RouterUnit::run`]'s args — this seam is that pair, shared by all three chat routes
    /// (OpenAI, Anthropic and Responses convert their own messages, then prepare the same way).
    /// The default refuses, worded as the other refusals are; a unit carrying a service runs it
    /// over its core.
    fn prepare(&self, args: &ChatPrepareArgs) -> Result<ChatPrepared, PrepareFailure> {
        let _ = args;
        Err(PrepareFailure::Request(RequestError::Client(
            "this model cannot prepare a chat request".to_string(),
        )))
    }

    /// Python's chat routes' `svc.run(...)` (`handler_chat.py`): run one chat request through the
    /// model's service, emitting its items through `emit` until the run ends or `emit` returns
    /// [`ServiceFlow::Stop`] — the consumer leaving early (Python's `GeneratorExit`, which winds
    /// the run down without a `Done`). The default refuses, worded as the Service's own refusals
    /// are; a unit carrying a service runs it over its core.
    fn run(
        &self,
        args: ChatRunArgs,
        emit: &mut dyn FnMut(ServiceItem) -> ServiceFlow,
    ) -> Result<(), SoloFailure> {
        let _ = (args, emit);
        Err(SoloFailure::Request(RequestError::Client(
            "this model cannot run a chat request".to_string(),
        )))
    }

    /// The model's dialect's format kwargs for the request's response format (Python's handler's
    /// `kw.update(self.svc.dialect.format_kwargs(req.get("response_format")))`,
    /// `handler_chat.py:37`): the kwargs the model's dialect adds to the request's template kwargs
    /// before the service prepares. The default adds none, as a dialect that overrides nothing does.
    fn format_kwargs(&self, response_format: Option<&Value>) -> Map<String, Value> {
        let _ = response_format;
        Map::new()
    }

    /// The model's dialect's opening of a forced call (Python's
    /// `forced_call(req.get("tool_choice"), tools, self.svc.dialect.forced_opening)`,
    /// `handler_chat.py:34`); empty where Python's `forced_opening` is None.
    fn forced_opening(&self, name: Option<&str>) -> String {
        let _ = name;
        String::new()
    }

    /// Whether the model's template keeps system messages after the first (`Dialect::late_system`).
    fn late_system(&self) -> bool {
        false
    }

    /// Whether an Anthropic request without an explicit thinking block defaults to thinking.
    fn anthropic_think_unasked(&self) -> bool {
        true
    }
}
