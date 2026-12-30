//! The multi-model router: the constants its pool routing and model cache are measured in, the
//! pure helpers the replica selection is built from ([`prefix_length`], [`gib`]), [`load_failure`]
//! — the error a waiting request gets when its model's load fails — and the turn rules themselves:
//! [`Router`]'s joins, grants, waits and leaves, and the replica selection of [`RouterState::grant`].
//! Mirrors `serve/router.py`; the swap driver (the `_run` worker, `_swap`, `_park`, `_evict`, the
//! guard) and the status routes land with the Service/engine seams under p4-router-service.
//!
//! The module docstring of `router.py` describes the turn rule; in short:
//!   * A request for a loaded model goes at once while no waiting request needs that model gone.
//!   * The first queued request whose model is not loaded decides the next swap.
//!   * A loaded model takes all the requests queued for it at that moment, in one batch; with a
//!     queue limit set, only as many as it has free slots, in order. A pool always waits here for
//!     a free slot. A session keeps its card while it has room.
//!   * A failed load fails that batch with the load's error and the queue moves on.

#![allow(dead_code)] // TODO(p4-router-service): the worker, the swap and the status routes use these.

use blake2::digest::consts::U16;
use blake2::{Blake2b, Digest};
use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Map, Value};
use tokio::sync::watch;

use crate::anthropic::ServiceItem;
use crate::console::tagged;
use crate::dialect::Caps;
use crate::engine_solo::SoloFailure;
use crate::errors::{ControlFailure, RequestError, ServerFailure};
use crate::live::{AnswerNowRefused, LiveRequest, LiveRequests};
use crate::parking::ModelCache;
use crate::pool_load::{parallel_loads_admitted, PoolReplica};
use crate::prometheus::Peaks;
use crate::service_core::{py_round, Outcome, REQUESTS_SHOWN};
use crate::service_raw::{RawItem, RawRunArgs};
use crate::service_run::{ChatPrepared, ChatPrepareArgs, ChatRunArgs, PrepareFailure, ServiceFlow};
use crate::service_status::{pool_kv, KvCell, SlotStats};
use crate::telemetry::Telemetry;
use crate::startup::{Registry, FAILED, READY, REGISTER_WAIT_S, STARTING, Served};

/// A model's last request may still be closing its books when its turn ends (Python's
/// `PARK_BUSY_WAIT_S`).
pub const PARK_BUSY_WAIT_S: f64 = 3.0;
/// How often the RAM floor is checked while models are parked (Python's `GUARD_BEAT_S`).
pub const GUARD_BEAT_S: f64 = 2.0;

/// The sessions a pool remembers, and the prompt heads it keeps per replica (Python's
/// `POOL_SESSION_LIMIT` / `POOL_PREFIX_LIMIT`).
pub const POOL_SESSION_LIMIT: usize = 1024;
pub const POOL_PREFIX_LIMIT: usize = 16;
/// A prompt head is kept to this many characters (Python's `POOL_PREFIX_CHARS`).
pub const POOL_PREFIX_CHARS: usize = 4096;
/// The session key's length in bytes: Python's `hashlib.blake2b(..., digest_size=16)`.
pub const SESSION_KEY_BYTES: usize = 16;

/// A pool's replica states, busiest first: a pool's report shows its busiest replica. Python's
/// `LIVE_ORDER`.
pub const LIVE_ORDER: [&str; 6] = ["generating", "reading", "loading", "idle", "asleep", "unloaded"];

/// A state's place in [`LIVE_ORDER`]; one outside the vocabulary sorts last (Python's
/// `LIVE_ORDER.index` raises, which a report never should).
fn live_order_rank(state: &str) -> usize {
    LIVE_ORDER.iter().position(|name| *name == state).unwrap_or(LIVE_ORDER.len())
}

/// The sample's `slot_tok_s` list, created when the sample states none (Python's
/// `sample["slot_tok_s"] = [*sample["slot_tok_s"], ...]` reads the key as a list; a telemetry
/// sample always states one, so creating it is the lenient reading of a missing key).
fn slot_list_of(sample: &mut Value) -> &mut Vec<Value> {
    let object = sample
        .as_object_mut()
        .expect("a telemetry sample is an object");
    if !object.get("slot_tok_s").is_some_and(Value::is_array) {
        object.insert("slot_tok_s".to_string(), Value::Array(Vec::new()));
    }
    object
        .get_mut("slot_tok_s")
        .and_then(Value::as_array_mut)
        .expect("slot_tok_s is a list")
}

/// One live report's `kv` cell as a [`KvCell`] for [`pool_kv`] (Python's `r["kv"]`); a missing
/// cell reads as zero in use with no capacity, the lenient reading of `k["used_tokens"]`.
fn kv_cell_of(kv: Option<&Value>) -> KvCell {
    let used = kv
        .and_then(|value| value.get("used_tokens"))
        .and_then(Value::as_i64)
        .unwrap_or(0);
    let capacity = kv
        .and_then(|value| value.get("capacity_tokens"))
        .and_then(Value::as_i64);
    KvCell { used_tokens: used, capacity_tokens: capacity }
}

/// Spread a figures object's keys into `into` (Python's `**figures`). A non-object figure is
/// Python's `**` raising a `TypeError`; the control seams' contract is a JSON object, so a
/// non-object reads as no figures.
fn insert_figures(into: &mut Map<String, Value>, figures: &Value) {
    if let Value::Object(object) = figures {
        for (key, value) in object {
            into.insert(key.clone(), value.clone());
        }
    }
}

/// Python's `{"model": name, **figures}`: the model's name first, the figures' keys after it.
fn with_model(name: &str, figures: &Value) -> Value {
    let mut row = Map::new();
    row.insert("model".to_string(), json!(name));
    insert_figures(&mut row, figures);
    Value::Object(row)
}

/// Python's `int(got.get(key) or 0)`: a missing, null or zero figure is zero, and a float
/// truncates toward zero as `int()` does. A non-number reads as zero where Python's `int()`
/// would raise or parse a string; the engine's figures are numbers.
fn figure_or_zero(got: &Value, key: &str) -> i64 {
    got.get(key)
        .and_then(|value| value.as_i64().or_else(|| value.as_f64().map(|figure| figure as i64)))
        .unwrap_or(0)
}

/// A plain status answer: Python returns a bare str where it returns an Outcome, so the status
/// stands alone with no reason and no numbers.
fn plain(status: &str) -> Outcome {
    Outcome::new(status, None, Map::new())
}

/// Find the shared prefix, ignoring short incidental matches. Mirrors `prefix_length`: an exact
/// match returns the whole length; a shared prefix shorter than the 32-character floor is not a
/// hint of where the K/V sits, so it reads as none (the binary search then starts at that floor).
/// Python indexes strings by code point, so the comparison runs over chars, not bytes.
pub fn prefix_length(prompt: &str, previous: &str) -> usize {
    let p: Vec<char> = prompt.chars().collect();
    let q: Vec<char> = previous.chars().collect();
    if p == q {
        return p.len();
    }
    // Python's `low = 32`: a shared prefix shorter than this is an incidental match.
    let floor: usize = 32;
    let high = p.len().min(q.len());
    if high < floor || q[..floor] != p[..floor] {
        return 0;
    }
    let mut low = floor;
    let mut high = high;
    while low < high {
        let middle = (low + high + 1) / 2;
        if q[..middle] == p[..middle] {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    low
}

/// A figure in MiB worded as GiB to one decimal (Python's `gib`, `f"{mib / 1024:.1f} GiB"`). The
/// division of an integer by 1024 is exact in `f64`, and Rust's `{:.1}` rounds halves to even as
/// Python's `:.1f` does, so the two agree on every figure.
pub fn gib(mib: i64) -> String {
    format!("{:.1} GiB", mib as f64 / 1024.0)
}

/// The session key: Python's `hashlib.blake2b(session.encode("utf-8", "surrogatepass"),
/// digest_size=16).digest()`. A Rust `String` cannot hold a lone surrogate, so the encoding is
/// plain UTF-8; the digest's only job is to fix the key's size, and equality is what the pool's
/// session bookkeeping reads from it.
pub fn session_key(session: &str) -> Vec<u8> {
    let mut hasher = Blake2b::<U16>::new();
    hasher.update(session.as_bytes());
    let digest: [u8; SESSION_KEY_BYTES] = hasher.finalize().into();
    digest.to_vec()
}

/// A request's state (Python's `WAITING, GRANTED, FAILED, LEFT`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TurnState {
    /// Waiting in the queue.
    Waiting,
    /// Granted until it leaves.
    Granted,
    /// Failed before or while queued; `Turn`'s error says why.
    Failed,
    /// Left: the request ended, or its queue time ran out.
    Left,
}

/// Why `/api/totals-reset` could not reset (Python's missing-totals 400 and its uncaught
/// `OSError`, handler.py:736-738).
#[derive(Debug)]
pub enum TotalsResetError {
    /// No totals file is configured (Python's `if not shown.totals_path`).
    NoFile,
    /// The reset's file move failed (Python's uncaught `OSError`).
    Io(String),
}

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
}

/// A unit's identity: Python compares Services with `is` and keys `id()`-based dicts, so the
/// pointer stands in for the object. An address can be reused once a unit is dropped; the Python
/// `id()` has the same hazard, and the router keeps its units alive while they are registered.
fn unit_key(unit: &Arc<dyn RouterUnit>) -> usize {
    Arc::as_ptr(unit) as *const u8 as usize
}

fn unit_eq(a: &Arc<dyn RouterUnit>, b: &Arc<dyn RouterUnit>) -> bool {
    Arc::ptr_eq(a, b)
}

/// The registry's narrow `Served` snapshot of a unit: the names and the model name it carries, so
/// the slot reports the registered model. Python keeps the Service itself in the slot; the
/// reporting seam reads the router's own services, which are the same objects, so a snapshot
/// carries the same facts.
struct RegisteredUnit {
    names: Vec<String>,
    model: String,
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
    live: Mutex<TurnLive>,
}

struct TurnLive {
    state: TurnState,
    error: Option<ServerFailure>,
    /// The replica the turn was granted to (Python's `replica`; the service itself until a pool
    /// selection replaces it).
    replica: Arc<dyn RouterUnit>,
}

impl Turn {
    fn new(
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
struct SwapUnderWay {
    svc: Arc<dyn RouterUnit>,
    /// The models being ended, worded for the status routes; none for a first load.
    from: Option<String>,
    victims: Vec<Arc<dyn RouterUnit>>,
    /// `"unloading"` or `"loading"`.
    phase: String,
    since: f64,
}

/// The requests the queue limits answered, since start (Python's `self.refused`).
#[derive(Default)]
struct Refused {
    full: usize,
    timeout: usize,
}

/// A pool's session book: which replica each session ran on, least recently used first
/// (Python's `defaultdict(OrderedDict)` of the session key to the replica).
#[derive(Default)]
struct SessionBook {
    entries: Vec<(Vec<u8>, Arc<dyn RouterUnit>)>,
}

impl SessionBook {
    fn contains(&self, session: &[u8]) -> bool {
        self.entries.iter().any(|(known, _)| known == session)
    }

    fn get(&self, session: &[u8]) -> Option<&Arc<dyn RouterUnit>> {
        self.entries
            .iter()
            .find(|(known, _)| known == session)
            .map(|(_, replica)| replica)
    }

    /// Python's `sessions[key] = replica` plus `move_to_end` plus the limit's eviction: the entry
    /// goes to the back (most recent) and the book keeps at most `POOL_SESSION_LIMIT`.
    fn put(&mut self, session: Vec<u8>, replica: Arc<dyn RouterUnit>) {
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
struct LoadRank {
    full: bool,
    reading: bool,
    load: f64,
    slots: i64,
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
struct Park {
    cache: Option<ModelCache>,
}

/// The router's state, guarded by one lock (Python's condition variable). The methods documented
/// "caller holds the lock" in Python are private methods here.
struct RouterState {
    max_loaded: usize,
    max_queue: usize,
    queue_timeout: f64,
    refused: Refused,
    /// The loaded models, least recently used first (Python's `active` OrderedDict).
    active: Vec<Arc<dyn RouterUnit>>,
    /// Each model's granted requests that have not left (Python's `busy` Counter).
    busy: HashMap<usize, i64>,
    /// The models externally parked; no automatic turns until wake (Python's `slept`).
    slept: Vec<Arc<dyn RouterUnit>>,
    services: Vec<Arc<dyn RouterUnit>>,
    /// Each pooled model's replicas, by the model's identity (Python's `pools`).
    pools: HashMap<usize, Vec<Arc<dyn RouterUnit>>>,
    pool_spread: bool,
    /// Every replica of every service (Python's `engines`).
    engines: Vec<Arc<dyn RouterUnit>>,
    /// Each replica's primary model (Python's `primary`).
    primary: HashMap<usize, Arc<dyn RouterUnit>>,
    /// The requests in flight per replica (Python's `in_flight` Counter).
    in_flight: HashMap<usize, i64>,
    /// The forced calls in flight per model (Python's `forced_in_flight` Counter).
    forced_in_flight: HashMap<usize, i64>,
    /// Each pool's session book (Python's `pool_sessions`).
    pool_sessions: HashMap<usize, SessionBook>,
    /// The rotation cursor per pool (Python's `pool_session_cursors`).
    pool_session_cursors: HashMap<usize, usize>,
    /// The prompt heads per replica, oldest first (Python's `pool_prefixes`).
    pool_prefixes: HashMap<usize, VecDeque<String>>,
    /// The available RAM under which the least recently used parked model is ended.
    ram_floor_mib: i64,
    /// The model shown while none is loaded; stands in for the first model (Python's `_front`).
    front: Option<Arc<dyn RouterUnit>>,
    /// When the router was created (Python's `created`).
    created: f64,
    /// The waiting requests, in arrival order (Python's `queue`).
    queue: VecDeque<Arc<Turn>>,
    /// Granted requests that have not left (Python's `running`).
    running: i64,
    /// The swap under way (Python's `swap`).
    swap: Option<SwapUnderWay>,
    /// The active service being unloaded; holds its new turns and swaps (Python's `_unloading`).
    unloading: Option<Arc<dyn RouterUnit>>,
    /// Reject arrivals during an external ownership transition (Python's `_sleep_control`).
    sleep_control: bool,
    /// POST /pause: new requests are refused until POST /wake (Python's `paused`).
    paused: bool,
    pause_generation: usize,
    /// Swaps done since start (Python's `swaps`).
    swaps: usize,
    /// A model's last load's failure, until one succeeds, by the model's identity
    /// (Python's `errors`).
    errors: HashMap<usize, String>,
    stopping: bool,
    /// The running requests, for answer now (Python's `live`).
    live: LiveRequests,
    /// Each model's high-water marks since start, for /metrics (Python's `peaks`).
    peaks: Peaks,
}

impl RouterState {
    fn new(services: Vec<Arc<dyn RouterUnit>>, config: &RouterConfig, created: f64) -> Self {
        let mut pools: HashMap<usize, Vec<Arc<dyn RouterUnit>>> = HashMap::new();
        let mut primary: HashMap<usize, Arc<dyn RouterUnit>> = HashMap::new();
        for (svc, replicas) in &config.pools {
            pools.insert(unit_key(svc), replicas.clone());
            for replica in replicas {
                primary.insert(unit_key(replica), svc.clone());
            }
        }
        let engines: Vec<Arc<dyn RouterUnit>> = services
            .iter()
            .flat_map(|svc| {
                pools
                    .get(&unit_key(svc))
                    .cloned()
                    .unwrap_or_else(|| vec![svc.clone()])
            })
            .collect();
        let front = services.first().cloned();
        // A lone model with no pool is loaded from the start.
        let mut active = Vec::new();
        if services.len() == 1 && pools.is_empty() {
            if let Some(front) = &front {
                active.push(front.clone());
            }
        }
        Self {
            max_loaded: config.max_loaded,
            max_queue: config.max_queue,
            queue_timeout: config.queue_timeout,
            refused: Refused::default(),
            active,
            busy: HashMap::new(),
            slept: Vec::new(),
            services,
            pools,
            pool_spread: config.pool_spread,
            engines,
            primary,
            in_flight: HashMap::new(),
            forced_in_flight: HashMap::new(),
            pool_sessions: HashMap::new(),
            pool_session_cursors: HashMap::new(),
            pool_prefixes: HashMap::new(),
            ram_floor_mib: config.ram_floor_mib,
            front,
            created,
            queue: VecDeque::new(),
            running: 0,
            swap: None,
            unloading: None,
            sleep_control: false,
            paused: false,
            pause_generation: 0,
            swaps: 0,
            errors: HashMap::new(),
            stopping: false,
            live: LiveRequests::new(),
            peaks: Peaks::new(),
        }
    }

    /// Python's `replicas_for`: the pool's replicas, or the service itself.
    fn replicas_for(&self, svc: &Arc<dyn RouterUnit>) -> Vec<Arc<dyn RouterUnit>> {
        self.pools
            .get(&unit_key(svc))
            .cloned()
            .unwrap_or_else(|| vec![svc.clone()])
    }

    /// The cards a model uses: every replica's engine cards and its numbered vision sidecar's
    /// (Python's `cards`).
    fn cards_of(&self, svc: &Arc<dyn RouterUnit>) -> BTreeSet<i64> {
        let mut cards = BTreeSet::new();
        for replica in self.replicas_for(svc) {
            let indices: Vec<i64> = match replica.gpu_indices() {
                Some(indices) if !indices.is_empty() => indices,
                _ => vec![replica.gpu_index().unwrap_or(0)],
            };
            cards.extend(indices);
            if let Some(vision) = replica.vision_card() {
                cards.insert(vision);
            }
        }
        cards
    }

    /// The loaded models that end before `svc` loads: every one on a card it needs, then while
    /// the count is full the least recently used idle ones (a busy one when none is idle, which
    /// then drains). Caller holds the lock. (Python's `_victims`.)
    fn victims_of(&self, svc: &Arc<dyn RouterUnit>) -> Vec<Arc<dyn RouterUnit>> {
        let need = self.cards_of(svc);
        let mut out: Vec<Arc<dyn RouterUnit>> = self
            .active
            .iter()
            .filter(|s| !unit_eq(s, svc) && !self.cards_of(s).is_disjoint(&need))
            .cloned()
            .collect();
        let rest: Vec<Arc<dyn RouterUnit>> = self
            .active
            .iter()
            .filter(|s| !unit_eq(s, svc) && !out.iter().any(|o| unit_eq(o, s)))
            .cloned()
            .collect();
        let over = rest.len() as i64 + 1 - self.max_loaded as i64;
        if over > 0 {
            let busy_of = |s: &Arc<dyn RouterUnit>| self.busy.get(&unit_key(s)).copied().unwrap_or(0);
            // The idle ones first, then the busy ones, and only as many as the count is over.
            let mut idle_then_busy: Vec<Arc<dyn RouterUnit>> =
                rest.iter().filter(|s| busy_of(s) == 0).cloned().collect();
            idle_then_busy.extend(rest.iter().filter(|s| busy_of(s) != 0).cloned());
            out.extend(idle_then_busy.into_iter().take(over as usize));
        }
        out
    }

    /// Whether turns for `svc` wait rather than go: it is not loaded, being unloaded or swapped
    /// out, or the first waiting request for a model not loaded, queued before any of its own,
    /// needs it gone. Caller holds the lock. (Python's `_held_back`.)
    fn held_back(&self, svc: &Arc<dyn RouterUnit>) -> bool {
        if !self.active.iter().any(|s| unit_eq(s, svc))
            || self.unloading.as_ref().is_some_and(|u| unit_eq(u, svc))
        {
            return true;
        }
        if let Some(swap) = &self.swap {
            if swap.victims.iter().any(|v| unit_eq(v, svc)) {
                return true;
            }
        }
        for turn in &self.queue {
            if unit_eq(&turn.svc, svc) {
                // Its own waiting request is ahead of any swap.
                return false;
            }
            if !self.active.iter().any(|s| unit_eq(s, &turn.svc)) {
                return self
                    .victims_of(&turn.svc)
                    .iter()
                    .any(|v| unit_eq(v, svc));
            }
        }
        false
    }

    /// The slots a replica generates at once: its engine's count (while it starts, the one it
    /// will have); one when it says nothing. (Python's `_replica_slots`.)
    fn replica_slots(&self, replica: &Arc<dyn RouterUnit>) -> i64 {
        let stated = replica.expected_slots().unwrap_or(0) as i64;
        let slots = if stated > 0 { stated } else { replica.batch() as i64 };
        slots.max(1)
    }

    /// Whether `turn` finds a free slot for it on its model: a generation needs one on some
    /// replica, anything else none. Caller holds the lock. (Python's `_has_slot`.)
    fn has_slot(&self, turn: &Turn) -> bool {
        let svc_key = unit_key(&turn.svc);
        // A forced call can release its engine slot between thinking and the tool pass. Keep
        // later generations here too until the whole turn ends, so they cannot take that slot
        // between passes.
        let wait_here = self.pools.contains_key(&svc_key)
            || self.max_queue > 0
            || self.queue_timeout > 0.0
            || turn.forced
            || self.forced_in_flight.get(&svc_key).copied().unwrap_or(0) > 0;
        if !(turn.generation && turn.holds && wait_here) {
            return true;
        }
        self.replicas_for(&turn.svc)
            .iter()
            .any(|r| {
                self.in_flight
                    .get(&unit_key(r))
                    .copied()
                    .unwrap_or(0)
                    < self.replica_slots(r) as i64
            })
    }

    /// Whether the replica a session or a prompt head prefers takes the turn from the least
    /// loaded one. It does while it has a free slot; once it is full the turn goes to a sibling
    /// with room. (Python's `_affinity_takes`.)
    fn affinity_takes(&self, preferred: &Arc<dyn RouterUnit>, least: &Arc<dyn RouterUnit>) -> bool {
        let inflight =
            |r: &Arc<dyn RouterUnit>| self.in_flight.get(&unit_key(r)).copied().unwrap_or(0);
        if inflight(preferred) < self.replica_slots(preferred) as i64 {
            return true;
        }
        inflight(least) >= self.replica_slots(least) as i64
    }

    /// Grant `turn`: select the replica for a pooled generation, record the session or the
    /// prompt head, and take the turn's place. Caller holds the lock. (Python's `_grant`.)
    fn grant(&mut self, turn: &Arc<Turn>) {
        let svc_key = unit_key(&turn.svc);
        // Python: `replicas = self.pools.get(turn.svc); if replicas and turn.generation:` — the
        // pool selection runs only for a pooled model's generation.
        let pooled: Option<Vec<Arc<dyn RouterUnit>>> = if turn.generation {
            self.pools.get(&svc_key).filter(|p| !p.is_empty()).cloned()
        } else {
            None
        };
        let mut chosen: Option<Arc<dyn RouterUnit>> = None;
        if let Some(pool) = pooled {
            let new_session = turn.session.as_ref().is_some_and(|session| {
                !self
                    .pool_sessions
                    .get(&svc_key)
                    .is_some_and(|book| book.contains(session))
            });
            let mut candidates = pool.clone();
            if new_session {
                // Rotate a local sequence so unseen sessions alternate across equal replicas.
                let cursor = *self.pool_session_cursors.entry(svc_key).or_insert(0) % candidates.len();
                let mut rotated: Vec<Arc<dyn RouterUnit>> = candidates[cursor..].to_vec();
                rotated.extend_from_slice(&candidates[..cursor]);
                candidates = rotated;
            }
            // The least loaded replica: one with a free slot, then one reading no prompt (an
            // engine reads one prompt at a time, so a turn sent to a reading card waits for that
            // read whatever slots are free), then by how full it is (requests over its slots),
            // so a card with fewer slots ("max-running": "16,8") gets its share and not half;
            // ties go to the one with more slots. Python's `min` keeps the first minimum.
            let reading: Vec<usize> = candidates.iter().map(|r| r.reading()).collect();
            let inflight =
                |r: &Arc<dyn RouterUnit>| self.in_flight.get(&unit_key(r)).copied().unwrap_or(0);
            let rank = |r: &Arc<dyn RouterUnit>, i: usize| LoadRank {
                full: inflight(r) >= self.replica_slots(r) as i64,
                reading: reading[i] > 0,
                load: inflight(r) as f64 / self.replica_slots(r) as f64,
                slots: -(self.replica_slots(r) as i64),
            };
            let mut least = 0usize;
            for i in 1..candidates.len() {
                if rank(&candidates[i], i) < rank(&candidates[least], least) {
                    least = i;
                }
            }
            let mut preferred: Option<Arc<dyn RouterUnit>> = None;
            if let Some(session) = &turn.session {
                preferred = self
                    .pool_sessions
                    .get(&svc_key)
                    .and_then(|book| book.get(session))
                    .cloned();
            } else if !turn.prefix.is_empty() {
                // A prompt head is a weak hint of where the K/V sits. Python's affinity tuples
                // are `(room, idle, -busy, length)` spread or `(length, idle, -busy)` packed;
                // the bools become 0/1 so both modes compare as one shape — Python never mixes
                // the two within a router.
                let affinity = |r: &Arc<dyn RouterUnit>, i: usize| -> [i64; 4] {
                    let length = self
                        .pool_prefixes
                        .get(&unit_key(r))
                        .map(|heads| {
                            heads
                                .iter()
                                .map(|head| prefix_length(&turn.prefix, head) as i64)
                                .max()
                                .unwrap_or(0)
                        })
                        .unwrap_or(0);
                    let busy = inflight(r);
                    let idle = (reading[i] == 0) as i64;
                    let room = (busy < self.replica_slots(r) as i64) as i64;
                    if self.pool_spread {
                        [room, idle, -busy, length]
                    } else {
                        [length, idle, -busy, 0]
                    }
                };
                // Python's `max` keeps the first maximum on ties.
                let mut best: Option<[i64; 4]> = None;
                let mut candidate = 0usize;
                for (i, r) in candidates.iter().enumerate() {
                    let value = affinity(r, i);
                    let better = match best {
                        None => true,
                        Some(previous) => value > previous,
                    };
                    if better {
                        best = Some(value);
                        candidate = i;
                    }
                }
                if self.pool_spread {
                    least = candidate;
                } else {
                    // Python reads `best[0] and not (reading[candidate] and not reading[least])`;
                    // `best[0]` is the winning affinity tuple — a non-empty tuple, always truthy —
                    // so the real test is the second half: a prompt head does not hold a turn
                    // behind a read while a card that reads nothing has room.
                    let holds_behind_read = reading[candidate] > 0 && reading[least] == 0;
                    if !holds_behind_read {
                        preferred = Some(candidates[candidate].clone());
                    }
                }
            }
            chosen = match &preferred {
                Some(preferred) if self.affinity_takes(preferred, &candidates[least]) => {
                    Some(preferred.clone())
                }
                _ => Some(candidates[least].clone()),
            };
            // The bookkeeping happens at the grant, on the chosen replica.
            if let Some(session) = &turn.session {
                if new_session {
                    // Advance past the selected replica in original order for unseen sessions only.
                    let index = pool.iter().position(|r| unit_eq(r, &chosen.clone().unwrap())).unwrap_or(0);
                    self.pool_session_cursors
                        .insert(svc_key, (index + 1) % pool.len());
                }
                let sessions = self.pool_sessions.entry(svc_key).or_default();
                sessions.put(session.clone(), chosen.clone().unwrap());
            } else if !turn.prefix.is_empty() {
                let replica = chosen.clone().unwrap();
                let recent = self.pool_prefixes.entry(unit_key(&replica)).or_default();
                if let Some(index) = recent.iter().position(|head| *head == turn.prefix) {
                    recent.remove(index);
                }
                recent.push_back(turn.prefix.clone());
                while recent.len() > POOL_PREFIX_LIMIT {
                    recent.pop_front();
                }
            }
        }
        let replica_key = {
            let mut live = turn.live.lock().unwrap();
            if let Some(chosen) = chosen {
                live.replica = chosen;
            }
            live.state = TurnState::Granted;
            unit_key(&live.replica)
        };
        if turn.generation && turn.holds {
            *self.in_flight.entry(replica_key).or_insert(0) += 1;
            if turn.forced {
                *self.forced_in_flight.entry(svc_key).or_insert(0) += 1;
            }
        }
        self.running += turn.holds as i64;
        *self.busy.entry(svc_key).or_insert(0) += turn.holds as i64;
        if let Some(index) = self.active.iter().position(|s| unit_eq(s, &turn.svc)) {
            let svc = self.active.remove(index);
            self.active.push(svc); // the most recently used
        }
    }

    /// The queued requests for `svc` go now, in order, while each finds a slot. Caller holds the
    /// lock; the caller notifies. (Python's `_grant_batch`.)
    fn grant_batch(&mut self, svc: &Arc<dyn RouterUnit>) {
        let svc_key = unit_key(svc);
        let targets: Vec<Arc<Turn>> = self
            .queue
            .iter()
            .filter(|t| unit_eq(&t.svc, svc))
            .cloned()
            .collect();
        for turn in targets {
            if !self.has_slot(&turn) {
                if self.pools.contains_key(&svc_key) {
                    // A non-generation turn needs no replica slot.
                    continue;
                }
                break;
            }
            Self::remove_queued(&mut self.queue, &turn);
            self.grant(&turn);
        }
    }

    /// The queued requests for `svc` fail with the load's error. Caller holds the lock; the
    /// caller notifies. (Python's `_fail_batch`.)
    fn fail_batch(&mut self, svc: &Arc<dyn RouterUnit>, error: &ServerFailure) {
        let targets: Vec<Arc<Turn>> = self
            .queue
            .iter()
            .filter(|t| unit_eq(&t.svc, svc))
            .cloned()
            .collect();
        for turn in targets {
            Self::remove_queued(&mut self.queue, &turn);
            fail_turn(&turn, error.clone());
        }
    }

    /// (the model to load next, the loaded models it ends) once its swap may start, else None;
    /// the queued requests of loaded models that nothing holds back go first. Caller holds the
    /// lock; the caller notifies. (Python's `_next_swap`.)
    fn next_swap(&mut self) -> Option<(Arc<dyn RouterUnit>, Vec<Arc<dyn RouterUnit>>)> {
        // The queued requests of loaded models that nothing holds back go first.
        let mut ordered: Vec<Arc<dyn RouterUnit>> = Vec::new();
        for turn in &self.queue {
            if !ordered.iter().any(|s| unit_eq(s, &turn.svc)) {
                ordered.push(turn.svc.clone());
            }
        }
        for svc in &ordered {
            if !self.held_back(svc) {
                self.grant_batch(svc);
            }
        }
        let queued: Vec<Arc<dyn RouterUnit>> = self.queue.iter().map(|t| t.svc.clone()).collect();
        let head = queued
            .into_iter()
            .find(|svc| !self.active.iter().any(|s| unit_eq(s, svc)))?;
        if self.unloading.is_some() {
            return None;
        }
        let victims = self.victims_of(&head);
        if victims
            .iter()
            .any(|v| self.busy.get(&unit_key(v)).copied().unwrap_or(0) != 0)
        {
            return None;
        }
        Some((head, victims))
    }

    /// Python's `queue.remove(turn)`: by identity. Every path here removes a turn the router
    /// itself queued, so the miss is unreachable (Python's `deque.remove` would raise).
    fn remove_queued(queue: &mut VecDeque<Arc<Turn>>, turn: &Arc<Turn>) {
        if let Some(index) = queue.iter().position(|t| Arc::ptr_eq(t, turn)) {
            queue.remove(index);
        }
    }
}

/// The machine's available RAM reader and the registration wait: the two seams production sets
/// once at construction and the tests override. See the `Router::seams` field.
struct RouterSeams {
    /// The machine's available RAM in MiB, None when unreadable (Python's `available_ram_mib`).
    ram_reader: Arc<dyn Fn() -> Option<i64> + Send + Sync>,
    /// How long a request waits for its model's registration before a 503 (Python's
    /// `REGISTER_WAIT_S`).
    register_wait_s: f64,
}

/// The router: up to `max_loaded` models loaded at once, each with one or more replicas, and the
/// turn rule that keeps mixed traffic from starving or thrashing. Mirrors `Router`'s constructor,
/// joins, waits, leaves and the swap worker.
pub struct Router {
    state: Mutex<RouterState>,
    /// Python's condition variable: the lock above plus the waiting requests' wakeup.
    cv: Condvar,
    /// The async waiters' wakeup (handoff 5.2 option 2): every grant, leave and failure bumps
    /// it, so the async queue wait wakes its task at the grant instead of parking a blocking
    /// thread on `cv`. The condvar still serves the synchronous wait.
    wake: watch::Sender<u64>,
    /// When a request arrived and how long it waited (Python's `clock`; tests set it).
    clock: Arc<dyn Fn() -> f64 + Send + Sync>,
    /// The model cache and its guard (Python's `park_lock` + `cache`).
    park: Mutex<Park>,
    /// The models still to register, or None when all are here (Python's `registry`). The handler
    /// attaches it while the start-up checks run; Python passes it to the constructor.
    registry: Mutex<Option<Arc<Registry>>>,
    /// The machine's available RAM reader and the registration wait: the two seams production
    /// sets once at construction and the tests override (Python mocks
    /// `serve.router.available_ram_mib` and patches `REGISTER_WAIT_S`). A `Mutex` because the
    /// router is shared through an `Arc` and this toolchain's `Arc::get_mut` wants no outstanding
    /// weak — the worker's self-reference is one. A leaf lock: nothing nests under it.
    seams: Mutex<RouterSeams>,
    /// The weak self-reference the worker thread upgrades to an owned `Arc` (Python's daemon
    /// thread holds the router itself; the worker thread here holds an `Arc` from this).
    self_ref: Weak<Router>,
    /// The swap worker's thread handle; None when it has not been started (Python's `worker`).
    worker: Mutex<Option<thread::JoinHandle<()>>>,
    /// Whether `join`/`preload` actually start the worker. The tests switch it off and drive
    /// `next_swap`/`grant_batch` by hand (the `complete_load` helper); the worker's own tests
    /// switch it back on. Production leaves it on.
    worker_enabled: AtomicBool,
    /// The hardware sampler, when one has been started (Python's `shared.telemetry`; the Rust
    /// slice keeps it on the router — see `start_telemetry`).
    telemetry: Mutex<Option<Arc<Telemetry>>>,
}

impl Router {
    /// Python's `Router(services, cache_mib, ram_floor_mib, ..., pools, max_loaded, max_queue,
    /// queue_timeout, pool_spread)`; `shared` and `registry` land with their own batches. The
    /// `ValueError` of a model cache under 1 MiB propagates as the `Err`.
    pub fn new(
        services: Vec<Arc<dyn RouterUnit>>,
        config: RouterConfig,
    ) -> Result<Arc<Self>, String> {
        Self::with_clock(services, config, None)
    }

    /// The constructor with the clock injected (Python's `Router.clock`, which the tests set).
    /// The router comes back as an `Arc` so the worker thread can hold an owned handle to it
    /// (Python's daemon thread holds the router itself).
    pub fn with_clock(
        services: Vec<Arc<dyn RouterUnit>>,
        config: RouterConfig,
        clock: Option<Arc<dyn Fn() -> f64 + Send + Sync>>,
    ) -> Result<Arc<Self>, String> {
        let clock: Arc<dyn Fn() -> f64 + Send + Sync> = match clock {
            Some(clock) => clock,
            None => Arc::new(wall_clock),
        };
        let cache = if config.cache_mib != 0 {
            Some(ModelCache::new(config.cache_mib)?)
        } else {
            None
        };
        let created = clock();
        let state = RouterState::new(services, &config, created);
        // `new_cyclic` hands the weak self-reference over before the `Arc` is finished; the
        // worker upgrades it to an owned `Arc` when it starts (Python's `_start_worker`).
        Ok(Arc::new_cyclic(|weak| Self {
            state: Mutex::new(state),
            cv: Condvar::new(),
            wake: watch::channel(0).0,
            clock,
            park: Mutex::new(Park { cache }),
            registry: Mutex::new(None),
            seams: Mutex::new(RouterSeams {
                ram_reader: Arc::new(|| crate::service_sleep::available_ram_mib().map(|mib| mib as i64)),
                register_wait_s: REGISTER_WAIT_S,
            }),
            self_ref: weak.clone(),
            worker: Mutex::new(None),
            worker_enabled: AtomicBool::new(true),
            telemetry: Mutex::new(None),
        }))
    }

    /// Attach the start-up registry (Python's constructor `registry`). `models` and
    /// `starting_frame` read it; without one the router lists its services as they are.
    pub fn attach_registry(&self, registry: Arc<Registry>) {
        *self.registry.lock().unwrap() = Some(registry);
    }

    /// The model cache of a router whose models came after its start (Python's `set_cache`).
    pub fn set_cache(&self, cache_mib: i64, ram_floor_mib: i64) -> Result<(), String> {
        let cache = if cache_mib != 0 {
            Some(ModelCache::new(cache_mib)?)
        } else {
            None
        };
        *self.park.lock().unwrap() = Park { cache };
        self.state.lock().unwrap().ram_floor_mib = ram_floor_mib;
        Ok(())
    }

    /// Whether this router carries a model cache (Python's `router.cache is not None`). The park
    /// guard (`start_guard`) only runs when one exists; the constructor's `cache_mib` and
    /// [`Self::set_cache`] are what create it.
    pub fn has_cache(&self) -> bool {
        self.park.lock().unwrap().cache.is_some()
    }

    /// The first model, shown while none is loaded; ServerStarting before one is registered
    /// (Python's `front`).
    pub fn front(&self) -> Result<Arc<dyn RouterUnit>, ServerFailure> {
        self.state
            .lock()
            .unwrap()
            .front
            .clone()
            .ok_or_else(|| ServerFailure::ServerStarting(self.starting_text()))
    }

    /// Whether more than one model is configured, services or slots alike (Python's `multi`).
    pub fn multi(&self) -> bool {
        let services = self.state.lock().unwrap().services.len();
        let slots = self
            .registry
            .lock()
            .unwrap()
            .as_ref()
            .map(|registry| registry.slots().len())
            .unwrap_or(0);
        services.max(slots) > 1
    }

    /// Whether models are still registering (Python's `registering`).
    pub fn registering(&self) -> bool {
        self.registry
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|registry| !registry.done())
    }

    /// What the start-up page says while a model is still registering (Python's
    /// `starting_text`).
    pub fn starting_text(&self) -> String {
        let status = self
            .registry
            .lock()
            .unwrap()
            .as_ref()
            .map(|registry| registry.status());
        let (checked, total) = match &status {
            Some(status) => (
                status.get("checked").and_then(Value::as_u64).unwrap_or(0),
                status.get("total").and_then(Value::as_u64).unwrap_or(0),
            ),
            None => (0, 0),
        };
        format!("the server is starting: {checked} of {total} models checked; try again shortly")
    }

    /// Register the model of slot `index`: from now on requests are served by it (Python's
    /// `add_service`). A router without a registry keeps its books only — the slot is the
    /// registry's to mark.
    pub fn add_service(
        &self,
        svc: Arc<dyn RouterUnit>,
        index: usize,
        replicas: Vec<Arc<dyn RouterUnit>>,
    ) {
        let registry = {
            let mut state = self.state.lock().unwrap();
            if !replicas.is_empty() {
                state.pools.insert(unit_key(&svc), replicas.clone());
                for replica in &replicas {
                    state.primary.insert(unit_key(replica), svc.clone());
                }
            }
            let replicas = state.replicas_for(&svc);
            state.engines.extend(replicas);
            state.services.push(svc.clone());
            if state.front.is_none() {
                state.front = Some(svc.clone());
            }
            // Python's `multi` reads the services AFTER the append, so the first registered model
            // of several is not made current.
            let slots = self
                .registry
                .lock()
                .unwrap()
                .as_ref()
                .map(|registry| registry.slots().len())
                .unwrap_or(0);
            let multi = state.services.len().max(slots) > 1;
            if !multi && !state.pools.contains_key(&unit_key(&svc)) {
                state.active.clear();
                state.active.push(svc.clone());
            }
            self.registry.lock().unwrap().clone()
        };
        if let Some(registry) = registry {
            registry.ready(
                index,
                Arc::new(RegisteredUnit {
                    names: svc.served_names(),
                    model: svc.model(),
                }),
            );
        }
    }

    /// Hold a request for `name` until that model is registered, at most `REGISTER_WAIT_S`:
    /// ServerStarting (a 503 with Retry-After) when it is not by then, ModelUnavailable when its
    /// checks failed (Python's `await_model`).
    pub fn await_model(&self, name: &str) -> Result<(), ServerFailure> {
        let registry = self.registry.lock().unwrap().clone();
        let Some(registry) = registry else {
            return Ok(());
        };
        if registry.done() && registry.slot_for(name).is_none() {
            return Ok(());
        }
        let register_wait_s = self.seams.lock().unwrap().register_wait_s;
        let (outcome, index) = registry.wait(name, register_wait_s);
        if outcome == FAILED {
            let slots = registry.slots();
            let slot = index.and_then(|index| slots.get(index));
            let (name, error) = match slot {
                Some(slot) => (slot.name.clone(), slot.error.clone().unwrap_or_else(|| "None".to_string())),
                None => (name.to_string(), "None".to_string()),
            };
            return Err(ServerFailure::ModelUnavailable(format!(
                "{name} did not start: {error}"
            )));
        }
        if outcome == STARTING {
            return Err(ServerFailure::ServerStarting(self.starting_text()));
        }
        Ok(())
    }

    /// The service answering to `name`: a listed name or a model file's name. A request that names
    /// no model goes to the only one configured; with several configured it names nothing and the
    /// request is the caller's 404 (Python's `service_for`).
    pub fn service_for(&self, name: Option<&str>) -> Result<Option<Arc<dyn RouterUnit>>, ServerFailure> {
        match name {
            None => {
                if self.multi() {
                    Ok(None)
                } else {
                    self.front().map(Some)
                }
            }
            Some(name) => {
                let services = self.state.lock().unwrap().services.clone();
                Ok(services
                    .iter()
                    .find(|svc| svc.served_names().iter().any(|served| served == name))
                    .cloned())
            }
        }
    }

    /// Take a turn for a model. Select the generation replica when the turn is granted.
    /// (Python's `join`.)
    pub fn join(&self, svc: &Arc<dyn RouterUnit>, opts: &JoinOpts) -> Arc<Turn> {
        // Python computes the session key before taking the lock; an empty session is none.
        let pooled = self.state.lock().unwrap().pools.contains_key(&unit_key(svc));
        let key = match opts.session.filter(|session| !session.is_empty()) {
            Some(session) if pooled => Some(session_key(session)),
            _ => None,
        };
        let mut turn = Turn::new(
            svc.clone(),
            true,
            opts.generation,
            key,
            opts.prefix,
            opts.forced,
            Some((self.clock)()),
        );
        if let Some(request_id) = opts.request_id {
            // Python assigns after construction; `Arc` has no `DerefMut` in this toolchain, so
            // the unique borrow is taken before the turn reaches the queue or the grant.
            Arc::get_mut(&mut turn)
                .expect("the turn is not shared before it is queued or granted")
                .request_id = Some(request_id.to_string());
        }
        let mut state = self.state.lock().unwrap();
        if state.stopping {
            fail_turn(&turn, ServerFailure::EngineDied("the server is stopping".into()));
        } else if state.paused {
            fail_turn(
                &turn,
                ServerFailure::ServerPaused(
                    "the server is paused; POST /wake to serve requests again".into(),
                ),
            );
        } else if !state.slept.is_empty() || state.sleep_control {
            fail_turn(
                &turn,
                ServerFailure::GpuBusy("GPU control is held; POST /wake before using the model".into()),
            );
        } else if !state.held_back(svc)
            && !state.queue.iter().any(|t| unit_eq(&t.svc, svc))
            && state.has_slot(&turn)
        {
            state.grant(&turn);
        } else if state.max_queue > 0 && state.queue.iter().filter(|t| t.holds).count() >= state.max_queue {
            state.refused.full += 1;
            fail_turn(
                &turn,
                ServerFailure::QueueFull(format!(
                    "{} requests are waiting already (max-queue); try again shortly",
                    state.max_queue
                )),
            );
            println!(
                "{}",
                tagged(
                    "queue",
                    &format!(
                        "full: {} refused, {} waiting (max-queue)",
                        svc.model(),
                        state.max_queue
                    ),
                )
            );
        } else {
            state.queue.push_back(turn.clone());
            self.start_worker();
            self.notify();
        }
        turn
    }

    /// Load `svc` through the queue, with no request behind it. (Python's `preload`.)
    pub fn preload(&self, svc: &Arc<dyn RouterUnit>) -> Result<(), ServerFailure> {
        let mut state = self.state.lock().unwrap();
        if state.paused {
            return Err(ServerFailure::ServerPaused(
                "the server is paused; POST /wake before loading a model".into(),
            ));
        }
        if !state.slept.is_empty() || state.sleep_control {
            return Err(ServerFailure::GpuBusy(
                "GPU control is held; POST /wake before loading a model".into(),
            ));
        }
        state.queue.push_back(Turn::new(svc.clone(), false, false, None, "", false, None));
        self.start_worker();
        self.notify();
        Ok(())
    }

    /// Whether `turn` is granted after up to `timeout` seconds; raises the load's error when it
    /// failed. (Python's `wait`.) The timeout is a wall-clock wait, as Python's condition
    /// variable's is, not the router's clock.
    pub fn wait(&self, turn: &Arc<Turn>, timeout_s: Option<f64>) -> Result<bool, ServerFailure> {
        let mut state = self.state.lock().unwrap();
        let deadline =
            timeout_s.map(|timeout| Instant::now() + Duration::from_secs_f64(timeout.max(0.0)));
        loop {
            if turn.live.lock().unwrap().state != TurnState::Waiting {
                break;
            }
            match deadline {
                None => {
                    state = self.cv.wait(state).unwrap();
                }
                Some(deadline) => {
                    let now = Instant::now();
                    if now >= deadline {
                        break;
                    }
                    let (guard, result) = self.cv.wait_timeout(state, deadline - now).unwrap();
                    state = guard;
                    if result.timed_out() {
                        break;
                    }
                }
            }
        }
        let live = turn.live.lock().unwrap();
        match live.state {
            TurnState::Failed => Err(live
                .error
                .clone()
                .unwrap_or_else(|| ServerFailure::EngineDied("the turn failed".into()))),
            other => Ok(other == TurnState::Granted),
        }
    }

    /// Wakes both kinds of queue waiter at once: the condvar for the synchronous [`wait`] (the
    /// control routes and kobold) and the watch for the async [`wait_async`] (the chat handlers).
    /// Every site that wakes a waiter goes through here, or one kind of waiter sleeps past the
    /// change it needs to see. (Handoff 5.2 option 2.)
    fn notify(&self) {
        self.cv.notify_all();
        // The generation is only a token: `watch` wakes `changed()` on any new value, and the
        // condvar notify above already carries the state. Bumping under a race is harmless — a
        // waiter that missed a wake still sees the granted state, and the `poll_s` beat is the
        // backstop either way.
        self.wake
            .send_modify(|generation| *generation = generation.wrapping_add(1));
    }

    /// The chat handlers' queue wait as an async task (handoff 5.2 option 2): instead of parking a
    /// blocking-pool thread on the condvar, it waits on `wake`, which every grant, leave and
    /// failure bumps, so a granted turn is noticed at once. The `poll_s` beat is a backstop that
    /// also carries the queue-timeout check. A client that disconnects drops this future, and the
    /// handler's turn guard then leaves the queue — there is no flag to set, because a cancelled
    /// task simply stops running.
    pub async fn wait_async(&self, turn: &Arc<Turn>) -> Result<(), ServerFailure> {
        let mut rx = self.wake.subscribe();
        loop {
            // A non-blocking check first: a turn already granted (or failed) returns at once.
            if self.wait(turn, Some(0.0))? {
                return Ok(());
            }
            let poll = Duration::from_secs_f64(
                self.poll_s(turn, crate::handler_routes::TURN_POLL_S).max(0.0),
            );
            tokio::select! {
                changed = rx.changed() => {
                    if changed.is_err() {
                        // The router is gone; nothing will ever wake this waiter again.
                        return Err(ServerFailure::ClientGone(
                            "the server is shutting down".to_string(),
                        ));
                    }
                }
                _ = tokio::time::sleep(poll) => {}
            }
            self.check_timeout(turn)?;
        }
    }

    /// How long a waiting request sleeps before it looks again: `poll_s`, or less when its queue
    /// time ends sooner. (Python's `poll_s`.)
    pub fn poll_s(&self, turn: &Turn, poll_s: f64) -> f64 {
        let queue_timeout = self.state.lock().unwrap().queue_timeout;
        if queue_timeout <= 0.0 {
            return poll_s;
        }
        // Python: `max(0.0, min(poll_s, turn.at + self.queue_timeout - self.clock()))`.
        poll_s.min(turn.at + queue_timeout - (self.clock)()).max(0.0)
    }

    /// QueueTimeout once `turn` has waited `queue_timeout`; it leaves the queue then. A turn
    /// granted meanwhile goes on. (Python's `check_timeout`.)
    pub fn check_timeout(&self, turn: &Arc<Turn>) -> Result<(), ServerFailure> {
        let queue_timeout = self.state.lock().unwrap().queue_timeout;
        if queue_timeout <= 0.0 || (self.clock)() - turn.at < queue_timeout {
            return Ok(());
        }
        {
            let mut state = self.state.lock().unwrap();
            if turn.live.lock().unwrap().state != TurnState::Waiting {
                return Ok(());
            }
            remove_queued_from(&mut state.queue, turn);
            turn.live.lock().unwrap().state = TurnState::Left;
            state.refused.timeout += 1;
            self.notify();
        }
        // Python prints and raises outside the lock.
        let model = turn.svc.model();
        let waited = py_g(queue_timeout);
        println!(
            "{}",
            tagged(
                "queue",
                &format!("timeout: {model} waited {waited} s (queue-timeout), answered 503"),
            )
        );
        Err(ServerFailure::QueueTimeout(format!(
            "the request waited {waited} s for {model} (queue-timeout); try again shortly"
        )))
    }

    /// The request ended, or left while queued. (Python's `leave`.)
    pub fn leave(&self, turn: &Arc<Turn>) {
        let mut state = self.state.lock().unwrap();
        {
            let live = turn.live.lock().unwrap();
            if live.state == TurnState::Granted && turn.holds {
                state.running -= 1;
                *state.busy.entry(unit_key(&turn.svc)).or_insert(0) -= 1;
                if turn.generation {
                    *state.in_flight.entry(unit_key(&live.replica)).or_insert(0) -= 1;
                    if turn.forced {
                        *state.forced_in_flight.entry(unit_key(&turn.svc)).or_insert(0) -= 1;
                    }
                }
            } else if live.state == TurnState::Waiting {
                remove_queued_from(&mut state.queue, turn);
            }
        }
        turn.live.lock().unwrap().state = TurnState::Left;
        self.notify();
    }

    /// Register a running request under its response id (Python's `router.live.open`, which the
    /// handler's `_open_live` calls). The registry sits under the router's state lock here; Python
    /// reaches it as a plain attribute, but `open` is a short insert either way.
    pub fn live_open(
        &self,
        rid: &str,
        session: Option<&str>,
        client_id: Option<&str>,
    ) -> Arc<LiveRequest> {
        self.state.lock().unwrap().live.open(rid, session, client_id)
    }

    /// The request is over: mark it finished and remember its id (Python's `router.live.close`,
    /// which `_end_request` calls).
    pub fn live_close(&self, req: &Arc<LiveRequest>) {
        self.state.lock().unwrap().live.close(req);
    }

    /// Ask a running request to end its thinking and answer (Python's `router.live.answer_now`,
    /// which the handler's `/v1/answer_now` branch calls). The registry sits under the router's
    /// state lock here, as with `live_open`; `answer_now` is a short lookup and a signal either way.
    pub fn live_answer_now(
        &self,
        request_id: Option<&str>,
        session: Option<&str>,
    ) -> Result<Value, AnswerNowRefused> {
        self.state.lock().unwrap().live.answer_now(request_id, session)
    }

    /// Whether the server is stopping (Python's `router.stopping`), which the engine death's restart
    /// hint reads: a death while stopping carries no hint.
    pub fn stopping(&self) -> bool {
        self.state.lock().unwrap().stopping
    }

    /// Whether this service's model is a pool member (Python's `self.svc in router.pools`): the
    /// handler's `_take_turn` sends a pooled model's turn a prompt head for the pool to warm on.
    pub fn is_pooled(&self, svc: &Arc<dyn RouterUnit>) -> bool {
        self.state.lock().unwrap().pools.contains_key(&unit_key(svc))
    }

    /// Shutdown: the waiting requests get an error and no swap starts (Python's `stop`).
    pub fn stop(&self) {
        let (engines, loaded) = {
            let mut state = self.state.lock().unwrap();
            state.stopping = true;
            // Python keeps the loaded models for the close half below.
            let loaded = state.active.clone();
            for turn in &state.queue {
                fail_turn(turn, ServerFailure::EngineDied("the server is stopping".into()));
            }
            state.queue.clear();
            let engines = state.engines.clone();
            self.notify();
            (engines, loaded)
        };
        for engine in &engines {
            engine.stop();
        }
        // Python waits for an ownership transition in flight to end before the teardown.
        {
            let mut state = self.state.lock().unwrap();
            while state.sleep_control {
                state = self.cv.wait(state).unwrap();
            }
        }
        // A sleeping engine is discarded: its VRAM is freed for the exit. Python holds the
        // service's FIFO across the check and the discard; the seam covers that itself.
        for engine in &engines {
            if engine.external_sleep() && engine.asleep() {
                if let Err(cause) = engine.discard() {
                    println!("[server] warning: discarding the sleeping engine failed ({cause})");
                }
            }
        }
        // The loaded models end first; a parked one gets its VRAM back to exit. Python runs this
        // half only with a cache. The cache is keyed by model name (parking.rs), so a parked
        // name resolves to every engine of that name — a pool over-closes its replicas, and
        // `close` is idempotent.
        let has_cache = self.park.lock().unwrap().cache.is_some();
        if has_cache {
            let parked: Vec<String> = self
                .park
                .lock()
                .unwrap()
                .cache
                .as_ref()
                .map(|cache| cache.keys())
                .unwrap_or_default();
            let mut to_close: Vec<Arc<dyn RouterUnit>> = Vec::new();
            {
                let state = self.state.lock().unwrap();
                for svc in &loaded {
                    to_close.extend(state.replicas_for(svc));
                }
                for name in &parked {
                    for engine in state.engines.iter().filter(|unit| unit.model() == *name) {
                        to_close.push(engine.clone());
                    }
                }
            }
            for unit in &to_close {
                if let Err(cause) = unit.close() {
                    println!("[server] warning: ending the model failed ({cause})");
                }
            }
        }
        // Python's `stop_telemetry` lands with the shared settings (p4-handler).
    }

    /// Whether the router is stopping (Python's `stopping`).
    pub fn is_stopping(&self) -> bool {
        self.state.lock().unwrap().stopping
    }

    /// Forget parked models whose engine ended by itself (Python's `prune`). The cache is keyed
    /// by model name (parking.rs), so the engine is asked through the unit of that name among
    /// the router's engines; a name with no unit reads as alive and keeps its books.
    pub fn prune(&self) {
        let mut park = self.park.lock().unwrap();
        self.prune_park(&mut park);
    }

    /// `prune` with the park guard already held (Python's `guard_once` holds its lock across
    /// both).
    fn prune_park(&self, park: &mut Park) {
        let names: Vec<String> = match &park.cache {
            Some(cache) => cache.keys(),
            None => return,
        };
        let Some(cache) = park.cache.as_mut() else {
            return;
        };
        for name in names {
            let alive = {
                let state = self.state.lock().unwrap();
                state
                    .engines
                    .iter()
                    .find(|unit| unit.model() == name)
                    .map(|unit| unit.alive())
                    .unwrap_or(true)
            };
            if !alive {
                if let Some(held) = cache.take(&name) {
                    println!("[server] unparked {name}: its engine ended, {} freed", gib(held));
                }
            }
        }
    }

    /// One look at the RAM: the least recently used parked model is ended when what is available
    /// is under the floor (Python's `guard_once`). Python holds its reentrant lock across the
    /// prune and the eviction; so does this, through one guard.
    pub fn guard_once(&self) {
        let mut park = self.park.lock().unwrap();
        self.prune_park(&mut park);
        let Some(cache) = park.cache.as_mut() else {
            return;
        };
        let available = (self.seams.lock().unwrap().ram_reader)();
        let floor = self.state.lock().unwrap().ram_floor_mib;
        if let Some(key) = cache.short_of_ram(available, floor) {
            let why = format!(
                "RAM: {} MiB available, under the {floor} MiB floor",
                available.unwrap_or(0)
            );
            self.evict_parked(&mut park, &key, &why);
        }
    }

    /// End a parked model: the books first, then its engine (Python's `_evict`). Caller holds the
    /// park guard. Every engine of that name is ended; one that will not end is warned about and
    /// the others still end.
    fn evict_parked(&self, park: &mut Park, key: &str, why: &str) {
        let Some(cache) = park.cache.as_mut() else {
            return;
        };
        let held = cache.take(key).unwrap_or(0);
        let units: Vec<Arc<dyn RouterUnit>> = self.state.lock().unwrap().engines.clone();
        for unit in units.iter().filter(|unit| unit.model() == key) {
            if let Err(cause) = unit.evict() {
                println!("[server] warning: ending parked {key} failed ({cause})");
            }
        }
        let total = cache.total_mib();
        let budget = cache.budget_mib;
        println!(
            "[server] unparked {key}: {why}, {} freed, {} of {} parked",
            gib(held),
            gib(total),
            gib(budget)
        );
    }

    /// Keep the machine's RAM above the floor while models are parked (Python's
    /// `start_guard`): a detached thread sleeps `GUARD_BEAT_S` between looks and stops with the
    /// router.
    pub fn start_guard(self: &Arc<Self>) {
        let this = Arc::clone(self);
        thread::spawn(move || {
            while !this.is_stopping() {
                thread::sleep(Duration::from_secs_f64(GUARD_BEAT_S));
                this.guard_once();
            }
        });
    }

    /// Start every replica of `svc` (Python's `load`). The first replica's failure propagates,
    /// as Python's uncaught engine error does.
    pub fn load(&self, svc: &Arc<dyn RouterUnit>) -> Result<(), ServerFailure> {
        let replicas = self.state.lock().unwrap().replicas_for(svc);
        for replica in replicas {
            replica.load()?;
        }
        Ok(())
    }

    /// The loaded models, least recently used first (Python's `loaded_models`).
    pub fn loaded_models(&self) -> Vec<Arc<dyn RouterUnit>> {
        self.state.lock().unwrap().active.clone()
    }

    /// The most recently used loaded model, or None (Python's `current`).
    pub fn current(&self) -> Option<Arc<dyn RouterUnit>> {
        self.state.lock().unwrap().active.last().cloned()
    }

    /// Set the most recently used loaded model (Python's `current` setter).
    pub fn set_current(&self, svc: Option<Arc<dyn RouterUnit>>) {
        let mut state = self.state.lock().unwrap();
        state.active.clear();
        if let Some(svc) = svc {
            state.active.push(svc);
        }
    }

    /// The model an external owner parked last (the one the status routes show), or None
    /// (Python's `external_sleep`).
    pub fn external_sleep(&self) -> Option<Arc<dyn RouterUnit>> {
        self.state.lock().unwrap().slept.last().cloned()
    }

    /// The cards a model uses (Python's `cards`).
    pub fn cards(&self, svc: &Arc<dyn RouterUnit>) -> BTreeSet<i64> {
        self.state.lock().unwrap().cards_of(svc)
    }

    // ---- the reporting half (Python's `router_status.py` and router.py's report methods) ----

    /// The status routes show a swap target, an externally held model, the current model, or the
    /// first (Python's `shown`).
    pub fn shown(&self) -> Option<Arc<dyn RouterUnit>> {
        let state = self.state.lock().unwrap();
        let target = match &state.swap {
            Some(swap) => Some(swap.svc.clone()),
            None => state.slept.last().cloned().or_else(|| state.active.last().cloned()),
        };
        target.or_else(|| state.front.clone())
    }

    /// Every configured model's service, in registration order — Python's `router.services`, which
    /// handler.py's `/metrics` scrape iterates when no `?model=` names one.
    pub fn services(&self) -> Vec<Arc<dyn RouterUnit>> {
        self.state.lock().unwrap().services.clone()
    }

    /// The start-up registry's status (`{"state", "total", "checked", "failed"}`), None while no
    /// registry is attached. Python's `router.registry.status()`; handler.py's `/v1/status` fold
    /// carries it under "startup".
    pub fn registry_status(&self) -> Option<Value> {
        self.registry
            .lock()
            .unwrap()
            .as_ref()
            .map(|registry| registry.status())
    }

    /// Every configured model, loaded or not (Python's `models`). With a registry the slots that
    /// have not registered yet come from the config alone; a registered slot's row is the
    /// service's own, found among the router's services by its name (the registry keeps the
    /// service behind its narrow `Served` seam; the reporting seam reads the router's own
    /// services, which are the same objects).
    pub fn models(&self) -> Vec<Value> {
        if let Some(registry) = self.registry.lock().unwrap().clone() {
            let slots = registry.slots();
            let (created, services): (i64, Vec<Arc<dyn RouterUnit>>) = {
                let state = self.state.lock().unwrap();
                (state.created as i64, state.services.clone())
            };
            return slots
                .iter()
                .enumerate()
                .map(|(index, slot)| {
                    if slot.state == READY {
                        if let Some(svc) = services.iter().find(|svc| svc.model() == slot.name) {
                            return self.row(svc);
                        }
                    }
                    registry.placeholder(index, created)
                })
                .collect();
        }
        let services = self.state.lock().unwrap().services.clone();
        services.iter().map(|svc| self.row(svc)).collect()
    }

    /// One `/v1/models` row: the model's own entry with its load status, its parked MiB and,
    /// with several models allowed at once, its own run (Python's `_row`).
    fn row(&self, svc: &Arc<dyn RouterUnit>) -> Value {
        let mut model = svc.model_entry();
        let several = {
            let state = self.state.lock().unwrap();
            let svc_key = unit_key(svc);
            if let Some(pool) = state.pools.get(&svc_key) {
                if pool.iter().any(|replica| replica.loading()) {
                    model["status"] = json!({ "value": "loading" });
                } else if pool.iter().any(|replica| replica.loaded()) {
                    model["status"] = json!({ "value": "loaded" });
                }
            }
            state.max_loaded > 1
        };
        // A model whose last load failed reads as failed while it stays unloaded. Python's
        // `if why` is falsy for an empty message, so an empty error leaves the row alone.
        let why = self.state.lock().unwrap().errors.get(&unit_key(svc)).cloned();
        if let Some(why) = why {
            let is_unloaded = model.pointer("/status/value").and_then(Value::as_str) == Some("unloaded");
            if !why.is_empty() && is_unloaded {
                model["status"] = json!({ "value": "failed", "error": why });
            }
        }
        // The parked models' held MiB (Python's `sum(held)` over the replicas the cache holds).
        // The cache is keyed by model name (parking.rs), so a pool's replicas share one entry:
        // the model's parked MiB counts once. Per-replica keying lands with the park flow.
        let replicas = self.state.lock().unwrap().replicas_for(svc);
        let park = self.park.lock().unwrap();
        if let Some(cache) = &park.cache {
            let mut held: i64 = 0;
            let mut any = false;
            let mut counted: BTreeSet<String> = BTreeSet::new();
            for replica in &replicas {
                let key = replica.model();
                if cache.contains(&key) && !counted.contains(&key) {
                    counted.insert(key.clone());
                    held += cache.held_mib(&key).unwrap_or(0);
                    any = true;
                }
            }
            model["parked_mib"] = if any { json!(held) } else { Value::Null };
        }
        if several {
            // Each loaded model's own load: its requests granted and waiting.
            let state = self.state.lock().unwrap();
            model["running"] = json!(state.busy.get(&unit_key(svc)).copied().unwrap_or(0));
            model["queued"] = json!(state.queue.iter().filter(|turn| turn.holds && unit_eq(&turn.svc, svc)).count());
        }
        model
    }

    /// What the page shows before any model is registered (Python's `starting_frame`). Python
    /// requires the registry here; without one there is no start-up report.
    pub fn starting_frame(&self) -> Value {
        let startup = match self.registry.lock().unwrap().clone() {
            Some(registry) => registry.status(),
            None => Value::Null,
        };
        json!({
            "live": { "state": "starting" },
            "engine": {},
            "history": {},
            "requests": [],
            "slots": [],
            "models": self.models(),
            "swap": Value::Null,
            "startup": startup,
            "build": self.build(),
        })
    }

    /// The engine binary's `{"version", "commit"}`, known before any model loads; None when it
    /// could not be read (Python's `build`, reading the shared settings' `build`). The shared
    /// settings default to the first model's; an explicit shared object lands with the handler.
    pub fn build(&self) -> Option<Value> {
        let front = self.state.lock().unwrap().front.clone();
        front.and_then(|svc| svc.build_info())
    }

    /// The model's pool replicas, or the model itself (Python's `replicas_for`, router.py): the
    /// console's `/props` sums their slot totals.
    pub fn replicas_for(&self, svc: &Arc<dyn RouterUnit>) -> Vec<Arc<dyn RouterUnit>> {
        self.state.lock().unwrap().replicas_for(svc)
    }

    /// The swap under way, for `/metrics` and `/health` (Python's `swap_status`). The elapsed
    /// figure reads the wall clock, as Python's does, not the router's injected clock.
    pub fn swap_status(&self) -> Value {
        let state = self.state.lock().unwrap();
        match &state.swap {
            None => Value::Null,
            Some(swap) => json!({
                "from": swap.from,
                "to": swap.svc.model(),
                "phase": swap.phase,
                "elapsed_s": py_round(wall_clock() - swap.since, 1),
                "waiting": state.queue.len(),
            }),
        }
    }

    /// What the status routes add for the settings that change the router (Python's
    /// `extra_fields`).
    pub fn extra_fields(&self) -> Value {
        let mut out = Map::new();
        let state = self.state.lock().unwrap();
        if state.max_loaded > 1 {
            out.insert(
                "loaded_models".to_string(),
                json!(state.active.iter().map(|svc| svc.model()).collect::<Vec<String>>()),
            );
        }
        if state.max_queue != 0 || state.queue_timeout != 0.0 {
            out.insert(
                "queue_limits".to_string(),
                json!({
                    "max": if state.max_queue == 0 { Value::Null } else { json!(state.max_queue) },
                    "timeout_s": if state.queue_timeout == 0.0 { Value::Null } else { json!(state.queue_timeout) },
                    "waiting": state.queue.iter().filter(|turn| turn.holds).count(),
                    "refused": { "full": state.refused.full, "timeout": state.refused.timeout },
                }),
            );
        }
        if state.paused {
            out.insert("paused".to_string(), json!(true));
        }
        Value::Object(out)
    }

    /// The speeds the hardware history records: the shown model's, summed with every other loaded
    /// model's (Python's `telemetry_extra`).
    pub fn telemetry_extra(&self) -> Value {
        let Some(shown) = self.shown() else {
            // Python reads the attribute off `None`; a router with no model has nothing to say.
            return Value::Object(Map::new());
        };
        let mut sample = shown.telemetry_extra();
        let (pool, others) = {
            let state = self.state.lock().unwrap();
            let pool = state.pools.get(&unit_key(&shown)).cloned();
            let others: Vec<Vec<Arc<dyn RouterUnit>>> = if state.active.len() > 1 {
                state
                    .active
                    .iter()
                    .filter(|svc| !unit_eq(svc, &shown))
                    .map(|svc| state.replicas_for(svc))
                    .collect()
            } else {
                Vec::new()
            };
            (pool, others)
        };
        // A pool's own slot rows ride its shown model's figures; the other replicas' join them.
        if let Some(pool) = &pool {
            let slot_list = slot_list_of(&mut sample);
            for replica in pool.iter().skip(1) {
                for row in replica.slot_table_rows() {
                    slot_list.push(row.get("tok_s").cloned().unwrap_or(Value::Null));
                }
            }
        }
        for replicas in others {
            for replica in &replicas {
                let extra = replica.telemetry_extra();
                let current = sample.get("tok_s").and_then(Value::as_f64).unwrap_or(0.0);
                let added = extra.get("tok_s").and_then(Value::as_f64).unwrap_or(0.0);
                sample["tok_s"] = json!(current + added);
                let slot_list = slot_list_of(&mut sample);
                if let Some(extra_slots) = extra.get("slot_tok_s").and_then(Value::as_array) {
                    slot_list.extend(extra_slots.iter().cloned());
                }
            }
        }
        sample
    }

    /// Each replica's first slot number across the pool (Python's `_slot_offsets`).
    fn slot_offsets(&self, svc: &Arc<dyn RouterUnit>) -> Vec<(Arc<dyn RouterUnit>, usize)> {
        let state = self.state.lock().unwrap();
        let mut offsets = Vec::new();
        let mut start = 0usize;
        for replica in state.replicas_for(svc) {
            offsets.push((replica.clone(), start));
            start += state.replica_slots(&replica) as usize;
        }
        offsets
    }

    /// Slot rows numbered across the pool (Python's `_rows_at`).
    fn rows_at(rows: &[Value], offset: usize) -> Vec<Value> {
        rows.iter()
            .map(|row| {
                let mut row = row.clone();
                if let Some(object) = row.as_object_mut() {
                    let id = object.get("id").and_then(Value::as_i64).unwrap_or(0);
                    object.insert("id".to_string(), json!(offset as i64 + id));
                }
                row
            })
            .collect()
    }

    /// The model's slot rows, numbered across its pool (Python's `slot_rows`).
    pub fn slot_rows(&self, svc: &Arc<dyn RouterUnit>) -> Vec<Value> {
        let pooled = {
            let state = self.state.lock().unwrap();
            state.pools.contains_key(&unit_key(svc))
        };
        if !pooled {
            return if svc.loaded() { svc.slot_table_rows() } else { Vec::new() };
        }
        let mut rows = Vec::new();
        for (replica, offset) in self.slot_offsets(svc) {
            if replica.loaded() {
                rows.extend(Self::rows_at(&replica.slot_table_rows(), offset));
            }
        }
        rows
    }

    /// A pool's requests with their slots numbered across the pool, as its slot rows are
    /// (Python's `_pool_slots`).
    fn pool_slots(&self, svc: &Arc<dyn RouterUnit>, reqs: &[Value]) -> Vec<Value> {
        let pooled = {
            let state = self.state.lock().unwrap();
            state.pools.contains_key(&unit_key(svc))
        };
        if !pooled {
            return reqs.to_vec();
        }
        // Each replica's card maps to its first slot number; a card two replicas share reads the
        // later one's, as Python's dict comprehension keeps the last. The key is the gpu index as
        // Python holds it — a replica without one reads as None, not as 0.
        let mut gpu_offset: HashMap<Option<i64>, usize> = HashMap::new();
        for (replica, offset) in self.slot_offsets(svc) {
            gpu_offset.insert(replica.gpu_index(), offset);
        }
        reqs.iter()
            .map(|req| {
                let mut req = req.clone();
                // Python's guard is `req.get("gpu") in gpu_offset and req.get("slot") is not
                // None`: an absent gpu reads as the None key, which is how a replica without a
                // card is mapped (Python's `gpu_offset[req["gpu"]]` would raise on that edge;
                // this remaps it instead).
                let gpu = req.get("gpu").and_then(Value::as_i64);
                let slot = req.get("slot").and_then(Value::as_i64);
                if let Some(offset) = gpu_offset.get(&gpu).copied() {
                    if let Some(slot) = slot {
                        if let Some(object) = req.as_object_mut() {
                            object.insert("slot".to_string(), json!(offset as i64 + slot));
                        }
                    }
                }
                req
            })
            .collect()
    }

    /// A model's recent finished requests, newest first (Python's `_requests_of`).
    fn requests_of(&self, svc: &Arc<dyn RouterUnit>) -> Vec<Value> {
        let mut history = svc.history();
        history.reverse();
        history.truncate(REQUESTS_SHOWN);
        self.pool_slots(svc, &history)
    }

    /// What a model does now: its pool's busiest replica, with the rate of every replica
    /// (Python's `_run_state`).
    fn run_state_of(&self, svc: &Arc<dyn RouterUnit>) -> Value {
        let runs: Vec<Value> = {
            let state = self.state.lock().unwrap();
            state.replicas_for(svc).iter().map(|replica| replica.run_state_report()).collect()
        };
        let mut lead = runs
            .iter()
            .min_by_key(|run| live_order_rank(run.get("state").and_then(Value::as_str).unwrap_or("")))
            .cloned()
            .unwrap_or_else(|| Value::Object(Map::new()));
        let rates: Vec<f64> = runs.iter().filter_map(|run| run.get("tok_s").and_then(Value::as_f64)).collect();
        if let Some(object) = lead.as_object_mut() {
            object.insert(
                "tok_s".to_string(),
                if rates.is_empty() { Value::Null } else { json!(py_round(rates.iter().sum::<f64>(), 1)) },
            );
        }
        lead
    }

    /// The `/metrics` report (Python's `metrics`).
    pub fn metrics(&self, svc: &Arc<dyn RouterUnit>, opts: &MetricsOpts) -> Value {
        let mut m = svc.metrics_report(opts.include_slots);
        let pool = {
            let state = self.state.lock().unwrap();
            state.pools.get(&unit_key(svc)).cloned()
        };
        if let Some(pool) = &pool {
            // The pool's replica reports; the first is the model's own, cloned so the fold below
            // reads the figures it was granted while `m` carries the pool's updates.
            let mut reports = vec![m.clone()];
            for replica in pool.iter().skip(1) {
                reports.push(replica.metrics_report(opts.include_slots));
            }
            let live: Vec<Value> = reports
                .iter()
                .map(|report| report.get("live").cloned().unwrap_or_else(|| Value::Object(Map::new())))
                .collect();
            // Each replica's own figures, for the console's per-replica table.
            let mut replica_rows = Vec::new();
            for (replica, state) in pool.iter().zip(live.iter()) {
                replica_rows.push(json!({
                    "gpu": replica.gpu_index(),
                    "state": state.get("state").cloned().unwrap_or(Value::Null),
                    "queued": state.get("queued").cloned().unwrap_or(Value::Null),
                    "tok_s": state.get("tok_s").cloned().unwrap_or(Value::Null),
                    "load": state.get("load").cloned().unwrap_or(Value::Null),
                    "slots": state.get("slots").cloned().unwrap_or(Value::Null),
                }));
            }
            // A pool shows its busiest replica; the tie goes to the first, as Python's `min` does.
            let lead = live
                .iter()
                .min_by_key(|state| live_order_rank(state.get("state").and_then(Value::as_str).unwrap_or("")))
                .cloned()
                .unwrap_or_else(|| Value::Object(Map::new()));
            let mut total = [0i64; 3]; // total, active, queue_depth
            let mut cells = Vec::new();
            let mut preempted: Vec<i64> = Vec::new();
            let mut queued = 0i64;
            let mut queue: Vec<Value> = Vec::new();
            let mut rates: Vec<f64> = Vec::new();
            for state in &live {
                if let Some(slots) = state.get("slots").and_then(Value::as_object) {
                    total[0] += slots.get("total").and_then(Value::as_i64).unwrap_or(0);
                    total[1] += slots.get("active").and_then(Value::as_i64).unwrap_or(0);
                    total[2] += slots.get("queue_depth").and_then(Value::as_i64).unwrap_or(0);
                }
                cells.push(kv_cell_of(state.get("kv")));
                if let Some(count) = state.get("preempted").and_then(Value::as_i64) {
                    preempted.push(count);
                }
                queued += state.get("queued").and_then(Value::as_i64).unwrap_or(0);
                if let Some(rows) = state.get("queue").and_then(Value::as_array) {
                    queue.extend(rows.iter().cloned());
                }
                if let Some(rate) = state.get("tok_s").and_then(Value::as_f64) {
                    rates.push(rate);
                }
            }
            if let Some(object) = m.as_object_mut() {
                object.insert("replicas".to_string(), Value::Array(replica_rows));
                // The lead's entries go over the model's own live figure.
                if let Some(live_object) = lead.as_object() {
                    if let Some(live) = object.get_mut("live").and_then(|live| live.as_object_mut()) {
                        for (key, value) in live_object {
                            live.insert(key.clone(), value.clone());
                        }
                    }
                }
                if let Some(live) = object.get_mut("live").and_then(|live| live.as_object_mut()) {
                    live.insert(
                        "slots".to_string(),
                        json!({ "total": total[0], "active": total[1], "queue_depth": total[2] }),
                    );
                    let summed = pool_kv(&cells);
                    live.insert(
                        "kv".to_string(),
                        json!({ "used_tokens": summed.used_tokens, "capacity_tokens": summed.capacity_tokens }),
                    );
                    live.insert(
                        "preempted".to_string(),
                        if preempted.is_empty() { Value::Null } else { json!(preempted.iter().sum::<i64>()) },
                    );
                    live.insert("queued".to_string(), json!(queued));
                    live.insert("queue".to_string(), Value::Array(queue));
                    live.insert(
                        "tok_s".to_string(),
                        if rates.is_empty() { Value::Null } else { json!(py_round(rates.iter().sum::<f64>(), 1)) },
                    );
                }
                // The slot rows keep each engine's identity and are numbered across the pool.
                if opts.include_slots {
                    let offsets = self.slot_offsets(svc);
                    let mut rows = Vec::new();
                    for (report, (_, offset)) in reports.iter().zip(offsets.iter()) {
                        let snapshot_rows =
                            report.get("slots").and_then(Value::as_array).cloned().unwrap_or_default();
                        rows.extend(Self::rows_at(&snapshot_rows, *offset));
                    }
                    object.insert("slots".to_string(), Value::Array(rows));
                }
                // The pool's requests number their slots across the pool.
                let requests = object.get("requests").and_then(Value::as_array).cloned().unwrap_or_default();
                object.insert("requests".to_string(), Value::Array(self.pool_slots(svc, &requests)));
                // The model's own engine figures for its Prometheus series.
                if opts.model_queue {
                    if let Some(engine) = object.get_mut("engine").and_then(|engine| engine.as_object_mut()) {
                        for key in ["ram_experts_mib", "resident_budget_requested_bytes"] {
                            let reported: Vec<i64> = reports
                                .iter()
                                .filter_map(|report| report.get("engine"))
                                .filter_map(|engine| engine.get(key))
                                .filter(|value| value.is_i64() && value.as_i64() >= Some(0))
                                .filter_map(Value::as_i64)
                                .collect();
                            if !reported.is_empty() {
                                engine.insert(key.to_string(), json!(reported.iter().sum::<i64>()));
                            }
                        }
                    }
                }
            }
        }
        // The console's combined figure: every loaded model's rate is one figure.
        let several = {
            let state = self.state.lock().unwrap();
            state.max_loaded > 1
        };
        if opts.combined && several {
            let target = svc;
            let (others, active) = {
                let state = self.state.lock().unwrap();
                let others: Vec<Arc<dyn RouterUnit>> = state
                    .active
                    .iter()
                    .filter(|other| !unit_eq(other, &target))
                    .map(|other| state.replicas_for(other))
                    .flatten()
                    .collect();
                (others, state.active.clone())
            };
            let rate: f64 = others
                .iter()
                .map(|replica| replica.telemetry_extra().get("tok_s").and_then(Value::as_f64).unwrap_or(0.0))
                .sum();
            if rate > 0.0 {
                // Another model generates: the figure is the sum, like a pool's.
                if let Some(live) = m.get_mut("live").and_then(|live| live.as_object_mut()) {
                    let current = live.get("tok_s").and_then(Value::as_f64).unwrap_or(0.0);
                    live.insert("tok_s".to_string(), json!(py_round(current + rate, 1)));
                    let state = live.get("state").and_then(Value::as_str).unwrap_or("");
                    if matches!(state, "idle" | "asleep" | "unloaded") {
                        live.insert("state".to_string(), json!("generating"));
                    }
                }
            }
            if active.len() > 1 {
                // The Requests table: each loaded model's own run and requests.
                let mut models = Vec::new();
                let mut loaded_requests: Vec<Value> = Vec::new();
                for loaded in &active {
                    let mut row = Map::new();
                    row.insert("model".to_string(), json!(loaded.model()));
                    if let Some(run) = self.run_state_of(loaded).as_object() {
                        for (key, value) in run {
                            row.insert(key.clone(), value.clone());
                        }
                    }
                    models.push(Value::Object(row));
                    for mut request in self.requests_of(loaded) {
                        if let Some(object) = request.as_object_mut() {
                            object.insert("model".to_string(), json!(loaded.model()));
                        }
                        loaded_requests.push(request);
                    }
                }
                // Newest first; a stable sort keeps equal times in arrival order, as Python's
                // `sorted(..., reverse=True)` does.
                loaded_requests.sort_by(|left, right| {
                    let left = left.get("time").and_then(Value::as_f64).unwrap_or(0.0);
                    let right = right.get("time").and_then(Value::as_f64).unwrap_or(0.0);
                    right.partial_cmp(&left).unwrap_or(Ordering::Equal)
                });
                loaded_requests.truncate(REQUESTS_SHOWN);
                if let Some(object) = m.as_object_mut() {
                    if let Some(live) = object.get_mut("live").and_then(|live| live.as_object_mut()) {
                        live.insert("models".to_string(), Value::Array(models));
                    }
                    object.insert("loaded_requests".to_string(), Value::Array(loaded_requests));
                }
            }
        }
        // The router's own queue: the waiting requests, this model's or all of them.
        let now = (self.clock)();
        let waiting: Vec<Value> = {
            let state = self.state.lock().unwrap();
            state
                .queue
                .iter()
                .filter(|turn| turn.holds && (!opts.model_queue || unit_eq(&turn.svc, svc)))
                .map(|turn| {
                    let mut row = json!({
                        "api": Value::Null,
                        "model": turn.svc.model(),
                        "prompt_tokens": Value::Null,
                        "waited_s": py_round(now - turn.at, 1),
                    });
                    // Python's `if t.request_id` is a truthiness check: an empty id is no id.
                    if let Some(request_id) = &turn.request_id {
                        if !request_id.is_empty() {
                            if let Some(object) = row.as_object_mut() {
                                object.insert("request_id".to_string(), json!(request_id));
                                object.insert("request_state".to_string(), json!("queued"));
                            }
                        }
                    }
                    row
                })
                .collect()
        };
        if let Some(live) = m.get_mut("live").and_then(|live| live.as_object_mut()) {
            let queued = live.get("queued").and_then(Value::as_i64).unwrap_or(0);
            live.insert("queued".to_string(), json!(queued + waiting.len() as i64));
            match live.get_mut("queue") {
                Some(queue_value) if queue_value.is_array() => {
                    if let Some(queue) = queue_value.as_array_mut() {
                        queue.extend(waiting);
                    }
                }
                _ => {
                    live.insert("queue".to_string(), Value::Array(waiting));
                }
            }
        }
        let mut out = m.as_object().cloned().unwrap_or_default();
        out.insert("models".to_string(), Value::Array(self.models()));
        out.insert("swap".to_string(), self.swap_status());
        if let Some(registry) = self.registry.lock().unwrap().clone() {
            out.insert("startup".to_string(), registry.status());
        }
        for (key, value) in self.extra_fields().as_object().cloned().unwrap_or_default() {
            out.insert(key, value);
        }
        out.insert("build".to_string(), self.build().unwrap_or(Value::Null));
        Value::Object(out)
    }

    /// The model's Prometheus snapshot, summing engine-scoped counters across pooled replicas
    /// (Python's `prom_snapshot`).
    pub fn prom_snapshot(&self, svc: &Arc<dyn RouterUnit>) -> Value {
        let mut snap = svc.prom_report();
        let pool = {
            let state = self.state.lock().unwrap();
            state.pools.get(&unit_key(svc)).cloned()
        };
        let Some(pool) = pool else {
            return snap;
        };
        let mut snaps = vec![snap.clone()];
        for replica in pool.iter().skip(1) {
            snaps.push(replica.prom_report());
        }
        // The expert lookups: a dict per replica that states one, summed by key.
        let lookups: Vec<&Value> = snaps
            .iter()
            .filter_map(|snap| snap.get("expert_lookups"))
            .filter(|value| value.is_object())
            .collect();
        if !lookups.is_empty() {
            let mut summed = Map::new();
            for key in ["vram", "peer", "ram", "ssd"] {
                let total: i64 = lookups
                    .iter()
                    .map(|lookup| lookup.get(key).and_then(Value::as_i64).unwrap_or(0))
                    .sum();
                summed.insert(key.to_string(), json!(total));
            }
            snap["expert_lookups"] = Value::Object(summed);
        }
        // The accepted positions: a `[count, tokens]` pair list per replica, summed column-wise.
        let accepted: Vec<&Vec<Value>> = snaps
            .iter()
            .filter_map(|snap| snap.get("accept_pos"))
            .filter_map(Value::as_array)
            .filter(|rows| !rows.is_empty())
            .collect();
        if !accepted.is_empty() {
            let width = accepted.iter().map(|rows| rows.len()).max().unwrap_or(0);
            let mut totals = Vec::new();
            for column in 0..width {
                let present: Vec<&&Vec<Value>> =
                    accepted.iter().filter(|rows| column < rows.len()).collect();
                let counts: i64 = present
                    .iter()
                    .map(|rows| rows[column].get(0).and_then(Value::as_i64).unwrap_or(0))
                    .sum();
                let tokens: i64 = present
                    .iter()
                    .map(|rows| rows[column].get(1).and_then(Value::as_i64).unwrap_or(0))
                    .sum();
                totals.push(json!([counts, tokens]));
            }
            snap["accept_pos"] = Value::Array(totals);
        }
        // The preemptions and the conversation totals: counted and timed, summed.
        let preemptions: Vec<&Value> = snaps
            .iter()
            .filter_map(|snap| snap.get("preemptions"))
            .filter(|value| value.is_object())
            .collect();
        if !preemptions.is_empty() {
            let count: i64 = preemptions
                .iter()
                .map(|entry| entry.get("count").and_then(Value::as_i64).unwrap_or(0))
                .sum();
            let seconds: f64 = preemptions
                .iter()
                .map(|entry| entry.get("seconds").and_then(Value::as_f64).unwrap_or(0.0))
                .sum();
            snap["preemptions"] = json!({ "count": count, "seconds": seconds });
        }
        let conversations: Vec<&Value> = snaps
            .iter()
            .filter_map(|snap| snap.get("conversation_totals"))
            .filter(|value| value.is_object())
            .collect();
        if !conversations.is_empty() {
            let restores: i64 = conversations
                .iter()
                .map(|entry| entry.get("restores").and_then(Value::as_i64).unwrap_or(0))
                .sum();
            let restored_tokens: i64 = conversations
                .iter()
                .map(|entry| entry.get("restored_tokens").and_then(Value::as_i64).unwrap_or(0))
                .sum();
            let restored_ms: f64 = conversations
                .iter()
                .map(|entry| entry.get("restored_ms").and_then(Value::as_f64).unwrap_or(0.0))
                .sum();
            snap["conversation_totals"] =
                json!({ "restores": restores, "restored_tokens": restored_tokens, "restored_ms": restored_ms });
        }
        snap
    }

    /// `note_peaks` in `serve/prometheus.py`: raise every model's high-water marks to its figures
    /// now, counted as `prom_entries` counts them (a pool's replicas summed, the router's turns
    /// waiting for the model added); the telemetry sampler's tick, once a second.
    pub fn note_peaks(&self) {
        let services: Vec<Arc<dyn RouterUnit>> = self.state.lock().unwrap().services.clone();
        for svc in services {
            let replicas: Vec<Arc<dyn RouterUnit>> = self.state.lock().unwrap().replicas_for(&svc);
            // The engine figures are read without the router's lock, as Python reads them outside
            // its condition; only the router's own turns are counted under it.
            let stats: Vec<SlotStats> = replicas.iter().map(|r| r.slot_stats()).collect();
            let cells: Vec<KvCell> = replicas.iter().map(|r| r.kv_cells()).collect();
            let running: i64 = stats.iter().map(|s| s.active).sum();
            let engine_waiting: i64 = stats.iter().map(|s| s.queue_depth).sum();
            let kv_used: i64 = cells.iter().map(|k| k.used_tokens).sum();
            let turns = self
                .state
                .lock()
                .unwrap()
                .queue
                .iter()
                .filter(|turn| turn.holds && unit_eq(&turn.svc, &svc))
                .count() as i64;
            self.state.lock().unwrap().peaks.note(
                &svc.model(),
                &[
                    ("running", Some(running)),
                    ("waiting", Some(engine_waiting + turns)),
                    ("kv_used_tokens", Some(kv_used)),
                ],
            );
        }
    }

    /// `prom_entries` in `serve/prometheus.py`: what GET /metrics renders for `svcs`: each model's
    /// figures (its high-water marks raised to them first) and its counters.
    pub fn prom_entries(&self, svcs: &[Arc<dyn RouterUnit>]) -> Vec<(Value, Value)> {
        let mut entries = Vec::with_capacity(svcs.len());
        for svc in svcs {
            let mut m = self.metrics(svc, &MetricsOpts { model_queue: true, ..MetricsOpts::default() });
            let live = m.get("live").cloned().unwrap_or(Value::Null);
            // Python's `or 0`: an absent or null figure reads zero; a missing KV cell stays None.
            let active = live
                .get("slots")
                .and_then(|slots| slots.get("active"))
                .and_then(Value::as_i64)
                .unwrap_or(0);
            let queued = live.get("queued").and_then(Value::as_i64).unwrap_or(0);
            let used = live
                .get("kv")
                .and_then(|kv| kv.get("used_tokens"))
                .and_then(Value::as_i64);
            let marks = self.state.lock().unwrap().peaks.note(
                &svc.model(),
                &[("running", Some(active)), ("waiting", Some(queued)), ("kv_used_tokens", used)],
            );
            let mut peaks = Map::new();
            for (key, value) in marks {
                peaks.insert(key, Value::from(value));
            }
            if let Some(object) = m.as_object_mut() {
                object.insert("peaks".to_string(), Value::Object(peaks));
            }
            entries.push((m, self.prom_snapshot(svc)));
        }
        entries
    }

    /// The model's high-water marks as they stand (Python reads them through `prom_entries`'
    /// `m["peaks"]`; the tests read them here).
    pub fn peak_marks(&self, model: &str) -> Vec<(String, i64)> {
        self.state.lock().unwrap().peaks.marks_of(model).into_iter().collect()
    }

    /// The running hardware sampler (Python's `shared.telemetry`), when one has been started.
    pub fn telemetry(&self) -> Option<Arc<Telemetry>> {
        self.telemetry.lock().unwrap().clone()
    }

    /// `start_telemetry` in `serve/router.py`: one hardware sampler over the cards of every model;
    /// the speeds are the shown model's. Python stores the sampler on `shared` and mirrors it onto
    /// every engine; the Rust slice keeps it on the router itself — the engines' status body reads
    /// it through this seam once the Service port lands. The sampler's `extra` and `tick` closures
    /// hold a weak router handle, so dropping the router ends them without a cycle.
    pub fn start_telemetry(self: &Arc<Self>) {
        let needs_one = match self.telemetry.lock().unwrap().as_ref() {
            None => true,
            Some(sampler) => sampler.stopped(),
        };
        if !needs_one {
            return;
        }
        let services: Vec<Arc<dyn RouterUnit>> = self.state.lock().unwrap().services.clone();
        // list(dict.fromkeys(i for svc in self.engines for i in (getattr(svc, "gpu_indices", None) or [0])))
        let mut cards: Vec<u32> = Vec::new();
        for svc in &services {
            for index in svc.gpu_indices().unwrap_or_else(|| vec![0]) {
                let index = index as u32;
                if !cards.contains(&index) {
                    cards.push(index);
                }
            }
        }
        let weak = Arc::downgrade(self);
        let tick_ref = Arc::downgrade(self);
        let extra: Arc<dyn Fn() -> Map<String, Value> + Send + Sync> = Arc::new(move || {
            weak
                .upgrade()
                .map(|router| router.telemetry_extra().as_object().cloned().unwrap_or_default())
                .unwrap_or_default()
        });
        let tick: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
            if let Some(router) = tick_ref.upgrade() {
                router.note_peaks();
            }
        });
        *self.telemetry.lock().unwrap() =
            Some(Arc::new(Telemetry::start(Some(cards), Some(extra), Some(tick))));
        // Python's `for svc in [*self.engines, self.shared]: svc.telemetry = sampler`
        // (`serve/router.py:688`): the sampler rides on every unit so their `metrics` and
        // `v1_status` reports read the machine block off it. Stopping does not un-mirror it —
        // Python leaves the sampler on the service, and a stopped sampler still states its last
        // reading.
        let sampler = self.telemetry.lock().unwrap().clone();
        if let Some(sampler) = sampler {
            let units: Vec<Arc<dyn RouterUnit>> = {
                let state = self.state.lock().unwrap();
                state.engines.iter().chain(state.services.iter()).cloned().collect()
            };
            for unit in &units {
                unit.set_telemetry(Some(sampler.clone()));
            }
        }
    }

    /// `stop_telemetry` in `serve/router.py`: stop the hardware sampler when one is running.
    pub fn stop_telemetry(&self) {
        let sampler = self.telemetry.lock().unwrap().clone();
        if let Some(sampler) = sampler {
            sampler.stop();
        }
    }

    /// A test seam: whether `join`/`preload` actually start the swap worker. The tests drive
    /// `next_swap`/`grant_batch` by hand (the `complete_load` helper) and switch it off; the
    /// worker's own tests switch it back on. Production leaves it on.
    pub fn set_worker_enabled(&self, enabled: bool) {
        self.worker_enabled
            .store(enabled, std::sync::atomic::Ordering::Relaxed);
    }

    /// A test seam: the machine's available RAM reader (Python's tests mock
    /// `serve.router.available_ram_mib`). `Arc::get_mut` will not serve: the router carries the
    /// worker's weak self-reference, and this toolchain's `get_mut` wants no outstanding weak.
    pub fn set_ram_reader(&self, reader: Arc<dyn Fn() -> Option<i64> + Send + Sync>) {
        self.seams.lock().unwrap().ram_reader = reader;
    }

    /// A test seam: how long a request waits for its model's registration (Python's
    /// `REGISTER_WAIT_S`, which the start-up tests patch).
    pub fn set_register_wait_s(&self, seconds: f64) {
        self.seams.lock().unwrap().register_wait_s = seconds;
    }

    /// Python's `_start_worker`: the router thread that runs the swap driver. It starts once,
    /// holds an owned `Arc` of the router (Python's daemon thread holds the router itself), and
    /// ends with `stopping`.
    fn start_worker(&self) {
        if !self.worker_enabled.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        let Some(this) = self.self_ref.upgrade() else {
            return;
        };
        let mut worker = self.worker.lock().unwrap();
        if worker.is_some() {
            return;
        }
        *worker = Some(thread::spawn(move || run_worker(&this)));
    }

    // ---- the swap worker (Python's `_swap`, `_park`) ----

    /// Whether the RAM budget admits loading every replica of `new` at once (Python's
    /// `parallel_loads_admitted`). The replicas are read through a [`PoolUnitView`]; the decision
    /// is the pool-load machinery's, while the load itself stays the router's so a failure keeps
    /// its [`ServerFailure`] kind for the API's status mapping.
    fn parallel_admitted(&self, new: &Arc<dyn RouterUnit>, replicas: &[Arc<dyn RouterUnit>]) -> bool {
        let new_view = view_of(new);
        let views: Vec<PoolUnitView> = replicas.iter().map(view_of).collect();
        let refs: Vec<&(dyn PoolReplica + Send + Sync)> =
            views.iter().map(|view| view as &(dyn PoolReplica + Send + Sync)).collect();
        parallel_loads_admitted(&new_view as &(dyn PoolReplica + Send + Sync), &refs)
    }

    /// End `victims` and `more` (park them, with a cache), start `new` (wake it, when parked); the
    /// failure, or None. (Python's `_swap`.) Runs with no lock held.
    fn swap(
        &self,
        victims: &[Arc<dyn RouterUnit>],
        new: &Arc<dyn RouterUnit>,
        waiting: usize,
    ) -> Option<ServerFailure> {
        let started = wall_clock();
        let replicas = self.state.lock().unwrap().replicas_for(new);
        // Take the new model's parked replicas from the cache (Python's `parked`). The cache is
        // keyed by model name, so a pool's replicas share one entry and take it once.
        let mut parked: Vec<(Arc<dyn RouterUnit>, i64)> = Vec::new();
        {
            let mut park = self.park.lock().unwrap();
            self.prune_park(&mut park);
            if let Some(cache) = park.cache.as_mut() {
                let mut taken: BTreeSet<String> = BTreeSet::new();
                for replica in &replicas {
                    let name = replica.model();
                    if cache.contains(&name) && !taken.contains(&name) {
                        taken.insert(name.clone());
                        if let Some(mib) = cache.take(&name) {
                            parked.push((replica.clone(), mib));
                        }
                    }
                }
            }
        }
        for replica in &replicas {
            let kind = if parked.iter().any(|(r, _)| unit_eq(r, replica)) {
                "wake"
            } else {
                "weights"
            };
            replica.set_load_kind(kind);
            replica.set_loading(true);
            replica.clear_load_status();
        }
        let (loaded, failure) = self.swap_body(victims, new, waiting, &replicas, &parked);
        // Python's `except` half: fail the waiting batch and leave the other models servable.
        if let Some(error) = &failure {
            if !error.shown() {
                println!("[server] error: {} did not load: {}", new.model(), error.message());
            }
            if !parked.is_empty() {
                let mut park = self.park.lock().unwrap();
                if let Some(cache) = park.cache.as_mut() {
                    for (replica, mib) in &parked {
                        if replica.asleep() {
                            // Python's `replica.held_mib() or mib`: a zero or unreadable figure
                            // falls back to the estimate taken from the cache.
                            let held = match replica.held_mib() {
                                Some(held) if held != 0 => held,
                                _ => *mib,
                            };
                            cache.add(&replica.model(), held);
                        }
                    }
                }
            }
            for replica in &loaded {
                if let Err(cleanup) = replica.swap_out() {
                    println!(
                        "[server] warning: ending {} replica failed ({})",
                        new.model(),
                        cleanup.message()
                    );
                    // A replica that will not end stays loaded: its model serves again.
                    let mut state = self.state.lock().unwrap();
                    if !state.active.iter().any(|s| unit_eq(s, new)) {
                        state.active.push(new.clone());
                    }
                }
            }
        }
        // Python's `finally` half.
        for replica in &replicas {
            replica.set_loading(false);
        }
        if let Some(error) = failure {
            return Some(error);
        }
        let woke = parked.len() == replicas.len();
        println!(
            "[server] swap: {} {} in {:.1} s",
            new.model(),
            if woke { "woke" } else { "ready" },
            wall_clock() - started
        );
        None
    }

    /// The `try` half of [`Router::swap`]: end the victims, then start `new`. Returns the replicas
    /// that entered (for the rollback) and the failure, if any.
    fn swap_body(
        &self,
        victims: &[Arc<dyn RouterUnit>],
        new: &Arc<dyn RouterUnit>,
        waiting: usize,
        replicas: &[Arc<dyn RouterUnit>],
        parked: &[(Arc<dyn RouterUnit>, i64)],
    ) -> (Vec<Arc<dyn RouterUnit>>, Option<ServerFailure>) {
        let mut loaded: Vec<Arc<dyn RouterUnit>> = Vec::new();
        let old = victims
            .iter()
            .map(|v| v.model())
            .collect::<Vec<String>>()
            .join(", ");
        if victims.is_empty() {
            println!("[server] loading {} ({waiting} waiting)", new.model());
        } else {
            println!("[server] swap {old} -> {} ({waiting} waiting)", new.model());
        }
        if !victims.is_empty() {
            for victim in victims {
                let victim_replicas = self.state.lock().unwrap().replicas_for(victim);
                for replica in victim_replicas {
                    let has_cache = self.park.lock().unwrap().cache.is_some();
                    if has_cache {
                        // With a cache a loaded victim is parked, not ended; an unloaded one is
                        // already ended and left alone.
                        if replica.loaded() {
                            if let Err(cause) = self.park_replica(&replica) {
                                return (loaded, Some(cause));
                            }
                        }
                    } else if let Err(cause) = replica.swap_out() {
                        // At QUIT the engine spills its conversations to disk.
                        return (loaded, Some(cause));
                    }
                }
            }
            {
                let mut state = self.state.lock().unwrap();
                for victim in victims {
                    if let Some(index) = state.active.iter().position(|s| unit_eq(s, victim)) {
                        state.active.remove(index);
                    }
                }
                if let Some(swap) = state.swap.as_mut() {
                    swap.phase = "loading".to_string();
                }
            }
        }
        if parked.is_empty() && self.parallel_admitted(new, replicas) {
            let (parallel_loaded, err) = load_units_parallel(replicas);
            loaded.extend(parallel_loaded);
            if let Some(err) = err {
                return (loaded, Some(err));
            }
        } else {
            for replica in replicas {
                if let Err(cause) = replica.load() {
                    return (loaded, Some(cause));
                }
                loaded.push(replica.clone());
                replica.set_loading(false);
            }
        }
        (loaded, None)
    }

    /// Leave `replica` asleep in RAM if its state fits the cache and the RAM; else end it, saying
    /// why (Python's `_park`). Takes the park guard for the books.
    fn park_replica(&self, replica: &Arc<dyn RouterUnit>) -> Result<(), ServerFailure> {
        let floor = self.state.lock().unwrap().ram_floor_mib;
        let budget_mib = self
            .park
            .lock()
            .unwrap()
            .cache
            .as_ref()
            .map(|cache| cache.budget_mib)
            .unwrap_or(0);
        let mut why: Vec<String> = Vec::new();
        let out = {
            let mut fits = || -> Option<String> {
                let mut reason = replica.park_refusal(floor);
                if reason.is_none() {
                    match replica.park_need_mib() {
                        None => reason = Some("its RAM use cannot be read".to_string()),
                        Some(need) if need > budget_mib => {
                            reason = Some(format!(
                                "it holds {}, over the {} budget",
                                gib(need),
                                gib(budget_mib)
                            ));
                        }
                        _ => {}
                    }
                }
                if let Some(reason) = &reason {
                    why.push(reason.clone());
                }
                reason
            };
            let deadline = wall_clock() + PARK_BUSY_WAIT_S;
            loop {
                let answer = match replica.park(&mut fits) {
                    Ok(answer) => answer,
                    Err(cause) => return Err(cause),
                };
                if answer != "busy" || wall_clock() >= deadline {
                    break answer;
                }
                thread::sleep(Duration::from_millis(100));
            }
        };
        // Python's `park_lock` section: the books, then the eviction, then the cache.
        let mut park = self.park.lock().unwrap();
        let mut held = if out == "asleep" { replica.held_mib() } else { None };
        if let Some(held_mib) = held {
            let over = park
                .cache
                .as_ref()
                .expect("a model cache")
                .eviction_for(held_mib);
            match over {
                None => {
                    why.push(format!(
                        "it holds {}, over the {} budget",
                        gib(held_mib),
                        gib(budget_mib)
                    ));
                    held = None;
                }
                Some(over) => {
                    for other in &over {
                        self.evict_parked(
                            &mut park,
                            other,
                            &format!(
                                "the budget needs {} for {}",
                                gib(held_mib),
                                replica.model()
                            ),
                        );
                    }
                }
            }
        }
        if held.is_none() {
            let reason = why.first().cloned().unwrap_or_else(|| out.clone());
            println!("[server] not parked: {}: {}, ended", replica.model(), reason);
            return replica.swap_out();
        }
        let held = held.unwrap();
        {
            let cache = park.cache.as_mut().expect("a model cache");
            cache.add(&replica.model(), held);
        }
        let total = park.cache.as_ref().expect("a model cache").total_mib();
        println!(
            "[server] parked {}: {} in RAM, {} of {} parked",
            replica.model(),
            gib(held),
            gib(total),
            gib(budget_mib)
        );
        let over = park.cache.as_ref().expect("a model cache").over_budget();
        for other in &over {
            self.evict_parked(&mut park, other, "over the budget");
        }
        Ok(())
    }

    // ---- the operational lifecycle (Python's `vram`, `_vram_of`, `trim`, `trace`, `clear_cache`) ----

    /// The reserve is the machine's, so every engine outside the swap's set carries it for its
    /// next load; the answer is the shown model's, and with several loaded `models` has each
    /// one's (Python's `vram`).
    pub fn vram(&self, reserve_mib: Option<i64>) -> Result<Value, ControlFailure> {
        let Some(active) = self.shown() else {
            // Python reads `.vram` off `None` (an AttributeError, a 500); a router with no model
            // has nothing to resize.
            return Err(ControlFailure::Refused("no model is shown".to_string()));
        };
        // The shown model's and the other loaded models' replicas; every engine outside that set
        // carries the reserve. Python's `svc not in replicas` compares Services by identity.
        let (others, replicas, engines) = {
            let state = self.state.lock().unwrap();
            let others: Vec<Arc<dyn RouterUnit>> = if state.active.len() > 1 {
                state.active.iter().filter(|s| !unit_eq(s, &active)).cloned().collect()
            } else {
                Vec::new()
            };
            let mut replicas = state.replicas_for(&active);
            for svc in &others {
                replicas.extend(state.replicas_for(svc));
            }
            (others, replicas, state.engines.clone())
        };
        for engine in &engines {
            if !replicas.iter().any(|replica| unit_eq(replica, engine)) {
                engine.set_vram_reserve(reserve_mib);
            }
        }
        let result = self.vram_of(&active, reserve_mib)?;
        if others.is_empty() {
            return Ok(result);
        }
        let mut rows = vec![with_model(&active.model(), &result)];
        for svc in &others {
            match self.vram_of(svc, reserve_mib) {
                Ok(figures) => rows.push(with_model(&svc.model(), &figures)),
                // The shown model's answer stands; this one says why it did not apply. Python
                // catches `(ValueError, EngineDied)`; a timeout is not caught here and rides out.
                Err(error) if error.is_refused_or_death() => rows.push(json!({
                    "model": svc.model(),
                    "status": "error",
                    "error": error.message(),
                })),
                Err(error) => return Err(error),
            }
        }
        let mut out = Map::new();
        insert_figures(&mut out, &result);
        out.insert("models".to_string(), Value::Array(rows));
        Ok(Value::Object(out))
    }

    /// The shown model's VRAM figures, with its pool's replicas' when it is one: each replica's
    /// row carries its card, the primary's own row reusing the primary's answer (Python's
    /// `_vram_of`).
    fn vram_of(&self, svc: &Arc<dyn RouterUnit>, reserve_mib: Option<i64>) -> Result<Value, ControlFailure> {
        let result = svc.vram(reserve_mib)?;
        let pool = {
            let state = self.state.lock().unwrap();
            state.pools.get(&unit_key(svc)).cloned()
        };
        let Some(pool) = pool else {
            return Ok(result);
        };
        let mut rows = Vec::new();
        for replica in &pool {
            // The primary's own row reuses its answer; the siblings each answer for themselves,
            // and one that refuses ends the call as Python's uncaught `r.vram(...)` does.
            let figures = if unit_eq(replica, svc) {
                result.clone()
            } else {
                replica.vram(reserve_mib)?
            };
            let mut row = Map::new();
            row.insert("gpu".to_string(), json!(replica.gpu_index()));
            insert_figures(&mut row, &figures);
            rows.push(Value::Object(row));
        }
        let mut out = Map::new();
        insert_figures(&mut out, &result);
        out.insert("replicas".to_string(), Value::Array(rows));
        Ok(Value::Object(out))
    }

    /// Every loaded model's engine trims; the reply is the shown model's (Python's `trim`).
    pub fn trim(&self) -> Result<Value, ControlFailure> {
        let Some(active) = self.shown() else {
            // Python reads `.trim` off `None`; a router with no model has nothing to trim.
            return Err(ControlFailure::Refused("no model is shown".to_string()));
        };
        let engines = { self.state.lock().unwrap().engines.clone() };
        for engine in &engines {
            if !unit_eq(engine, &active) && engine.loaded() {
                // A model that will not trim must not stop the shown model's answer; Python
                // catches `(ValueError, EngineDied)`. A timeout is not caught and rides out.
                if let Err(error) = engine.trim() {
                    if !error.is_refused_or_death() {
                        return Err(error);
                    }
                }
            }
        }
        active.trim()
    }

    /// The shown model's flight recorder dump (Python's `trace`).
    pub fn trace(&self) -> Result<Value, ControlFailure> {
        let Some(shown) = self.shown() else {
            // Python reads `.trace` off `None`; a router with no model has nothing to dump.
            return Err(ControlFailure::Refused("no model is shown".to_string()));
        };
        shown.trace()
    }

    /// Every loaded model's engine empties its conversation cache. The totals are over the
    /// models that answered; `models` has each one's figures, or the reason it did not answer
    /// (Python's `clear_cache`).
    pub fn clear_cache(&self) -> Result<Value, ControlFailure> {
        let Some(active) = self.shown() else {
            // Python iterates `(None,)` and reads `.clear_cache` off it; a router with no model
            // has nothing to empty.
            return Err(ControlFailure::Refused("no model is shown".to_string()));
        };
        // The replicas to empty, the shown model's first, then the other loaded models'.
        let (others, plan) = {
            let state = self.state.lock().unwrap();
            let others: Vec<Arc<dyn RouterUnit>> = if state.active.len() > 1 {
                state.active.iter().filter(|s| !unit_eq(s, &active)).cloned().collect()
            } else {
                Vec::new()
            };
            let mut plan = state.replicas_for(&active);
            for svc in &others {
                plan.extend(state.replicas_for(svc));
            }
            (others, plan)
        };
        // The totals' keys, in the order Python's dict states them.
        let mut totals: [(&str, i64); 4] =
            [("conversations", 0), ("ram_mib", 0), ("disk_conversations", 0), ("disk_mib", 0)];
        let mut rows = Vec::new();
        for replica in &plan {
            match replica.clear_cache() {
                Ok(got) => {
                    let mut row = Map::new();
                    row.insert("model".to_string(), json!(replica.model()));
                    row.insert("status".to_string(), json!("ok"));
                    insert_figures(&mut row, &got);
                    for slot in &mut totals {
                        slot.1 += figure_or_zero(&got, slot.0);
                    }
                    rows.push(Value::Object(row));
                }
                // Python catches all three families here. The shown model alone: its refusal is
                // the answer (Python's `if r is active and not others: raise`).
                Err(error) => {
                    if unit_eq(replica, &active) && others.is_empty() {
                        return Err(error);
                    }
                    rows.push(json!({
                        "model": replica.model(),
                        "status": "error",
                        "error": error.message(),
                    }));
                }
            }
        }
        let mut out = Map::new();
        out.insert("status".to_string(), json!("ok"));
        for (key, value) in &totals {
            out.insert((*key).to_string(), json!(value));
        }
        out.insert("models".to_string(), Value::Array(rows));
        Ok(Value::Object(out))
    }

    // ---- the ownership controls (Python's `sleep_control`, `pause`, `sleep_model`, `unload`,
    // `_unload_pool`) ----

    /// An external owner takes or returns the GPU between turns, for every loaded model at once;
    /// no swap or request may overlap (Python's `sleep_control`).
    pub fn sleep_control(&self, wake: bool) -> Result<Outcome, ControlFailure> {
        // The registry's slot count is read before the claim: Python reads it lock-free inside
        // the condition variable, and it only changes while models register, never mid-transition.
        let slots = self
            .registry
            .lock()
            .unwrap()
            .as_ref()
            .map(|registry| registry.slots().len())
            .unwrap_or(0);
        // The claim: no swap, unload or request under way, and the models to hand over.
        let (svcs, generation) = {
            let mut state = self.state.lock().unwrap();
            if state.stopping
                || state.swap.is_some()
                || state.unloading.is_some()
                || state.running > 0
                || !state.queue.is_empty()
            {
                return Ok(Outcome::new(
                    "busy",
                    Some("another model is swapping, unloading or serving a request"),
                    Map::new(),
                ));
            }
            let generation = state.pause_generation;
            let multi = state.services.len().max(slots) > 1;
            if (multi || !state.pools.is_empty()) && state.slept.is_empty() && state.active.is_empty() {
                // Nothing is loaded to hand over.
                if wake && state.paused {
                    // A pause unloaded everything; the next request can load its model.
                    state.paused = false;
                    self.notify();
                    return Ok(plain("awake"));
                }
                return Ok(plain("not loaded"));
            }
            let svcs: Vec<Arc<dyn RouterUnit>> = if !state.slept.is_empty() {
                state.slept.clone()
            } else if !state.active.is_empty() {
                state.active.clone()
            } else {
                // Python's `[self.front]`; a router with no model at all has none (see below).
                state.front.iter().cloned().collect()
            };
            state.sleep_control = true;
            state.unloading = svcs.last().cloned();
            (svcs, generation)
        };
        let replicas: Vec<Arc<dyn RouterUnit>> = {
            let state = self.state.lock().unwrap();
            svcs.iter().flat_map(|svc| state.replicas_for(svc)).collect()
        };
        // The device calls, with Python's two finallys: a part held is no hold (the inner one),
        // and the hold book ends either way (the outer one).
        let outcome = if wake {
            let mut result = plain("not loaded");
            let mut raised: Option<ControlFailure> = None;
            for replica in &replicas {
                match replica.wake() {
                    Ok(answer) => {
                        let done = answer.status == "awake";
                        result = answer;
                        if !done {
                            break;
                        }
                    }
                    Err(failure) => {
                        raised = Some(failure);
                        break;
                    }
                }
            }
            match raised {
                Some(failure) => Err(failure),
                None => {
                    let mut state = self.state.lock().unwrap();
                    if result.status == "awake" {
                        for svc in &svcs {
                            // Python's `self.active[svc] = None`: a model that left the loaded
                            // set joins it again, as the most recent one; one still in it keeps
                            // its place.
                            if !state.active.iter().any(|s| unit_eq(s, svc)) {
                                state.active.push(svc.clone());
                            }
                        }
                    }
                    // A failed wake leaves admission paused. A newer pause during the device
                    // call also wins.
                    if state.paused
                        && generation == state.pause_generation
                        && (result.status == "awake" || result.status == "not loaded")
                    {
                        state.paused = false;
                        self.notify();
                        Ok(plain("awake"))
                    } else {
                        Ok(result)
                    }
                }
            }
        } else {
            let mut results: Vec<Outcome> = Vec::new();
            let mut raised: Option<ControlFailure> = None;
            // Python's `result` while the sleep calls run: the initial "not loaded" until the
            // aggregation assigns it. A sleep call that raises leaves that initial value for the
            // part-held check below.
            for replica in &replicas {
                match replica.sleep(true) {
                    Ok(answer) => {
                        let terminal = answer.status == "asleep" || answer.status == "not loaded";
                        results.push(answer);
                        if !terminal {
                            break;
                        }
                    }
                    Err(failure) => {
                        raised = Some(failure);
                        break;
                    }
                }
            }
            // The aggregation (Python's `result = results[-1] if ... else (...)`).
            let aggregated = match results.last() {
                Some(last) if last.status != "asleep" && last.status != "not loaded" => last.clone(),
                Some(_) => {
                    if results.iter().any(|row| row.status == "asleep") {
                        plain("asleep")
                    } else {
                        plain("not loaded")
                    }
                }
                // Python's `results[-1]` on an empty list is an IndexError (a 500); a router
                // with no model has nothing to hold.
                None => plain("not loaded"),
            };
            // The inner finally: a part held is no hold — the others wake on their next request.
            // When a sleep call raised, Python's `result` is still the initial "not loaded".
            let held = if raised.is_some() {
                plain("not loaded")
            } else {
                aggregated.clone()
            };
            if replicas.len() > 1 && held.status != "asleep" {
                for replica in &replicas {
                    replica.set_external_sleep(false);
                }
            }
            match raised {
                // The with-cv block does nothing on this path: sleep never answers "awake", and
                // the paused check needs `wake`.
                Some(failure) => Err(failure),
                None => Ok(aggregated),
            }
        };
        // The outer finally: the hold book ends either way.
        {
            let mut state = self.state.lock().unwrap();
            state.slept = svcs
                .iter()
                .filter(|svc| state.replicas_for(svc).iter().any(|replica| replica.external_sleep()))
                .cloned()
                .collect();
            state.sleep_control = false;
            state.unloading = None;
            self.notify();
        }
        outcome
    }

    /// POST /pause: new requests are refused from now on until POST /wake; `unload` also unloads
    /// every loaded model through the regular unload path, which defers ("busy") while a request
    /// runs or waits (Python's `pause`).
    pub fn pause(&self, unload: bool) -> Result<Outcome, ControlFailure> {
        {
            let mut state = self.state.lock().unwrap();
            state.paused = true;
            state.pause_generation += 1;
            self.notify();
            // Already admitted turns can load a model after the active set is sampled, even when
            // it is empty.
            let defers = !state.queue.is_empty()
                || state.swap.is_some()
                || state.unloading.is_some()
                || state.sleep_control
                || state.busy.values().any(|&count| count > 0);
            if unload && defers {
                return Ok(plain("busy"));
            }
        }
        if !unload {
            return Ok(plain("paused"));
        }
        let mut results: Vec<Outcome> = Vec::new();
        for svc in self.loaded_models() {
            match self.unload(&svc, None) {
                Ok(answer) => results.push(answer),
                // The unload failed: the pause stands, a later one retries it. Python catches
                // `(EngineDied, EngineStuck)`; the EngineDied family rides with them.
                Err(ControlFailure::Engine(failure))
                    if failure.is_engine_death() || matches!(failure, ServerFailure::EngineStuck(_)) =>
                {
                    results.push(plain("busy"));
                }
                // A refusal or a timeout is not caught: it rides out.
                Err(other) => return Err(other),
            }
        }
        if results.iter().any(|row| row.status == "busy") {
            return Ok(plain("busy"));
        }
        if results.iter().any(|row| row.status == "unloaded") {
            return Ok(plain("unloaded"));
        }
        Ok(plain("not loaded"))
    }

    /// One model sleeps as idle-sleep does (its VRAM freed, its next request wakes it) or wakes,
    /// every loaded replica of a pool, while the others serve. It holds the model like an unload:
    /// no swap, unload, load or hold overlaps it (Python's `sleep_model`).
    pub fn sleep_model(&self, svc: &Arc<dyn RouterUnit>, wake: bool) -> Result<Outcome, ControlFailure> {
        let replicas: Vec<Arc<dyn RouterUnit>> = {
            let mut state = self.state.lock().unwrap();
            if state.stopping || !state.slept.is_empty() || state.sleep_control {
                return Ok(Outcome::new(
                    "busy",
                    Some("GPU control is held; POST /wake before using the models"),
                    Map::new(),
                ));
            }
            if state.swap.is_some() || state.unloading.is_some() {
                return Ok(Outcome::new("busy", Some("another model is swapping or unloading"), Map::new()));
            }
            let queued = state.queue.iter().any(|turn| unit_eq(&turn.svc, svc));
            if state.busy.get(&unit_key(svc)).copied().unwrap_or(0) > 0 || queued {
                return Ok(Outcome::new("busy", Some("a request is running or queued"), Map::new()));
            }
            // A parked model wakes through a load, which swaps it in.
            if !state.active.iter().any(|s| unit_eq(s, svc)) {
                return Ok(plain("not loaded"));
            }
            let replicas: Vec<Arc<dyn RouterUnit>> = state
                .replicas_for(svc)
                .into_iter()
                .filter(|replica| replica.loaded())
                .collect();
            if replicas.is_empty() {
                return Ok(plain("not loaded"));
            }
            // Its new requests wait, and no swap starts.
            state.unloading = Some(svc.clone());
            replicas
        };
        let want = if wake { "awake" } else { "asleep" };
        // Python builds the whole list first, then answers the first result that differs from
        // what it wanted; a call that raises ends the list and rides out after the finally.
        let outcome = (|| {
            let mut odd: Option<Outcome> = None;
            for replica in &replicas {
                let answer = if wake { replica.wake()? } else { replica.sleep(false)? };
                if odd.is_none() && answer.status != want {
                    odd = Some(answer);
                }
            }
            Ok(odd.unwrap_or_else(|| plain(want)))
        })();
        {
            let mut state = self.state.lock().unwrap();
            state.unloading = None;
            self.notify();
        }
        outcome
    }

    /// Unload `svc`: evict a parked model without waking it; else stop its engine and drop it
    /// from the loaded (Python's `unload`). `idle_for` is the idle time an unload waits for.
    pub fn unload(&self, svc: &Arc<dyn RouterUnit>, idle_for: Option<f64>) -> Result<Outcome, ControlFailure> {
        let primary = {
            let state = self.state.lock().unwrap();
            state.primary.get(&unit_key(svc)).cloned().unwrap_or_else(|| svc.clone())
        };
        let pooled = {
            let state = self.state.lock().unwrap();
            state.pools.contains_key(&unit_key(&primary))
        };
        if pooled {
            return self.unload_pool(&primary, svc, idle_for);
        }
        if !self.multi() {
            return svc.unload(idle_for);
        }
        if !svc.supports_unload() {
            return Ok(plain("unsupported"));
        }
        let claimed = {
            let mut state = self.state.lock().unwrap();
            if let Some(swap) = &state.swap {
                // Python's precedence: the swap's own model, or a victim that is still loaded.
                let victim = swap.victims.iter().any(|v| unit_eq(v, svc))
                    && state.active.iter().any(|s| unit_eq(s, svc));
                if unit_eq(&swap.svc, svc) || victim {
                    return Ok(plain("busy"));
                }
            }
            let queued = state.queue.iter().any(|turn| unit_eq(&turn.svc, svc));
            if state.unloading.is_some() || queued {
                return Ok(plain("busy"));
            }
            if state.active.iter().any(|s| unit_eq(s, svc)) {
                if state.busy.get(&unit_key(svc)).copied().unwrap_or(0) > 0 {
                    return Ok(plain("busy"));
                }
                state.unloading = Some(svc.clone());
                true
            } else {
                false
            }
        };
        if claimed {
            let outcome = svc.unload(idle_for);
            // The finally: the model leaves the loaded set when the engine did, and the hold ends.
            {
                let mut state = self.state.lock().unwrap();
                if let Ok(answer) = &outcome {
                    if answer.status == "unloaded" || answer.status == "not loaded" {
                        state.active.retain(|s| !unit_eq(s, svc));
                    }
                }
                state.unloading = None;
                self.notify();
            }
            return outcome;
        }
        if self.park.lock().unwrap().cache.is_some() {
            let mut park = self.park.lock().unwrap();
            self.prune_park(&mut park);
            // The cache is keyed by model name (parking.rs), where Python's is keyed by the
            // Service object; a replica of a pooled model shares its model's entry.
            let cached = park
                .cache
                .as_ref()
                .is_some_and(|cache| cache.contains(&svc.model()));
            if cached {
                {
                    let state = self.state.lock().unwrap();
                    let swap_busy =
                        state.swap.as_ref().is_some_and(|swap| unit_eq(&swap.svc, svc));
                    let queued = state.queue.iter().any(|turn| unit_eq(&turn.svc, svc));
                    if swap_busy || queued {
                        return Ok(plain("busy"));
                    }
                }
                if let Some(idle_for) = idle_for {
                    // Python's `svc.last_request_at or svc.started_at`; the clock is the router's
                    // (Python reads `time.time()` here).
                    let last = svc.last_request_at().unwrap_or_else(|| svc.started_at());
                    if (self.clock)() - last < idle_for {
                        return Ok(plain("busy"));
                    }
                }
                let why = match idle_for {
                    None => "unloaded".to_string(),
                    Some(idle_for) => format!("idle {idle_for:.0} s"),
                };
                self.evict_parked(&mut park, &svc.model(), &why);
                return Ok(plain("unloaded"));
            }
        }
        {
            let state = self.state.lock().unwrap();
            let swap_busy = state.swap.as_ref().is_some_and(|swap| unit_eq(&swap.svc, svc));
            let queued = state.queue.iter().any(|turn| unit_eq(&turn.svc, svc));
            if swap_busy || queued {
                return Ok(plain("busy"));
            }
        }
        Ok(plain("not loaded"))
    }

    /// A pool's replicas unload together (or the one named, for an idle unload); parked replicas
    /// are evicted without waking (Python's `_unload_pool`).
    fn unload_pool(
        &self,
        primary: &Arc<dyn RouterUnit>,
        svc: &Arc<dyn RouterUnit>,
        idle_for: Option<f64>,
    ) -> Result<Outcome, ControlFailure> {
        let replicas: Vec<Arc<dyn RouterUnit>> = match idle_for {
            // An idle unload touches the one model, never the others.
            Some(_) => vec![svc.clone()],
            None => {
                let state = self.state.lock().unwrap();
                state.pools.get(&unit_key(primary)).cloned().unwrap_or_default()
            }
        };
        {
            let mut state = self.state.lock().unwrap();
            let primary_active = state.active.iter().any(|s| unit_eq(s, primary));
            let queued = state.queue.iter().any(|turn| unit_eq(&turn.svc, primary));
            if state.swap.is_some()
                || state.unloading.is_some()
                || (primary_active && state.busy.get(&unit_key(primary)).copied().unwrap_or(0) > 0)
                || queued
            {
                return Ok(plain("busy"));
            }
            if idle_for.is_some() && !primary_active {
                return Ok(plain("not loaded"));
            }
            state.unloading = Some(primary.clone());
        }
        let outcome = (|| {
            let mut results: Vec<Outcome> = Vec::new();
            if idle_for.is_none() && self.park.lock().unwrap().cache.is_some() {
                let mut park = self.park.lock().unwrap();
                self.prune_park(&mut park);
                for replica in &replicas {
                    let cached = park
                        .cache
                        .as_ref()
                        .is_some_and(|cache| cache.contains(&replica.model()));
                    if cached {
                        self.evict_parked(&mut park, &replica.model(), "unloaded");
                        results.push(plain("unloaded"));
                    }
                }
            }
            for replica in &replicas {
                results.push(replica.unload(idle_for)?);
            }
            if results.iter().any(|row| row.status == "busy") {
                return Ok(plain("busy"));
            }
            if results.iter().any(|row| row.status == "unloaded") {
                return Ok(plain("unloaded"));
            }
            Ok(plain("not loaded"))
        })();
        {
            let mut state = self.state.lock().unwrap();
            if idle_for.is_none() && replicas.iter().all(|replica| !replica.loaded()) {
                state.active.retain(|s| !unit_eq(s, primary));
            }
            state.unloading = None;
            self.notify();
        }
        outcome
    }
}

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

fn fail_turn(turn: &Arc<Turn>, error: ServerFailure) {
    let mut live = turn.live.lock().unwrap();
    live.state = TurnState::Failed;
    live.error = Some(error);
}

/// Python's `time.time()`.
fn wall_clock() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs_f64())
        .unwrap_or(0.0)
}

/// `Router::remove_queued` for a borrow of the state's queue from outside the state (the
/// `check_timeout`/`leave` paths lock the turn's own state first).
fn remove_queued_from(queue: &mut VecDeque<Arc<Turn>>, turn: &Arc<Turn>) {
    RouterState::remove_queued(queue, turn);
}

/// Python's `%g` format (`f"{value:g}"`): the shorter of the fixed and exponent forms, six
/// significant digits, trailing zeros stripped. The queue-timeout figures this router prints
/// (fractions of a second up to minutes) agree with plain `Display`; the exponent switch keeps
/// the extremes identical too.
fn py_g(value: f64) -> String {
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
fn run_worker(this: &Arc<Router>) {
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
struct PoolUnitView {
    model: String,
    model_path: Option<String>,
    engine_model_path: Option<String>,
    before_load: bool,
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

fn view_of(unit: &Arc<dyn RouterUnit>) -> PoolUnitView {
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
fn load_units_parallel(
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

#[cfg(test)]
mod tests {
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
}