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
#[path = "../test/test_router.rs"]
mod tests;
