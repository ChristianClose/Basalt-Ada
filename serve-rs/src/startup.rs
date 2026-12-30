//! The start-up registration of the configured models.
//!
//! Python: `serve/startup.py`. The server listens first; each model's engine-based checks run in the
//! background, so the page and `/v1/models` are up at once. A slot is one configured model:
//! `starting` until its checks finish, then `ready` (its Service is on the router) or `failed` (the
//! reason is kept). A request for a model that is not registered yet waits for its slot, bounded.
//!
//! Python's tests are the authority (`serve/tests/test_startup.py::RegistryRules`). Deviations from
//! Python:
//! - `Registry::wait` returns `(state, Option<usize>)` — the slot INDEX, not the slot object; the
//!   caller indexes `Registry::slots`. `placeholder` likewise takes the slot index. The slot object
//!   itself is not `Copy`, and the index is what a caller behind the registry's lock needs anyway.
//! - The tests' `r.slots[i]` becomes `r.placeholder(i, …)` / `r.slots()[i]`; the entry list is
//!   `Vec<(name, file, Option<max_context>)>` standing in for Python's 2- or 3-tuples.
//! - `time.monotonic()` becomes `std::time::Instant`; the cv `wait(left)` becomes
//!   `Condvar::wait_timeout`.
//! - `Shared` — the settings bag the handler and server read before any model exists — is DEFERRED to
//!   the handler/server port (p4-handler): its lazily-set fields (`telemetry`, `config_editor`,
//!   `config_text`, `logs`) are consumed there and their ownership (Arc vs value) is a handler concern.
//!   `Slot` and `Registry` do not reference it, so this slice is complete and testable without it.
//!
//! Staged: the Router (`await_model`, `models`, `starting_frame`) that drives this is not ported yet,
//! so the crate build sees these as dead until p4-router-service lands.

#![allow(dead_code)] // staged: the Router that awaits/registers models is not ported yet.

use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

pub const REGISTER_WAIT_S: f64 = 60.0; // how long a request waits for its model's registration before a 503
pub const RETRY_AFTER_S: i64 = 5; // the Retry-After of that 503
pub const STARTING: &str = "starting";
pub const READY: &str = "ready";
pub const FAILED: &str = "failed";

/// The service a slot becomes once it registers. Python reads `svc.served_names()` and `svc.model`
/// off the Service in `Registry.ready` and keeps `svc` for the Router to serve from; the Service
/// implements this seam when the router port lands.
pub trait Served: Send + Sync {
    /// The names this model answers to (its alias and any it grew). Python's `svc.served_names()`.
    fn served_names(&self) -> Vec<String>;
    /// The model's name as served. Python's `svc.model`.
    fn model(&self) -> &str;
}

/// One configured model's registration slot. Python's `Slot`.
#[derive(Clone)]
pub struct Slot {
    /// The id `/v1/models` lists: the alias, else the model file's name. Replaced by the service's
    /// own model name once the slot registers.
    pub name: String,
    /// The model file's name, a request route too.
    pub file: String,
    /// `STARTING`, `READY` or `FAILED`.
    pub state: String,
    /// Why the checks failed, when they did.
    pub error: Option<String>,
    /// The registered service, once `READY`.
    pub svc: Option<Arc<dyn Served>>,
    /// Every name the registered service answers to.
    pub names: Vec<String>,
    /// The configured context, when the config named one.
    pub max_context: u64,
}

impl Slot {
    /// Does this slot answer to `name` — its current name, its file, or any served name.
    /// Python's `Slot.answers_to`.
    pub fn answers_to(&self, name: &str) -> bool {
        name == self.name || name == self.file || self.names.iter().any(|n| n == name)
    }
}

struct Inner {
    slots: Vec<Slot>,
    done: bool, // every slot has left `starting`
    fatal: Option<String>, // a failure of the whole start, not of one model: the server ends
}

/// The configured models' registration slots, guarded by one lock; `wait` blocks on its condvar
/// until a slot leaves `starting`, the whole start is done, or the wait runs out. Python's `Registry`.
pub struct Registry {
    lock: Mutex<Inner>,
    cv: Condvar,
}

fn slot_for_locked(slots: &[Slot], name: &str) -> Option<usize> {
    slots.iter().position(|s| s.answers_to(name))
}

impl Registry {
    /// `entries`: `(name, model file name[, configured max_context])` of each configured model, in
    /// order. Python's `Registry.__init__`.
    pub fn new(entries: Vec<(String, String, Option<u64>)>) -> Self {
        let slots = entries
            .into_iter()
            .map(|(name, file, max_context)| Slot {
                name,
                file,
                state: STARTING.to_string(),
                error: None,
                svc: None,
                names: Vec::new(),
                max_context: max_context.unwrap_or(0),
            })
            .collect();
        Registry {
            lock: Mutex::new(Inner { slots, done: false, fatal: None }),
            cv: Condvar::new(),
        }
    }

    /// The slot that answers to `name`, by index. Python's `Registry.slot_for`.
    pub fn slot_for(&self, name: &str) -> Option<usize> {
        let guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        slot_for_locked(&guard.slots, name)
    }

    /// A snapshot of every slot, for the Router to list. Python reads `self.registry.slots`.
    pub fn slots(&self) -> Vec<Slot> {
        self.lock.lock().unwrap_or_else(|e| e.into_inner()).slots.clone()
    }

    /// Mark slot `index` ready: its service is on the router. Python's `Registry.ready`.
    pub fn ready(&self, index: usize, svc: Arc<dyn Served>) {
        let mut guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let slot = &mut guard.slots[index];
        slot.state = READY.to_string();
        slot.names = svc.served_names();
        slot.name = svc.model().to_string();
        slot.svc = Some(svc);
        self.cv.notify_all();
    }

    /// Mark slot `index` failed with `why`. Python's `Registry.failed`.
    pub fn failed(&self, index: usize, why: &str) {
        let mut guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.slots[index].state = FAILED.to_string();
        guard.slots[index].error = Some(why.to_string());
        self.cv.notify_all();
    }

    /// Every slot has left `starting`. Python's `Registry.finish`.
    pub fn finish(&self) {
        let mut guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.done = true;
        self.cv.notify_all();
    }

    /// Whether every slot has left `starting`. Python's `Registry.done`.
    pub fn done(&self) -> bool {
        self.lock.lock().unwrap_or_else(|e| e.into_inner()).done
    }

    /// The whole start failed with `why`: the server ends. Python's `Registry.abort`.
    pub fn abort(&self, why: &str) {
        let mut guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.fatal = Some(why.to_string());
        guard.done = true;
        self.cv.notify_all();
    }

    /// The fatal reason, once the whole start has failed.
    pub fn fatal(&self) -> Option<String> {
        self.lock.lock().unwrap_or_else(|e| e.into_inner()).fatal.clone()
    }

    /// Wait for the slot that answers to `name` to leave `starting`; a name no slot has yet, or
    /// none, waits for them all (the real name of a model without an alias is known only once its
    /// file is read). `(outcome, slot index)`: `ready`, `failed` or `starting` (the wait ran out);
    /// `unknown` for a name that no slot has once all are done. Python's `Registry.wait`.
    pub fn wait(&self, name: &str, timeout: f64) -> (String, Option<usize>) {
        let end = Instant::now() + Duration::from_secs_f64(timeout);
        let mut guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let idx = slot_for_locked(&guard.slots, name);
            if let Some(i) = idx {
                if guard.slots[i].state != STARTING {
                    return (guard.slots[i].state.clone(), Some(i));
                }
            }
            if guard.done {
                return match idx {
                    Some(i) => (guard.slots[i].state.clone(), Some(i)),
                    None => ("unknown".to_string(), None),
                };
            }
            let now = Instant::now();
            if now >= end {
                return (STARTING.to_string(), idx);
            }
            let (g, _) = self
                .cv
                .wait_timeout(guard, end.saturating_duration_since(now))
                .unwrap_or_else(|e| e.into_inner());
            guard = g;
        }
    }

    /// Where the registration stands, for `/v1/status` and the page. Python's `Registry.status`.
    pub fn status(&self) -> Value {
        let guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let checked = guard.slots.iter().filter(|s| s.state != STARTING).count();
        let failed: Vec<Value> = guard
            .slots
            .iter()
            .filter(|s| s.state == FAILED)
            .map(|s| json!({ "model": s.name.clone(), "error": s.error.clone() }))
            .collect();
        json!({
            "state": if guard.done { "ready" } else { "starting" },
            "total": guard.slots.len(),
            "checked": checked,
            "failed": failed,
        })
    }

    /// A model row of `/v1/models` for a slot with no service: straight from the config, with its
    /// state. The model's own facts (its effort tiers, read from its file) wait for its registration.
    /// Python's `Registry.placeholder`.
    pub fn placeholder(&self, index: usize, created: i64) -> Value {
        let guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let slot = &guard.slots[index];
        let status = if slot.state == FAILED {
            json!({ "value": FAILED, "error": slot.error.clone() })
        } else {
            json!({ "value": STARTING })
        };
        let mut row = json!({
            "id": slot.name.clone(),
            "object": "model",
            "created": created,
            "owned_by": "basalt",
            "status": status,
            "meta": { "n_ctx": slot.max_context },
        });
        if slot.max_context != 0 {
            // the context also as the top-level field OpenAI-shaped clients read
            row["context_length"] = json!(slot.max_context);
        }
        row
    }
}

#[cfg(test)]
#[path = "../test/test_startup.rs"]
mod tests;
