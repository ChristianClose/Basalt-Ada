#[allow(unused_imports)]
use super::*;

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
pub(super) fn live_order_rank(state: &str) -> usize {
    LIVE_ORDER.iter().position(|name| *name == state).unwrap_or(LIVE_ORDER.len())
}

/// The sample's `slot_tok_s` list, created when the sample states none (Python's
/// `sample["slot_tok_s"] = [*sample["slot_tok_s"], ...]` reads the key as a list; a telemetry
/// sample always states one, so creating it is the lenient reading of a missing key).
pub(super) fn slot_list_of(sample: &mut Value) -> &mut Vec<Value> {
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
pub(super) fn kv_cell_of(kv: Option<&Value>) -> KvCell {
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
pub(super) fn insert_figures(into: &mut Map<String, Value>, figures: &Value) {
    if let Value::Object(object) = figures {
        for (key, value) in object {
            into.insert(key.clone(), value.clone());
        }
    }
}

/// Python's `{"model": name, **figures}`: the model's name first, the figures' keys after it.
pub(super) fn with_model(name: &str, figures: &Value) -> Value {
    let mut row = Map::new();
    row.insert("model".to_string(), json!(name));
    insert_figures(&mut row, figures);
    Value::Object(row)
}

/// Python's `int(got.get(key) or 0)`: a missing, null or zero figure is zero, and a float
/// truncates toward zero as `int()` does. A non-number reads as zero where Python's `int()`
/// would raise or parse a string; the engine's figures are numbers.
pub(super) fn figure_or_zero(got: &Value, key: &str) -> i64 {
    got.get(key)
        .and_then(|value| value.as_i64().or_else(|| value.as_f64().map(|figure| figure as i64)))
        .unwrap_or(0)
}

/// A plain status answer: Python returns a bare str where it returns an Outcome, so the status
/// stands alone with no reason and no numbers.
pub(super) fn plain(status: &str) -> Outcome {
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
