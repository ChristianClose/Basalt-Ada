//! Persistent token counts and pricing for the basalt server.
//!
//! The Rust counterpart of `serve/totals.py`. The counts /metrics returns (requests, prompt tokens,
//! output tokens, ...) live only in the process, so a restart loses them; this module keeps them in a
//! small JSON file next to the config, read when the server starts and written when a request ends.
//! Pricing turns those counts into a dollar figure: what an API would have charged for the same work.
//!
//! Python passes the counters around as a plain `dict`; here that is a `serde_json::Map<String, Value>`
//! with the same `.get(key, default)` semantics. `totals_add_saved` keeps Python's int/float split when it
//! adds a saved count (an int plus an int stays an int), so whole-number counters do not turn into floats
//! across a file round-trip.
//!
//! Nothing consumes this yet: the service layer (p4-router-service) loads and saves the file, and
//! /metrics (p4-ops) prices it.

#![allow(dead_code)] // TODO(p4-router-service + p4-ops): service_core loads/saves the file; service_status + /metrics price it.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value};

/// The counters a totals file carries (the /metrics counts, without the `since` timestamp).
const TOTALS_KEYS: [&str; 6] = ["requests", "prompt", "reused", "written", "prompt_ms", "decode_ms"];

/// The pricing fields a totals file may carry (informational; never read back as config).
const COST_FIELDS: [&str; 5] = [
    "cost_input_per_million",
    "cost_output_per_million",
    "cost_cache_write_per_million",
    "cost_cache_hit_per_million",
    "cost_usd",
];

/// A path with its last extension removed (Python's `Path(path).with_suffix("")`).
fn stem(path: &str) -> String {
    Path::new(path).with_extension("").to_string_lossy().into_owned()
}

/// The current wall-clock time in seconds (Python's `time.time()`).
fn now_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// A value read as a number, 0 when it is missing or not a number (Python's `totals.get(key, 0) or 0`).
fn num(map: &Map<String, Value>, key: &str) -> f64 {
    map.get(key).and_then(Value::as_f64).unwrap_or(0.0)
}

/// Python's `_finite_number`: a JSON number that is not a bool and is finite. serde_json keeps bools out
/// of `is_number`, and a number past f64's range is rejected when the file is parsed, so a parsed Value is
/// either a finite number or not a number; the `is_finite` guard stays for Values built in memory.
fn is_finite_number(v: &Value) -> bool {
    v.is_number() && v.as_f64().map_or(false, |x| x.is_finite())
}

/// Python's `totals[key] = totals.get(key, 0) + v`: add two finite numbers. An int plus an int stays an
/// int (Python's `int + int`); anything involving a float is a float.
fn add_numbers(live: &Value, saved: &Value) -> Value {
    let both_int = (live.is_u64() || live.is_i64()) && (saved.is_u64() || saved.is_i64());
    if both_int {
        if let (Some(a), Some(b)) = (live.as_i64(), saved.as_i64()) {
            if let Some(sum) = a.checked_add(b) {
                return Value::Number(serde_json::Number::from(sum));
            }
        }
        if let (Some(a), Some(b)) = (live.as_u64(), saved.as_u64()) {
            if let Some(sum) = a.checked_add(b) {
                return Value::Number(serde_json::Number::from(sum));
            }
        }
        // An int sum that overflows i64/u64 falls through to the float path; a documented edge case,
        // Python would keep an arbitrary-precision int there.
    }
    let sum = live.as_f64().unwrap_or(0.0) + saved.as_f64().unwrap_or(0.0);
    Value::Number(serde_json::Number::from_f64(sum).unwrap_or_else(|| serde_json::Number::from(0)))
}

/// Where the lifetime counters live: --totals-file, else '<config>.totals.json' next to the config.
/// 'none' or 'off' disables persistence. No config and no --totals-file: nowhere to keep them.
pub fn totals_path_of(given: Option<&str>, config: Option<&str>) -> Option<String> {
    // Python's `if given:` treats an empty string like None, so an empty --totals-file is "not given".
    let given = given.filter(|g| !g.is_empty());
    if let Some(g) = given {
        let lower = g.to_ascii_lowercase();
        if lower == "none" || lower == "off" {
            return None;
        }
        return Some(g.to_string());
    }
    let config = config.filter(|c| !c.is_empty())?;
    Some(format!("{}.totals.json", stem(config)))
}

/// With several models each keeps its own file: the model's name lowercased, with only letters, digits
/// and dots kept ('Qwen 3.8 FN' -> '<config>.totals.qwen3.8fn.json').
pub fn totals_path_for_model(path: &str, model: &str) -> Result<String, String> {
    let slug: String = model
        .to_lowercase()
        .chars()
        .filter(|c| c.is_ascii() && (c.is_ascii_alphanumeric() || *c == '.'))
        .collect();
    if slug.trim_matches('.').is_empty() {
        return Err(format!(
            "model name {model:?} has no letters or digits to name its totals file"
        ));
    }
    Ok(format!("{}.{}.json", stem(path), slug))
}

/// Read a saved totals file. A missing or broken file is a first start: an empty map. A file whose
/// top-level value is not an object (a list, string, number, ...) is treated the same way.
pub fn totals_load_file(path: &Path) -> Map<String, Value> {
    match std::fs::read_to_string(path)
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
    {
        Some(Value::Object(map)) => map,
        _ => Map::new(),
    }
}

/// Add a saved file's counts into the live totals. Only finite numbers are added; a file another version
/// wrote or a hand-edit cannot spoil a start. The 'since' timestamp moves back to the saved one so the
/// printed window covers every start the file remembers.
pub fn totals_add_saved(live: &mut Map<String, Value>, saved: &Map<String, Value>) {
    for key in TOTALS_KEYS {
        if let Some(v) = saved.get(key) {
            if is_finite_number(v) {
                let current = live
                    .get(key)
                    .cloned()
                    .unwrap_or_else(|| Value::Number(serde_json::Number::from(0)));
                live.insert((*key).into(), add_numbers(&current, v));
            }
        }
    }
    if let Some(since) = saved.get("since") {
        if is_finite_number(since) {
            let live_since = live.get("since").and_then(Value::as_f64).unwrap_or(f64::INFINITY);
            if since.as_f64().unwrap_or(f64::INFINITY) < live_since {
                live.insert("since".into(), since.clone());
            }
        }
    }
}

/// A unique temp-file name in `directory` for `path` (Python's `tempfile.mkstemp(dir=..., suffix=".tmp")`).
fn unique_temp(directory: &Path, path: &Path) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "totals".to_string());
    directory.join(format!(".{name}.{}.{nanos}.{seq}.tmp", std::process::id()))
}

/// Write the totals to a file atomically (via an exclusively created temp file in the same directory).
pub fn totals_write_file(path: &Path, totals: &Map<String, Value>) -> std::io::Result<()> {
    let mut data = Map::new();
    data.insert(
        "since".into(),
        totals.get("since").cloned().unwrap_or_else(|| {
            Value::Number(
                serde_json::Number::from_f64(now_secs()).unwrap_or_else(|| serde_json::Number::from(0)),
            )
        }),
    );
    for key in TOTALS_KEYS {
        data.insert(
            (*key).into(),
            totals
                .get(key)
                .cloned()
                .unwrap_or_else(|| Value::Number(serde_json::Number::from(0))),
        );
    }
    for key in COST_FIELDS {
        if let Some(v) = totals.get(key) {
            data.insert((*key).into(), v.clone());
        }
    }
    let directory = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let encoded = serde_json::to_vec_pretty(&Value::Object(data))?;
    let tmp = unique_temp(directory, path);
    let result = (|| -> std::io::Result<()> {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)?;
        file.write_all(&encoded)?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&tmp, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

/// Close a costing window: move the current file to .prev.json and return its path, or None if there is
/// nothing to reset.
pub fn totals_reset_file(path: &Path) -> std::io::Result<Option<PathBuf>> {
    if !path.is_file() {
        return Ok(None);
    }
    let prev = path.with_extension("prev.json");
    std::fs::rename(path, &prev)?;
    Ok(Some(prev))
}

/// The prices applied to the counts, in US dollars. A prompt splits into cache-write (new tokens) and
/// cache-hit (reused tokens), each at its own rate. A cache rate left as None takes the plain input price
/// — an API priced without prompt caching.
pub fn totals_cost(
    totals: &Map<String, Value>,
    in_per_million: f64,
    out_per_million: f64,
    cache_write_per_million: Option<f64>,
    cache_hit_per_million: Option<f64>,
) -> f64 {
    let given = num(totals, "prompt");
    let held = num(totals, "reused").min(given);
    let write = cache_write_per_million.unwrap_or(in_per_million);
    let read = cache_hit_per_million.unwrap_or(in_per_million);
    let written = num(totals, "written");
    ((given - held) * write + held * read + written * out_per_million) / 1_000_000.0
}

/// Round to 4 decimal places (Python's `round(x, 4)`). Half-away-from-zero rather than Python's
/// banker's rounding — a cosmetic difference at exact halves that these counts do not produce.
fn round4(x: f64) -> f64 {
    (x * 10_000.0).round() / 10_000.0
}

/// Add the prices and computed cost to a totals map for the /metrics response.
pub fn totals_with_cost(
    totals: &mut Map<String, Value>,
    in_per_million: f64,
    out_per_million: f64,
    cache_write_per_million: Option<f64>,
    cache_hit_per_million: Option<f64>,
) {
    let plain = in_per_million;
    totals.insert("cost_input_per_million".into(), serde_json::json!(plain));
    totals.insert("cost_output_per_million".into(), serde_json::json!(out_per_million));
    totals.insert(
        "cost_cache_write_per_million".into(),
        serde_json::json!(cache_write_per_million.unwrap_or(plain)),
    );
    totals.insert(
        "cost_cache_hit_per_million".into(),
        serde_json::json!(cache_hit_per_million.unwrap_or(plain)),
    );
    let cost = totals_cost(totals, in_per_million, out_per_million, cache_write_per_million, cache_hit_per_million);
    totals.insert("cost_usd".into(), serde_json::json!(round4(cost)));
}

#[cfg(test)]
#[path = "../test/test_totals.rs"]
mod tests;
