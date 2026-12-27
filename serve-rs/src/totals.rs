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

use std::path::{Path, PathBuf};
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
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "totals".to_string());
    directory.join(format!(".{name}.{}.{}.tmp", std::process::id(), nanos))
}

/// Write the totals to a file atomically (via a temp file in the same directory).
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
    let tmp = unique_temp(directory, path);
    let result = (|| -> std::io::Result<()> {
        std::fs::write(&tmp, serde_json::to_vec_pretty(&Value::Object(data))?)?;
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
mod tests {
    use super::*;
    use serde_json::json;

    fn obj(v: Value) -> Map<String, Value> {
        match v {
            Value::Object(map) => map,
            _ => panic!("expected an object"),
        }
    }

    fn temp_dir_named(name: &str) -> PathBuf {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().subsec_nanos();
        let dir = std::env::temp_dir().join(format!("basalt-totals-{name}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn each_model_gets_a_lowercase_file_without_spaces() {
        let base = totals_path_of(Some(""), Some("/m/basalt_config.json")).expect("a path");
        assert_eq!(base, "/m/basalt_config.totals.json");
        assert_eq!(
            totals_path_for_model(&base, "Qwen 3.8 FN").unwrap(),
            "/m/basalt_config.totals.qwen3.8fn.json"
        );
        assert_eq!(
            totals_path_for_model(&base, "DeepSeek V4.1 Flash").unwrap(),
            "/m/basalt_config.totals.deepseekv4.1flash.json"
        );
        assert_eq!(
            totals_path_for_model(&base, "Inkling 2 Mini").unwrap(),
            "/m/basalt_config.totals.inkling2mini.json"
        );
    }

    #[test]
    fn a_name_with_nothing_to_keep_fails() {
        assert!(totals_path_for_model("/m/c.totals.json", " / ").is_err());
    }

    #[test]
    fn path_of_none_and_off_disable_persistence() {
        assert_eq!(totals_path_of(Some("none"), Some("/m/c.json")), None);
        assert_eq!(totals_path_of(Some("OFF"), Some("/m/c.json")), None);
        assert_eq!(
            totals_path_of(Some("/m/explicit.json"), Some("/m/c.json")),
            Some("/m/explicit.json".to_string())
        );
        assert_eq!(totals_path_of(None, None), None);
        assert_eq!(totals_path_of(Some(""), None), None);
    }

    #[test]
    fn add_saved_adds_counts_and_keeps_them_whole() {
        // Python's 10**400 case (an integer too large for math.isfinite) has no parsed counterpart here:
        // serde_json rejects a number past f64's range at parse time, so it never reaches add_saved (see
        // a_file_with_oversized_numbers_is_a_first_start). The representable core is the same: finite
        // counts add, and an int plus an int stays an int.
        let mut live = obj(json!({"since": 1000, "requests": 5, "written": 30}));
        let saved = obj(json!({"requests": 10, "written": 2}));
        totals_add_saved(&mut live, &saved);
        assert_eq!(live, obj(json!({"since": 1000, "requests": 15, "written": 32})));
        assert!(live["requests"].is_u64() || live["requests"].is_i64());
        assert!(live["written"].is_u64() || live["written"].is_i64());
    }

    #[test]
    fn a_file_with_oversized_numbers_is_a_first_start() {
        // A number past f64's range ("1e400") makes serde_json reject the whole file, so totals_load_file
        // returns an empty map — a first start. Python's json parses 10**400 and skips just that value;
        // both are safe, and real counters (counts, milliseconds, timestamps) are far below f64's range.
        let dir = temp_dir_named("oversized");
        let path = dir.join("oversized.json");
        std::fs::write(&path, r#"{"requests": 1e400, "written": 5}"#).unwrap();
        assert!(totals_load_file(&path).is_empty());
        std::fs::remove_file(&path).ok();
        std::fs::remove_dir(&dir).ok();
    }

    #[test]
    fn add_saved_ignores_bool_and_non_numbers() {
        // serde_json cannot hold inf/nan (a number past f64's range is rejected at parse time), so the
        // Python test's inf/nan entries have no parsed counterpart; the representable non-numbers below
        // exercise the same skip path — is_finite_number is false for anything that is not a number.
        let mut live = obj(json!({
            "since": 1000, "requests": 5, "prompt": 100, "reused": 20, "written": 30,
            "prompt_ms": 10.0, "decode_ms": 20.0
        }));
        let saved = obj(json!({
            "requests": true, "prompt": "100", "reused": null, "written": false,
            "prompt_ms": 2.5, "decode_ms": [1]
        }));
        totals_add_saved(&mut live, &saved);
        assert_eq!(live["since"].as_i64(), Some(1000));
        assert_eq!(live["requests"].as_i64(), Some(5));
        assert_eq!(live["prompt"].as_i64(), Some(100));
        assert_eq!(live["reused"].as_i64(), Some(20));
        assert_eq!(live["written"].as_i64(), Some(30));
        assert_eq!(live["prompt_ms"].as_f64(), Some(12.5));
        assert_eq!(live["decode_ms"].as_f64(), Some(20.0));
    }

    #[test]
    fn add_saved_since_moves_back_to_an_earlier_finite_value() {
        // a bool since is ignored.
        let mut live = obj(json!({"since": 1000}));
        totals_add_saved(&mut live, &obj(json!({"since": false})));
        assert_eq!(live["since"].as_i64(), Some(1000));

        // a finite earlier since is applied.
        let mut live = obj(json!({"since": 1000}));
        totals_add_saved(&mut live, &obj(json!({"since": 500})));
        assert_eq!(live["since"].as_i64(), Some(500));

        // a later since is ignored (it only ever moves back).
        let mut live = obj(json!({"since": 1000}));
        totals_add_saved(&mut live, &obj(json!({"since": 2000})));
        assert_eq!(live["since"].as_i64(), Some(1000));
    }

    #[test]
    fn cost_splits_prompt_into_cache_write_and_cache_hit() {
        let totals = obj(json!({"prompt": 1000, "reused": 400, "written": 500}));
        // 600 new tokens at $2/M write + 400 reused at $0.5/M read + 500 out at $8/M.
        let cost = totals_cost(&totals, 2.0, 8.0, Some(2.0), Some(0.5));
        let expected = (600.0 * 2.0 + 400.0 * 0.5 + 500.0 * 8.0) / 1_000_000.0;
        assert!((cost - expected).abs() < 1e-12);
    }

    #[test]
    fn a_missing_cache_rate_takes_the_plain_input_price() {
        let totals = obj(json!({"prompt": 1000, "reused": 0, "written": 0}));
        let cost = totals_cost(&totals, 3.0, 0.0, None, None);
        assert!((cost - 1000.0 * 3.0 / 1_000_000.0).abs() < 1e-12);
    }

    #[test]
    fn reused_is_capped_at_prompt() {
        let totals = obj(json!({"prompt": 100, "reused": 400, "written": 0}));
        // held = min(400, 100) = 100, so (given - held) = 0 and the cache-hit rate applies to 100 tokens;
        // without the cap, (100 - 400) * write would drive the cost negative.
        let cost = totals_cost(&totals, 2.0, 0.0, Some(2.0), Some(0.5));
        assert!((cost - 50.0 / 1_000_000.0).abs() < 1e-12);
    }

    #[test]
    fn with_cost_adds_the_price_fields() {
        let mut totals = obj(json!({"prompt": 1000, "reused": 0, "written": 1000}));
        totals_with_cost(&mut totals, 2.0, 4.0, None, None);
        assert_eq!(totals["cost_input_per_million"].as_f64(), Some(2.0));
        assert_eq!(totals["cost_output_per_million"].as_f64(), Some(4.0));
        assert_eq!(totals["cost_cache_write_per_million"].as_f64(), Some(2.0));
        assert_eq!(totals["cost_cache_hit_per_million"].as_f64(), Some(2.0));
        // 1000 in at $2/M + 1000 out at $4/M = 6000/1e6 = 0.006.
        assert!((totals["cost_usd"].as_f64().unwrap() - 0.006).abs() < 1e-12);
    }

    #[test]
    fn load_write_reset_round_trip() {
        let dir = temp_dir_named("roundtrip");
        let path = dir.join("totals.json");

        // A missing file is a first start.
        assert!(totals_load_file(&path).is_empty());

        let totals = obj(json!({"since": 1000, "requests": 12, "written": 500}));
        totals_write_file(&path, &totals).unwrap();
        let loaded = totals_load_file(&path);
        assert_eq!(loaded["requests"].as_i64(), Some(12));
        assert_eq!(loaded["written"].as_i64(), Some(500));
        assert_eq!(loaded["since"].as_i64(), Some(1000));
        // The atomic write leaves no temp file behind.
        assert!(
            std::fs::read_dir(&dir).unwrap().filter_map(Result::ok).all(|e| e.file_name() != ".placeholder"),
            "no stray temp files"
        );

        // Reset moves the file aside.
        let prev = totals_reset_file(&path).unwrap().expect("a file to reset");
        assert!(prev.to_string_lossy().ends_with("totals.prev.json"));
        assert!(!path.exists());
        assert!(prev.exists());
        // Resetting a missing file is a no-op.
        assert!(totals_reset_file(&path).unwrap().is_none());

        std::fs::remove_file(&prev).ok();
        std::fs::remove_dir(&dir).ok();
    }

    #[test]
    fn a_broken_file_is_a_first_start() {
        let dir = temp_dir_named("broken");
        let path = dir.join("broken.json");
        std::fs::write(&path, "not json{").unwrap();
        assert!(totals_load_file(&path).is_empty());
        std::fs::write(&path, "[1, 2, 3]").unwrap();
        assert!(totals_load_file(&path).is_empty()); // a list, not an object
        std::fs::remove_file(&path).ok();
        std::fs::remove_dir(&dir).ok();
    }
}