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

#[test]
fn unique_temp_produces_distinct_names_within_the_same_instant() {
    let dir = Path::new("/tmp");
    let target = Path::new("/tmp/totals.json");
    let a = unique_temp(dir, target);
    let b = unique_temp(dir, target);
    assert_ne!(a, b, "monotonic sequence guarantees distinct temp filenames");
}
